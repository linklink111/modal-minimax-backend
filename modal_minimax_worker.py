import glob
import os
import random
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timezone

import modal
import requests
from fastapi import Request

# 1. 声明式容器镜像定义（自包含所有依赖，适合长期存档至 GitHub 复现）
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "wget", "ffmpeg", "libgl1", "libglib2.0-0")
    .run_commands(
        "git clone https://github.com/comfyanonymous/ComfyUI.git /root/ComfyUI",
        "cd /root/ComfyUI && pip install -r requirements.txt",
        "git clone https://github.com/ltdrdata/ComfyUI-Manager.git /root/ComfyUI/custom_nodes/ComfyUI-Manager",
        "git clone https://github.com/kijai/ComfyUI-KJNodes.git /root/ComfyUI/custom_nodes/ComfyUI-KJNodes",
        "pip install -r /root/ComfyUI/custom_nodes/ComfyUI-KJNodes/requirements.txt",
        "git clone https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git /root/ComfyUI/custom_nodes/ComfyUI-VideoHelperSuite",
        "pip install -r /root/ComfyUI/custom_nodes/ComfyUI-VideoHelperSuite/requirements.txt",
        "pip install sageattention 'comfy-script[default]' supabase requests 'fastapi[standard]'",
    )
)

vol = modal.Volume.from_name("minimax-h3-models", create_if_missing=True)
app = modal.App("minimax-h3-production-worker", image=image)

# 绑定 Modal Secret（在 Modal 控制台 Secrets 中创建名为 minimax-h3-secrets 的密钥组）
app_secrets = modal.Secret.from_name("minimax-h3-secrets")

COMFY_URL = "http://127.0.0.1:8188"
COMFY_INPUT_DIR = "/root/ComfyUI/input"
COMFY_OUTPUT_DIR = "/root/ComfyUI/output"

ASPECT_RATIO_MAP = {
    "1:1": "1:1 (Square)",
    "2:3": "2:3 (Portrait Photo)",
    "3:2": "3:2 (Photo)",
    "3:4": "3:4 (Portrait Standard)",
    "4:3": "4:3 (Standard)",
    "9:16": "9:16 (Portrait Widescreen)",
    "16:9": "16:9 (Widescreen)",
    "21:9": "21:9 (Ultrawide)",
}


class TaskCancelledException(Exception):
    """任务被前端主动取消时抛出的异常"""


@app.cls(
    gpu="L4",
    memory=65536,
    volumes={"/root/ComfyUI/models_external": vol},
    secrets=[app_secrets],
    timeout=1800,
    scaledown_window=120,  # 闲置 2 分钟自动销毁 GPU 容器停止计费
)
@modal.concurrent(max_inputs=1)
class MiniMaxWorker:
    @modal.enter()
    def startup(self):
        from supabase import create_client

        supabase_url = os.environ["SUPABASE_URL"]
        supabase_key = os.environ["SUPABASE_KEY"]
        self.supabase = create_client(supabase_url, supabase_key)

        self.bunny_zone = os.environ["BUNNY_STORAGE_ZONE"]
        self.bunny_password = os.environ["BUNNY_PASSWORD"]
        self.bunny_storage_url = f"https://storage.bunnycdn.com/{self.bunny_zone}"
        self.bunny_pull_zone_url = os.environ["BUNNY_PULL_ZONE_URL"].rstrip("/")

        # 建立存储卷软链接
        link_cmd = """
        mkdir -p /root/ComfyUI/models_external/diffusion_models \
                 /root/ComfyUI/models_external/text_encoders \
                 /root/ComfyUI/models_external/vae \
                 /root/ComfyUI/models_external/loras && \
        rm -rf /root/ComfyUI/models/diffusion_models \
               /root/ComfyUI/models/text_encoders \
               /root/ComfyUI/models/vae \
               /root/ComfyUI/models/loras && \
        ln -s /root/ComfyUI/models_external/diffusion_models /root/ComfyUI/models/diffusion_models && \
        ln -s /root/ComfyUI/models_external/text_encoders /root/ComfyUI/models/text_encoders && \
        ln -s /root/ComfyUI/models_external/vae /root/ComfyUI/models/vae && \
        ln -s /root/ComfyUI/models_external/loras /root/ComfyUI/models/loras
        """
        subprocess.run(link_cmd, shell=True, check=True)

        # 后台拉起无界面 ComfyUI 服务
        self.comfy_proc = subprocess.Popen(
            [
                "python",
                "/root/ComfyUI/main.py",
                "--listen",
                "127.0.0.1",
                "--port",
                "8188",
                "--use-sage-attention",
            ]
        )

        # 等待 ComfyUI 接口就绪
        for _ in range(60):
            try:
                urllib.request.urlopen(f"{COMFY_URL}/object_info", timeout=2)
                break
            except Exception:
                time.sleep(2)
        else:
            raise RuntimeError("ComfyUI 后台服务启动超时，未能连接到 /object_info")

        from comfy_script.runtime import load

        load(COMFY_URL)
        print("✅ Modal 容器初始化完成，ComfyUI 与 ComfyScript 已就绪！")

    @modal.exit()
    def teardown(self):
        if hasattr(self, "comfy_proc"):
            self.comfy_proc.terminate()

    def interrupt_comfyui(self):
        try:
            requests.post(f"{COMFY_URL}/interrupt", timeout=5)
            print("  [⏹] 已向 ComfyUI 发送硬件推理中断信号 (/interrupt)")
        except Exception as e:
            print(f"  [!] 发送中断信号失败: {e}")

    def download_ref_images(self, image_urls: list, task_id: str) -> list:
        local_filenames = []
        os.makedirs(COMFY_INPUT_DIR, exist_ok=True)
        for idx, url in enumerate(image_urls):
            headers = {"AccessKey": self.bunny_password} if "storage.bunnycdn.com" in url else {}
            ext = url.split(".")[-1].split("?")[0] or "png"
            filename = f"task_{task_id}_ref_{idx}.{ext}"
            filepath = os.path.join(COMFY_INPUT_DIR, filename)
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()
            with open(filepath, "wb") as f:
                f.write(resp.content)
            local_filenames.append(filename)
        return local_filenames

    def upload_video_to_bunny(self, local_filepath: str, task_id: str) -> str:
        remote_filename = f"output/minimax_{task_id}_{int(time.time())}.mp4"
        upload_url = f"{self.bunny_storage_url}/{remote_filename}"
        with open(local_filepath, "rb") as f:
            resp = requests.put(
                upload_url,
                headers={"AccessKey": self.bunny_password, "Content-Type": "application/octet-stream"},
                data=f,
                timeout=120,
            )
        resp.raise_for_status()
        return f"{self.bunny_pull_zone_url}/{remote_filename}"

    def cleanup_temp_files(self, task_id: str, video_path: str | None = None):
        for p in glob.glob(os.path.join(COMFY_INPUT_DIR, f"task_{task_id}_ref_*")):
            try:
                os.remove(p)
            except Exception:
                pass
        if video_path and os.path.exists(video_path):
            try:
                os.remove(video_path)
            except Exception:
                pass

    @modal.method()
    def process_task(self, task_id: str):
        from comfy_script.runtime import Workflow
        from comfy_script.runtime.nodes import (
            BasicGuider,
            BlockSparseAttention,
            CLIPLoader,
            KSamplerSelect,
            LoadImage,
            LoraLoaderModelOnly,
            ManualSigmas,
            MiniMaxH3ReferenceToVideo,
            ModelAttentionBackend,
            PrimitiveStringMultiline,
            RandomNoise,
            ResolutionSelector,
            SamplerCustomAdvanced,
            UNETLoader,
            VAEDecode,
            VAEDecodeAudio,
            VAELoader,
            VHSVideoCombine,
        )

        # 抢占任务锁（防止重复执行）
        update_res = (
            self.supabase.table("minimax_tasks")
            .update({"status": "processing", "started_at": datetime.now(timezone.utc).isoformat()})
            .eq("id", task_id)
            .eq("status", "pending")
            .execute()
        )

        if not update_res.data:
            print(f"[!] 任务 {task_id} 不存在或已被处理，跳过。")
            return {"status": "skipped", "task_id": task_id}

        task = update_res.data[0]
        cancel_flag = threading.Event()
        local_video = None

        try:
            ref_urls = task.get("reference_images") or []
            local_images = self.download_ref_images(ref_urls, task_id)

            duration = float(task.get("duration", 5.0))
            aspect_key = task.get("aspect_ratio", "16:9")
            aspect_str = ASPECT_RATIO_MAP.get(aspect_key, "16:9 (Widescreen)")
            megapixels = float(task.get("megapixels", 1.0))
            prompt_text = task.get("prompt", "")
            seed = random.randint(1, 999999999999999)

            base_frames = max(5, round(duration * 24))
            frame_length = base_frames + (5 - (base_frames % 17)) % 17

            print(
                f"[⚙] 开始推理 {task_id} | 时长:{duration}s | 画幅:{aspect_str} | "
                f"分辨率:{megapixels}MP | 参考图:{len(local_images)}张"
            )

            with Workflow():
                noise = RandomNoise(seed)
                model = UNETLoader(
                    "Cobijada_H3_Hybrid_Uncensored_pruned_hybrid_int8_convrot_pruned.safetensors",
                    "default",
                )
                model = LoraLoaderModelOnly(
                    model,
                    "minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
                    0.75,
                )
                model = ModelAttentionBackend(model, "comfy kitchen attention")
                model = BlockSparseAttention(
                    model,
                    "sol-attn",
                    0.2,
                    1,
                    "",
                    12288,
                    256,
                    "exact_kv_and_rows",
                    True,
                    **{"selection.tau": 1.3},
                )

                string = PrimitiveStringMultiline(prompt_text)
                width, height = ResolutionSelector(aspect_str, megapixels, 32, None)

                clip = CLIPLoader("qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "minimax", "default")
                vae = VAELoader("minimax_h3_video_vae_fp16.safetensors")
                vae2 = VAELoader("minimax_h3_audio_vae_fp32.safetensors")

                ref_kwargs = {}
                for i, img_name in enumerate(local_images):
                    img_tensor, _ = LoadImage(img_name)
                    ref_kwargs[f"ref_images.ref_image_{i}"] = img_tensor

                positive, latent = MiniMaxH3ReferenceToVideo(
                    clip,
                    string,
                    width,
                    height,
                    frame_length,
                    "match",
                    vae,
                    vae2,
                    None,
                    None,
                    None,
                    None,
                    **ref_kwargs,
                )

                guider = BasicGuider(model, positive)
                sampler = KSamplerSelect("er_sde")
                sigmas = ManualSigmas("1, .9882, .973, .9524, .9231, .878, .8, .6316, .4737, .1579, 0 ")
                latent, _ = SamplerCustomAdvanced(noise, guider, sampler, sigmas, latent)

                image = VAEDecode(latent, vae)
                audio = VAEDecodeAudio(latent, vae2)

                video_out = VHSVideoCombine(
                    image,
                    24,
                    0,
                    f"H3_{task_id[:8]}",
                    "video/h264-mp4",
                    False,
                    True,
                    audio,
                    None,
                    None,
                )

            # 启动取消监听线程
            stop_watcher = threading.Event()

            def watch_cancellation():
                while not stop_watcher.is_set():
                    try:
                        check = (
                            self.supabase.table("minimax_tasks")
                            .select("status")
                            .eq("id", task_id)
                            .single()
                            .execute()
                        )
                        if check.data and check.data.get("status") == "cancelled":
                            cancel_flag.set()
                            self.interrupt_comfyui()
                            break
                    except Exception:
                        pass
                    stop_watcher.wait(2.0)

            threading.Thread(target=watch_cancellation, daemon=True).start()

            try:
                result = video_out.wait()
            finally:
                stop_watcher.set()

            if cancel_flag.is_set():
                raise TaskCancelledException("任务已被用户在前端主动中断")

            gifs_info = result._output.get("gifs", []) if result and getattr(result, "_output", None) else []
            if not gifs_info:
                raise RuntimeError("工作流执行完成，但未在输出中找到生成的视频文件！")

            out_filename = gifs_info[0]["filename"]
            out_subfolder = gifs_info[0].get("subfolder", "")
            local_video = os.path.join(COMFY_OUTPUT_DIR, out_subfolder, out_filename)

            cdn_video_url = self.upload_video_to_bunny(local_video, task_id)

            self.supabase.table("minimax_tasks").update(
                {
                    "status": "completed",
                    "result_video": cdn_video_url,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            ).eq("id", task_id).execute()

            print(f"[★] 任务 {task_id} 全部完成！CDN URL: {cdn_video_url}")
            return {"status": "completed", "task_id": task_id, "video_url": cdn_video_url}

        except TaskCancelledException as cancel_msg:
            print(f"[⏹] {cancel_msg}: {task_id}")
            self.supabase.table("minimax_tasks").update(
                {
                    "status": "cancelled",
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            ).eq("id", task_id).execute()
            return {"status": "cancelled", "task_id": task_id}

        except Exception as task_err:
            if not cancel_flag.is_set():
                print(f"[✗] 任务 {task_id} 执行失败: {task_err}")
                self.supabase.table("minimax_tasks").update(
                    {
                        "status": "failed",
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                    }
                ).eq("id", task_id).execute()
            return {"status": "failed", "task_id": task_id, "error": str(task_err)}

        finally:
            self.cleanup_temp_files(task_id, local_video)


@app.function(image=modal.Image.debian_slim().pip_install("fastapi[standard]"))
@modal.fastapi_endpoint(method="POST")
async def webhook(request: Request):
    """轻量级 CPU FastAPI Webhook 入口，接收请求后异步唤醒 L4 GPU Worker"""
    payload = await request.json()
    record = payload.get("record") or payload
    task_id = record.get("id") or record.get("task_id")

    if not task_id:
        return {"ok": False, "error": "Missing task_id in payload"}

    if "status" in record and record["status"] != "pending":
        return {"ok": True, "ignored": True, "status": record["status"]}

    worker = MiniMaxWorker()
    call = worker.process_task.spawn(task_id)
    return {"ok": True, "task_id": task_id, "modal_call_id": call.object_id}