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

# 1. 声明式容器镜像定义（自包含视频与音频工作流所需的全部依赖）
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

        self.supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
        self.bunny_zone = os.environ["BUNNY_STORAGE_ZONE"]
        self.bunny_password = os.environ["BUNNY_PASSWORD"]
        self.bunny_storage_url = f"https://storage.bunnycdn.com/{self.bunny_zone}"
        self.bunny_pull_zone_url = os.environ["BUNNY_PULL_ZONE_URL"].rstrip("/")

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
        print("✅ Modal 容器初始化完成，视频 & 音频共享同一套底座模型已就绪！")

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

    def download_ref_files(self, urls: list, prefix: str, default_ext: str) -> list:
        local_filenames = []
        os.makedirs(COMFY_INPUT_DIR, exist_ok=True)
        for idx, url in enumerate(urls):
            headers = {"AccessKey": self.bunny_password} if "storage.bunnycdn.com" in url else {}
            ext = url.split(".")[-1].split("?")[0] or default_ext
            filename = f"{prefix}_{idx}.{ext}"
            filepath = os.path.join(COMFY_INPUT_DIR, filename)
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()
            with open(filepath, "wb") as f:
                f.write(resp.content)
            local_filenames.append(filename)
        return local_filenames

    def upload_to_bunny(self, local_filepath: str, remote_filename: str, max_retries: int = 3) -> str:
        upload_url = f"{self.bunny_storage_url}/{remote_filename}"
        for attempt in range(1, max_retries + 1):
            try:
                with open(local_filepath, "rb") as f:
                    resp = requests.put(
                        upload_url,
                        headers={"AccessKey": self.bunny_password, "Content-Type": "application/octet-stream"},
                        data=f,
                        timeout=120,
                    )
                if resp.status_code in (200, 201):
                    return f"{self.bunny_pull_zone_url}/{remote_filename}"
                resp.raise_for_status()
            except Exception as e:
                if attempt == max_retries:
                    raise
                time.sleep(attempt * 3)
        raise RuntimeError("上传 BunnyCDN 失败")

    def cleanup_temp_files(self, input_prefix: str, output_path: str | None = None):
        for p in glob.glob(os.path.join(COMFY_INPUT_DIR, f"{input_prefix}_*")):
            try:
                os.remove(p)
            except Exception:
                pass
        if output_path and os.path.exists(output_path):
            try:
                os.remove(output_path)
            except Exception:
                pass

    def _start_cancel_watcher(self, table_name: str, task_id: str, cancel_flag: threading.Event) -> threading.Event:
        stop_watcher = threading.Event()

        def watch():
            while not stop_watcher.is_set():
                try:
                    check = (
                        self.supabase.table(table_name)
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

        threading.Thread(target=watch, daemon=True).start()
        return stop_watcher

    def _build_shared_model(self):
        """视频与音频任务共享同一套底座模型、8步加速 LoRA 与注意力加速节点，实现显存零切换复用"""
        from comfy_script.runtime.nodes import (
            BlockSparseAttention,
            LoraLoaderModelOnly,
            ModelAttentionBackend,
            UNETLoader,
        )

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
        return model

    # =========================================================================
    # 分支 1：MiniMax H3 音视频联合生成 (minimax_tasks)
    # =========================================================================
    @modal.method()
    def process_video_task(self, task_id: str):
        from comfy_script.runtime import Workflow
        from comfy_script.runtime.nodes import (
            BasicGuider,
            CLIPLoader,
            KSamplerSelect,
            LoadImage,
            ManualSigmas,
            MiniMaxH3ReferenceToVideo,
            PrimitiveStringMultiline,
            RandomNoise,
            ResolutionSelector,
            SamplerCustomAdvanced,
            VAEDecode,
            VAEDecodeAudio,
            VAELoader,
            VHSVideoCombine,
        )

        update_res = (
            self.supabase.table("minimax_tasks")
            .update({"status": "processing", "started_at": datetime.now(timezone.utc).isoformat()})
            .eq("id", task_id)
            .eq("status", "pending")
            .execute()
        )
        if not update_res.data:
            return {"status": "skipped", "task_id": task_id}

        task = update_res.data[0]
        cancel_flag = threading.Event()
        local_video = None
        input_prefix = f"task_{task_id}_ref"

        try:
            ref_urls = task.get("reference_images") or []
            local_images = self.download_ref_files(ref_urls, input_prefix, "png")

            duration = float(task.get("duration", 5.0))
            aspect_str = ASPECT_RATIO_MAP.get(task.get("aspect_ratio", "16:9"), "16:9 (Widescreen)")
            megapixels = float(task.get("megapixels", 1.0))
            prompt_text = task.get("prompt", "")
            seed = random.randint(1, 999999999999999)

            base_frames = max(5, round(duration * 24))
            frame_length = base_frames + (5 - (base_frames % 17)) % 17

            print(f"[⚙] 视频推理 {task_id} | {duration}s | {aspect_str} | {megapixels}MP | 参考图:{len(local_images)}张")

            with Workflow():
                noise = RandomNoise(seed)
                model = self._build_shared_model()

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
                    clip, string, width, height, frame_length, "match",
                    vae, vae2, None, None, None, None, **ref_kwargs
                )

                guider = BasicGuider(model, positive)
                sampler = KSamplerSelect("er_sde")
                sigmas = ManualSigmas("1, .9882, .973, .9524, .9231, .878, .8, .6316, .4737, .1579, 0 ")
                latent, _ = SamplerCustomAdvanced(noise, guider, sampler, sigmas, latent)

                image = VAEDecode(latent, vae)
                audio = VAEDecodeAudio(latent, vae2)

                video_out = VHSVideoCombine(
                    image, 24, 0, f"H3_{task_id[:8]}", "video/h264-mp4",
                    False, True, audio, None, None
                )

            stop_watcher = self._start_cancel_watcher("minimax_tasks", task_id, cancel_flag)
            try:
                result = video_out.wait()
            finally:
                stop_watcher.set()

            if cancel_flag.is_set():
                raise TaskCancelledException("视频任务已被前端主动中断")

            gifs_info = result._output.get("gifs", []) if result and getattr(result, "_output", None) else []
            if not gifs_info:
                raise RuntimeError("视频推理完成，但未在输出中找到生成的 MP4 文件")

            local_video = os.path.join(COMFY_OUTPUT_DIR, gifs_info[0].get("subfolder", ""), gifs_info[0]["filename"])
            cdn_video_url = self.upload_to_bunny(local_video, f"output/minimax_{task_id}_{int(time.time())}.mp4")

            self.supabase.table("minimax_tasks").update(
                {
                    "status": "completed",
                    "result_video": cdn_video_url,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            ).eq("id", task_id).execute()

            print(f"[★] 视频任务 {task_id} 完成: {cdn_video_url}")
            return {"status": "completed", "task_id": task_id, "video_url": cdn_video_url}

        except TaskCancelledException:
            self.supabase.table("minimax_tasks").update(
                {"status": "cancelled", "completed_at": datetime.now(timezone.utc).isoformat()}
            ).eq("id", task_id).execute()
            return {"status": "cancelled", "task_id": task_id}

        except Exception as err:
            if not cancel_flag.is_set():
                print(f"[✗] 视频任务 {task_id} 失败: {err}")
                self.supabase.table("minimax_tasks").update(
                    {"status": "failed", "completed_at": datetime.now(timezone.utc).isoformat()}
                ).eq("id", task_id).execute()
            return {"status": "failed", "task_id": task_id, "error": str(err)}

        finally:
            self.cleanup_temp_files(input_prefix, local_video)

    # =========================================================================
    # 分支 2：MiniMax H3 纯音频生成 (minimax_audio_tasks)
    # =========================================================================
    @modal.method()
    def process_audio_task(self, task_id: str):
        from comfy_script.runtime import Workflow
        from comfy_script.runtime.nodes import (
            BasicGuider,
            CLIPLoader,
            KSamplerSelect,
            LoadAudio,
            ManualSigmas,
            MiniMaxH3ReferenceToVideo,
            PrimitiveStringMultiline,
            RandomNoise,
            SamplerCustomAdvanced,
            SaveAudioAdvanced,
            VAEDecodeAudio,
            VAELoader,
        )

        update_res = (
            self.supabase.table("minimax_audio_tasks")
            .update({"status": "processing", "started_at": datetime.now(timezone.utc).isoformat()})
            .eq("id", task_id)
            .eq("status", "pending")
            .execute()
        )
        if not update_res.data:
            return {"status": "skipped", "task_id": task_id}

        task = update_res.data[0]
        cancel_flag = threading.Event()
        local_audio = None
        input_prefix = f"audio_task_{task_id}_ref"

        try:
            ref_urls = task.get("reference_audios") or []
            local_audios = self.download_ref_files(ref_urls, input_prefix, "wav")

            duration = float(task.get("duration", 5.0))
            prompt_text = task.get("prompt", "")
            seed = random.randint(1, 999999999999999)

            base_frames = max(5, round(duration * 24))
            frame_length = base_frames + (5 - (base_frames % 17)) % 17

            print(f"[⚙] 音频推理 {task_id} | {duration}s | 参考音频:{len(local_audios)}段")

            with Workflow():
                noise = RandomNoise(seed)
                model = self._build_shared_model()
                string = PrimitiveStringMultiline(prompt_text)

                clip = CLIPLoader("qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "minimax", "default")
                vae = VAELoader("minimax_h3_video_vae_fp16.safetensors")
                vae2 = VAELoader("minimax_h3_audio_vae_fp32.safetensors")

                ref_kwargs = {}
                for i, audio_name in enumerate(local_audios):
                    audio_tensor = LoadAudio(audio_name)
                    ref_kwargs[f"ref_audios.ref_audio_{i}"] = audio_tensor

                # 音频专用模式：视频分辨率设为极小的 32x32 占位以跳过视觉计算开销
                positive, latent = MiniMaxH3ReferenceToVideo(
                    clip, string, 32, 32, frame_length, "match",
                    vae, vae2, None, None, None, None, **ref_kwargs
                )

                guider = BasicGuider(model, positive)
                sampler = KSamplerSelect("er_sde")
                sigmas = ManualSigmas("1, .9882, .973, .9524, .9231, .878, .8, .6316, .4737, .1579, 0 ")
                latent, _ = SamplerCustomAdvanced(noise, guider, sampler, sigmas, latent)

                audio = VAEDecodeAudio(latent, vae2)
                audio_out = SaveAudioAdvanced(audio, f"audio/H3_{task_id[:8]}", "flac")

            stop_watcher = self._start_cancel_watcher("minimax_audio_tasks", task_id, cancel_flag)
            try:
                result = audio_out.wait()
            finally:
                stop_watcher.set()

            if cancel_flag.is_set():
                raise TaskCancelledException("音频任务已被前端主动中断")

            audio_info = result._output.get("audio", []) if result and getattr(result, "_output", None) else []
            if not audio_info:
                raise RuntimeError("音频推理完成，但未在输出中找到生成的音频输出文件")

            local_audio = os.path.join(COMFY_OUTPUT_DIR, audio_info[0].get("subfolder", ""), audio_info[0]["filename"])
            ext = local_audio.split(".")[-1] or "flac"
            cdn_audio_url = self.upload_to_bunny(
                local_audio, f"output/minimax_audio_{task_id}_{int(time.time())}.{ext}"
            )

            self.supabase.table("minimax_audio_tasks").update(
                {
                    "status": "completed",
                    "result_audio": cdn_audio_url,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            ).eq("id", task_id).execute()

            print(f"[★] 音频任务 {task_id} 完成: {cdn_audio_url}")
            return {"status": "completed", "task_id": task_id, "audio_url": cdn_audio_url}

        except TaskCancelledException:
            self.supabase.table("minimax_audio_tasks").update(
                {"status": "cancelled", "completed_at": datetime.now(timezone.utc).isoformat()}
            ).eq("id", task_id).execute()
            return {"status": "cancelled", "task_id": task_id}

        except Exception as err:
            if not cancel_flag.is_set():
                print(f"[✗] 音频任务 {task_id} 失败: {err}")
                self.supabase.table("minimax_audio_tasks").update(
                    {"status": "failed", "completed_at": datetime.now(timezone.utc).isoformat()}
                ).eq("id", task_id).execute()
            return {"status": "failed", "task_id": task_id, "error": str(err)}

        finally:
            self.cleanup_temp_files(input_prefix, local_audio)


# =============================================================================
# 统一 FastAPI Webhook 入口（自动识别视频表或音频表事件并投递对应分支）
# =============================================================================
# =============================================================================
# 支持浏览器跨域 (CORS) 的统一 FastAPI 入口（既可接 Supabase Webhook，也可由前端按钮直接调用）
# =============================================================================
@app.function(
    image=modal.Image.debian_slim().pip_install("fastapi[standard]", "supabase"),
    secrets=[app_secrets],
)
@modal.asgi_app()
def fastapi_app():
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from supabase import create_client

    web_app = FastAPI()
    web_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @web_app.post("/")
    async def trigger_worker(request: Request):
        payload = await request.json()
        worker = MiniMaxWorker()

        # 模式 A：一键批量唤醒所有积压的 pending 任务（包括到期定时任务）
        if payload.get("action") == "flush_pending":
            sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
            now_utc = datetime.now(timezone.utc).isoformat()
            spawned = []

            v_res = (
                sb.table("minimax_tasks")
                .select("id")
                .eq("status", "pending")
                .or_(f"scheduled_at.is.null,scheduled_at.lte.{now_utc}")
                .execute()
            )
            for row in v_res.data or []:
                call = worker.process_video_task.spawn(row["id"])
                spawned.append({"table": "minimax_tasks", "id": row["id"], "call_id": call.object_id})

            a_res = (
                sb.table("minimax_audio_tasks")
                .select("id")
                .eq("status", "pending")
                .or_(f"scheduled_at.is.null,scheduled_at.lte.{now_utc}")
                .execute()
            )
            for row in a_res.data or []:
                call = worker.process_audio_task.spawn(row["id"])
                spawned.append({"table": "minimax_audio_tasks", "id": row["id"], "call_id": call.object_id})

            return {"ok": True, "action": "flush_pending", "count": len(spawned), "spawned": spawned}

        # 模式 B：单条任务触发（兼容 Supabase Webhook 格式与前端单卡片手动启动）
        table_name = payload.get("table") or "minimax_tasks"
        record = payload.get("record") or payload
        task_id = record.get("id") or record.get("task_id")

        if not task_id:
            return {"ok": False, "error": "Missing task_id in payload"}

        if "status" in record and record["status"] != "pending":
            return {"ok": True, "ignored": True, "status": record["status"]}

        if table_name == "minimax_audio_tasks":
            call = worker.process_audio_task.spawn(task_id)
        else:
            call = worker.process_video_task.spawn(task_id)

        return {"ok": True, "table": table_name, "task_id": task_id, "modal_call_id": call.object_id}

    return web_app