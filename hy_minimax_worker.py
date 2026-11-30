import glob
import math
import os
import random
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timezone

import requests
from supabase import create_client

# =============================================================================
# 基础配置与环境变量
# =============================================================================
COMFY_URL = "http://127.0.0.1:8188"
COMFY_INPUT_DIR = "/root/ComfyUI/input"
COMFY_OUTPUT_DIR = "/root/ComfyUI/output"

# 连续无任务空闲多少秒后自动执行恒源云关机（默认 120 秒，可按需调整）
IDLE_TIMEOUT = int(os.environ.get("IDLE_TIMEOUT", "120"))
# 是否开启空闲自动关机（调试时可设为 "0" 关闭，正式跑设为 "1"）
AUTO_SHUTDOWN = os.environ.get("AUTO_SHUTDOWN", "1") == "1"
# 恒源云计费配置 ID（对应 Supabase compute_configs 表中的 id）
COMPUTE_PROVIDER = os.environ.get("COMPUTE_PROVIDER", "hengyuan_4090")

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


class HengYuanMiniMaxWorker:
    def __init__(self):
        self.supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
        self.bunny_zone = os.environ["BUNNY_STORAGE_ZONE"]
        self.bunny_password = os.environ["BUNNY_PASSWORD"]
        self.bunny_storage_url = f"https://storage.bunnycdn.com/{self.bunny_zone}"
        self.bunny_pull_zone_url = os.environ["BUNNY_PULL_ZONE_URL"].rstrip("/")

        self.boot_time = datetime.now(timezone.utc)
        self.is_first_task_after_boot = True
        self.comfy_proc = None

    def start_comfyui(self):
        """后台启动 ComfyUI 并等待其端口就绪"""
        print("[🚀] 正在后台启动 ComfyUI (--use-sage-attention)...")
        log_file = open("/root/comfyui.log", "a", buffering=1)
        self.comfy_proc = subprocess.Popen(
            [
                "python",
                "/root/ComfyUI/main.py",
                "--listen",
                "127.0.0.1",
                "--port",
                "8188",
                "--use-sage-attention",
            ],
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )

        for _ in range(90):
            try:
                urllib.request.urlopen(f"{COMFY_URL}/object_info", timeout=2)
                break
            except Exception:
                time.sleep(2)
        else:
            raise RuntimeError("ComfyUI 后台服务启动超时（180s），未能连接到 /object_info")

        from comfy_script.runtime import load

        load(COMFY_URL)
        print("[✅] ComfyUI 与 ComfyScript 初始化完成，已进入任务监听状态！")

    def stop_comfyui(self):
        if self.comfy_proc and self.comfy_proc.poll() is None:
            print("[🛑] 正在终止 ComfyUI 后台进程...")
            self.comfy_proc.terminate()
            try:
                self.comfy_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.comfy_proc.kill()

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
            except Exception:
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
        """视频与音频任务共享同一套底座模型、8步加速 LoRA 与注意力加速节点"""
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

    def calculate_and_record_cost(
        self,
        table_name: str,
        task_id: str,
        started_iso: str,
        completed_iso: str,
        is_cold_boot_task: bool,
    ) -> tuple[float, float]:
        """计算开机启动耗时与精确人民币花费"""
        try:
            c_res = (
                self.supabase.table("compute_configs")
                .select("*")
                .eq("id", COMPUTE_PROVIDER)
                .single()
                .execute()
            )
            # 若数据库尚未建该 provider 记录，默认按恒源云 4090 约 ¥1.90/小时 按秒计费
            cfg = c_res.data or {
                "hourly_rate": 1.90,
                "currency": "CNY",
                "billing_mode": "per_second",
                "usd_to_cny": 7.25,
            }

            started_dt = datetime.fromisoformat(started_iso.replace("Z", "+00:00"))
            completed_dt = datetime.fromisoformat(completed_iso.replace("Z", "+00:00"))

            inference_sec = max(1.0, (completed_dt - started_dt).total_seconds())
            if is_cold_boot_task:
                # 恒源云首单开机等待时间按实例启动到首单开始计算
                cold_start_sec = max(0.0, (started_dt - self.boot_time).total_seconds())
                cold_start_sec = min(cold_start_sec, 300.0)
            else:
                cold_start_sec = 0.0

            total_billable_sec = inference_sec + cold_start_sec

            hourly_rate = float(cfg["hourly_rate"])
            rate_cny = (
                hourly_rate * float(cfg.get("usd_to_cny", 1.0))
                if cfg.get("currency") == "USD"
                else hourly_rate
            )

            if cfg.get("billing_mode") == "per_hour_ceil":
                billable_hours = max(1, math.ceil(total_billable_sec / 3600.0))
                cost_cny = round(billable_hours * rate_cny, 4)
            else:
                cost_cny = round((total_billable_sec / 3600.0) * rate_cny, 4)

            print(
                f"  [💰] 成本核算 ({COMPUTE_PROVIDER}): 启动开销 {cold_start_sec:.1f}s + 推理 {inference_sec:.1f}s = 折合 ¥{cost_cny:.4f}"
            )
            return round(cold_start_sec, 1), cost_cny
        except Exception as e:
            print(f"  [!] 成本计算异常: {e}")
            return 0.0, 0.0

    # =========================================================================
    # 队列轮询器：优先拉取到期的视频任务，其次拉取到期的音频任务
    # =========================================================================
    def claim_next_task(self) -> tuple[str, dict] | None:
        now_utc = datetime.now(timezone.utc).isoformat()

        for table_name in ("minimax_tasks", "minimax_audio_tasks"):
            res = (
                self.supabase.table(table_name)
                .select("*")
                .eq("status", "pending")
                .or_(f"scheduled_at.is.null,scheduled_at.lte.{now_utc}")
                .order("created_at", desc=False)
                .limit(1)
                .execute()
            )
            if not res.data:
                continue

            candidate = res.data[0]
            started_iso = datetime.now(timezone.utc).isoformat()

            # 乐观锁抢占：仅当 status 仍为 pending 时更新为 processing
            lock_res = (
                self.supabase.table(table_name)
                .update(
                    {
                        "status": "processing",
                        "started_at": started_iso,
                        "compute_provider": COMPUTE_PROVIDER,
                    }
                )
                .eq("id", candidate["id"])
                .eq("status", "pending")
                .execute()
            )
            if lock_res.data:
                return table_name, lock_res.data[0]

        return None

    # =========================================================================
    # 分支 1：MiniMax H3 音视频联合生成 (minimax_tasks)
    # =========================================================================
    def process_video_task(self, task: dict):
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

        task_id = task["id"]
        started_iso = task["started_at"]
        is_cold_boot_task = self.is_first_task_after_boot
        self.is_first_task_after_boot = False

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

            print(
                f"[⚙] 视频推理 {task_id} | {duration}s | {aspect_str} | {megapixels}MP | 参考图:{len(local_images)}张"
            )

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

            completed_iso = datetime.now(timezone.utc).isoformat()
            cold_sec, cost_cny = self.calculate_and_record_cost(
                "minimax_tasks", task_id, started_iso, completed_iso, is_cold_boot_task
            )

            self.supabase.table("minimax_tasks").update(
                {
                    "status": "completed",
                    "result_video": cdn_video_url,
                    "completed_at": completed_iso,
                    "cold_start_seconds": cold_sec,
                    "cost_cny": cost_cny,
                }
            ).eq("id", task_id).execute()

            print(f"[★] 视频任务 {task_id} 完成: {cdn_video_url}")

        except TaskCancelledException:
            self.supabase.table("minimax_tasks").update(
                {"status": "cancelled", "completed_at": datetime.now(timezone.utc).isoformat()}
            ).eq("id", task_id).execute()
            print(f"[⏹] 视频任务 {task_id} 已取消")

        except Exception as err:
            if not cancel_flag.is_set():
                print(f"[✗] 视频任务 {task_id} 失败: {err}")
                self.supabase.table("minimax_tasks").update(
                    {"status": "failed", "completed_at": datetime.now(timezone.utc).isoformat()}
                ).eq("id", task_id).execute()

        finally:
            self.cleanup_temp_files(input_prefix, local_video)

    # =========================================================================
    # 分支 2：MiniMax H3 纯音频生成 (minimax_audio_tasks)
    # =========================================================================
    def process_audio_task(self, task: dict):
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

        task_id = task["id"]
        started_iso = task["started_at"]
        is_cold_boot_task = self.is_first_task_after_boot
        self.is_first_task_after_boot = False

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

                positive, latent = MiniMaxH3ReferenceToVideo(
                    clip,
                    string,
                    32,
                    32,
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

            completed_iso = datetime.now(timezone.utc).isoformat()
            cold_sec, cost_cny = self.calculate_and_record_cost(
                "minimax_audio_tasks", task_id, started_iso, completed_iso, is_cold_boot_task
            )

            self.supabase.table("minimax_audio_tasks").update(
                {
                    "status": "completed",
                    "result_audio": cdn_audio_url,
                    "completed_at": completed_iso,
                    "cold_start_seconds": cold_sec,
                    "cost_cny": cost_cny,
                }
            ).eq("id", task_id).execute()

            print(f"[★] 音频任务 {task_id} 完成: {cdn_audio_url}")

        except TaskCancelledException:
            self.supabase.table("minimax_audio_tasks").update(
                {"status": "cancelled", "completed_at": datetime.now(timezone.utc).isoformat()}
            ).eq("id", task_id).execute()
            print(f"[⏹] 音频任务 {task_id} 已取消")

        except Exception as err:
            if not cancel_flag.is_set():
                print(f"[✗] 音频任务 {task_id} 失败: {err}")
                self.supabase.table("minimax_audio_tasks").update(
                    {"status": "failed", "completed_at": datetime.now(timezone.utc).isoformat()}
                ).eq("id", task_id).execute()

        finally:
            self.cleanup_temp_files(input_prefix, local_audio)

    # =========================================================================
    # 主循环：消费队列 + 空闲自动调用恒源云 shutdown
    # =========================================================================
    def run_forever(self):
        last_active_time = time.time()
        print(f"[⏱] 自动关机策略: {'开启' if AUTO_SHUTDOWN else '关闭'} | 空闲阈值: {IDLE_TIMEOUT}s")

        try:
            while True:
                claimed = self.claim_next_task()
                if claimed:
                    table_name, task = claimed
                    try:
                        if table_name == "minimax_tasks":
                            self.process_video_task(task)
                        else:
                            self.process_audio_task(task)
                    finally:
                        # 无论任务成功、失败还是被取消，都刷新活跃时间，然后立刻检查下一条积压任务
                        last_active_time = time.time()
                else:
                    idle_sec = time.time() - last_active_time
                    if AUTO_SHUTDOWN and idle_sec >= IDLE_TIMEOUT:
                        print(f"[💤] 已连续空闲 {int(idle_sec)}s（>= {IDLE_TIMEOUT}s），准备安全关机停止计费...")
                        self.stop_comfyui()
                        os.system("shutdown")
                        break
                    time.sleep(3)
        except KeyboardInterrupt:
            print("\n[👋] 收到手动中断信号，正在退出 Worker...")
            self.stop_comfyui()


if __name__ == "__main__":
    worker = HengYuanMiniMaxWorker()
    try:
        worker.start_comfyui()
        worker.run_forever()
    except Exception as fatal_err:
        print(f"[💥] 启动阶段发生致命错误: {fatal_err}")
        worker.stop_comfyui()
        if AUTO_SHUTDOWN:
            print("[💤] 为防止异常空转扣费，30 秒后执行保护性关机...")
            time.sleep(30)
            os.system("shutdown")