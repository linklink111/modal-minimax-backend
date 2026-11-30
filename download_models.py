import os
import shutil
import modal

vol = modal.Volume.from_name("minimax-h3-models", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "PYTHONUNBUFFERED": "1"})
)

app = modal.App("download-minimax-h3", image=image)


@app.function(volumes={"/models": vol}, timeout=3600)
def download():
    from huggingface_hub import hf_hub_download, list_repo_files

    for d in ["diffusion_models", "text_encoders", "vae", "loras"]:
        os.makedirs(f"/models/{d}", exist_ok=True)

    candidate_repos = [
        "Comfy-Org/MiniMax-H3",
        "Winnougan/Cobijada_Minimax-H3_Hybrid_Pruned_ComfyUI",
        "lightx2v/Minimax-h3-Turbo",
        "ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot",  # <-- 新增仓库
    ]
    repo_file_map = {repo: list_repo_files(repo) for repo in candidate_repos}

    def fetch_and_commit(target_filename: str, dest_folder: str):
        dest_path = f"/models/{dest_folder}/{target_filename}"
        if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1024:
            print(f"⏭️ 已存在，跳过: {target_filename}")
            return

        for repo_id, files in repo_file_map.items():
            matched = [f for f in files if f.endswith(target_filename)]
            if matched:
                real_path = matched[0]
                print(f"⬇️ 正在从 {repo_id} 下载: {real_path}")
                cached_path = hf_hub_download(repo_id=repo_id, filename=real_path)
                shutil.copy2(cached_path, dest_path)
                vol.commit()
                print(f"✅ 已保存至 Volume: /models/{dest_folder}/{target_filename}")
                return

        raise FileNotFoundError(f"❌ 在所有候选仓库中均未找到: {target_filename}")

    tasks = [
        ("Cobijada_H3_Hybrid_Uncensored_pruned_hybrid_int8_convrot_pruned.safetensors", "diffusion_models"),
        ("qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "text_encoders"),  # 保留原模型
        ("qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors", "text_encoders"),  # <-- 新增模型
        ("minimax_h3_video_vae_fp16.safetensors", "vae"),
        ("minimax_h3_audio_vae_fp32.safetensors", "vae"),
        ("minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors", "loras"),
    ]

    for fname, folder in tasks:
        fetch_and_commit(fname, folder)

    print("🎉 全部 5 个模型已确认写入 Modal Volume！")


@app.local_entrypoint()
def main():
    download.remote()