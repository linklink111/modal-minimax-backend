import os
import modal

# 创建持久化存储卷
vol = modal.Volume.from_name("minimax-h3-models", create_if_missing=True)

# 启用 hf_transfer 加速 HuggingFace 下载
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

app = modal.App("download-minimax-h3", image=image)


@app.function(volumes={"/models": vol}, timeout=3600)
def download():
    from huggingface_hub import hf_hub_download

    # 确保所有目标子目录存在
    for sub in ["diffusion_models", "text_encoders", "vae", "loras"]:
        os.makedirs(f"/models/{sub}", exist_ok=True)

    # 1. 下载主扩散模型 (INT8 量化剪枝版)
    print("正在下载主扩散模型 (diffusion_models)...")
    hf_hub_download(
        repo_id="Winnougan/Cobijada_Minimax-H3_Hybrid_Pruned_ComfyUI",
        filename="Cobijada_H3_Hybrid_Uncensored_pruned_hybrid_int8_convrot_pruned.safetensors",
        local_dir="/models/diffusion_models",
    )

    # 2. 下载文本编码器 (Qwen3-VL 32B INT8)
    print("正在下载 Text Encoder (text_encoders)...")
    hf_hub_download(
        repo_id="Comfy-Org/MiniMax-H3",
        filename="text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        local_dir="/models",
    )

    # 3. 下载视频 VAE 和音频 VAE
    print("正在下载视频与音频 VAE (vae)...")
    for vae_file in [
        "vae/minimax_h3_video_vae_fp16.safetensors",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
    ]:
        hf_hub_download(
            repo_id="Comfy-Org/MiniMax-H3",
            filename=vae_file,
            local_dir="/models",
        )

    # 4. 下载 8步加速 LoRA
    print("正在下载 Ref2V Turbo LoRA (loras)...")
    hf_hub_download(
        repo_id="Comfy-Org/MiniMax-H3",
        filename="loras/minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
        local_dir="/models",
    )

    # 提交持久化保存
    vol.commit()
    print("✅ 5 个模型全部下载并保存至 Modal Volume！")


@app.local_entrypoint()
def main():
    download.remote()