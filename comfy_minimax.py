import subprocess
import modal

vol = modal.Volume.from_name("minimax-h3-models", create_if_missing=True)

# 构建包含最新版 ComfyUI 的镜像
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "wget", "ffmpeg", "libgl1", "libglib2.0-0")
    .run_commands(
        "git clone https://github.com/comfyanonymous/ComfyUI.git /root/ComfyUI",
        "cd /root/ComfyUI && pip install -r requirements.txt",
        "git clone https://github.com/ltdrdata/ComfyUI-Manager.git /root/ComfyUI/custom_nodes/ComfyUI-Manager",
        # 如果该量化模型需要特定的自定义节点（如 ComfyUI-GGUF 或相关量化节点），可在此追加 git clone
    )
)

app = modal.App("minimax-h3-comfyui", image=image)

@app.function(
    # gpu="A100-80GB",  # 调试节点阶段先注释掉 GPU，省钱！
    volumes={"/root/ComfyUI/models_external": vol},
    timeout=3600,
    scaledown_window=120,
)
@modal.concurrent(max_inputs=1)
@modal.web_server(8188, startup_timeout=180)
def ui():
    cmd = """
    rm -rf /root/ComfyUI/models/diffusion_models /root/ComfyUI/models/text_encoders /root/ComfyUI/models/vae && \
    ln -s /root/ComfyUI/models_external/diffusion_models /root/ComfyUI/models/diffusion_models && \
    ln -s /root/ComfyUI/models_external/text_encoders /root/ComfyUI/models/text_encoders && \
    ln -s /root/ComfyUI/models_external/vae /root/ComfyUI/models/vae && \
    python /root/ComfyUI/main.py --listen 0.0.0.0 --port 8188 --cpu
    """
    subprocess.Popen(cmd, shell=True)