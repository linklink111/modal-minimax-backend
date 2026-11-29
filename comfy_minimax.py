import subprocess
import modal

# 绑定同一个存储卷
vol = modal.Volume.from_name("minimax-h3-models", create_if_missing=True)

# 构建包含最新 ComfyUI 与 ComfyUI-Manager 的容器镜像
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "wget", "ffmpeg", "libgl1", "libglib2.0-0")
    .run_commands(
        "git clone https://github.com/comfyanonymous/ComfyUI.git /root/ComfyUI",
        "cd /root/ComfyUI && pip install -r requirements.txt",
        "git clone https://github.com/ltdrdata/ComfyUI-Manager.git /root/ComfyUI/custom_nodes/ComfyUI-Manager",
        "git clone https://github.com/kijai/ComfyUI-KJNodes.git /root/ComfyUI/custom_nodes/ComfyUI-KJNodes",
        "pip install -r /root/ComfyUI/custom_nodes/ComfyUI-KJNodes/requirements.txt",
        "pip install sageattention",
    )
)

app = modal.App("minimax-h3-comfyui", image=image)

@app.function(
    gpu="L4",             # Modal 支持的 24GB 显存显卡（也可填 "A10G"）
    memory=65536,         # 保留 64GB 系统内存，确保大模型分步卸载不崩溃
    volumes={"/root/ComfyUI/models_external": vol},
    timeout=3600,
    scaledown_window=120,
)

@modal.concurrent(max_inputs=1)
@modal.web_server(8188, startup_timeout=180)
def ui():
    # 确保 Volume 目录完整，并软链接到 ComfyUI 默认模型目录，解除 CORS 限制
    cmd = """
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
    ln -s /root/ComfyUI/models_external/loras /root/ComfyUI/models/loras && \
    python /root/ComfyUI/main.py --listen 0.0.0.0 --port 8188 --enable-cors-header "*" --use-sage-attention
    """
    subprocess.Popen(cmd, shell=True)