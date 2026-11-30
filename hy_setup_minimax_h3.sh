cat << 'EOF' > /root/setup_minimax_h3.sh
#!/bin/bash
set -e

echo "=================================================="
echo "🚀 开始部署 MiniMax H3 ComfyUI 环境与模型"
echo "=================================================="

# 0. 配置 Git 国内镜像加速 (已验证 gh-proxy.com 可用) 与大仓库缓冲
echo "🌐 [0/5] 配置 GitHub 镜像加速与网络参数..."
git config --global http.sslVerify false
git config --global http.postBuffer 524288000
git config --global --unset-all url."https://ghfast.top/https://github.com/".insteadOf 2>/dev/null || true
git config --global --unset-all url."https://gh-proxy.com/https://github.com/".insteadOf 2>/dev/null || true
git config --global url."https://gh-proxy.com/https://github.com/".insteadOf "https://github.com/"

# 1. 安装基础系统依赖
echo "📦 [1/5] 安装系统依赖 (git, wget, ffmpeg, libgl1)..."
apt-get update && apt-get install -y git wget ffmpeg libgl1 libglib2.0-0

# 2. 克隆 ComfyUI 本体及 Custom Nodes (自动清理上次中断的残缺目录)
echo "📥 [2/5] 克隆 ComfyUI 与 Custom Nodes..."
if [ -d "/root/ComfyUI" ] && [ ! -f "/root/ComfyUI/main.py" ]; then
    echo "🧹 检测到残缺的 ComfyUI 目录，正在清理重拉..."
    rm -rf /root/ComfyUI
fi

if [ ! -d "/root/ComfyUI" ]; then
    git clone https://github.com/comfyanonymous/ComfyUI.git /root/ComfyUI
fi

cd /root/ComfyUI
pip install --upgrade pip
pip install -r requirements.txt

mkdir -p /root/ComfyUI/custom_nodes
cd /root/ComfyUI/custom_nodes

# 辅助函数：安全克隆或更新节点（自动清理半成品目录）
clone_node() {
    local repo_url="$1"
    local dir_name="$2"
    if [ -d "$dir_name" ] && [ ! -d "$dir_name/.git" ]; then
        rm -rf "$dir_name"
    fi
    if [ ! -d "$dir_name" ]; then
        git clone "$repo_url" "$dir_name"
    fi
}

# ComfyUI-Manager
clone_node "https://github.com/ltdrdata/ComfyUI-Manager.git" "ComfyUI-Manager"

# ComfyUI-KJNodes
clone_node "https://github.com/kijai/ComfyUI-KJNodes.git" "ComfyUI-KJNodes"
pip install -r /root/ComfyUI/custom_nodes/ComfyUI-KJNodes/requirements.txt

# ComfyUI-VideoHelperSuite
clone_node "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git" "ComfyUI-VideoHelperSuite"
pip install -r /root/ComfyUI/custom_nodes/ComfyUI-VideoHelperSuite/requirements.txt

# 3. 安装推理加速与 Worker 运行依赖
echo "⚡ [3/5] 安装 sageattention, comfy-script, supabase 等依赖..."
pip install sageattention "comfy-script[default]" supabase requests "fastapi[standard]" huggingface_hub hf_transfer

# 4. 配置模型存储目录与软链接 (存放于 /hy-tmp/models 避免撑爆系统盘)
echo "🔗 [4/5] 绑定模型目录软链接..."
MODEL_BASE="/hy-tmp/models"
for dir in diffusion_models text_encoders vae loras; do
    mkdir -p "${MODEL_BASE}/${dir}"
    rm -rf "/root/ComfyUI/models/${dir}"
    ln -s "${MODEL_BASE}/${dir}" "/root/ComfyUI/models/${dir}"
done

# 5. 使用国内镜像高速下载全部 6 个模型
echo "⬇️ [5/5] 开始从 HuggingFace 镜像站下载模型..."
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_ENABLE_HF_TRANSFER="1"
export PYTHONUNBUFFERED="1"

python3 - << 'PYEOF'
import os
import shutil
from huggingface_hub import hf_hub_download, list_repo_files

MODEL_BASE = "/hy-tmp/models"

candidate_repos = [
    "Comfy-Org/MiniMax-H3",
    "Winnougan/Cobijada_Minimax-H3_Hybrid_Pruned_ComfyUI",
    "lightx2v/Minimax-h3-Turbo",
    "ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot",
]

print("🔍 正在检索远程仓库文件列表...")
repo_file_map = {repo: list_repo_files(repo) for repo in candidate_repos}

tasks = [
    ("Cobijada_H3_Hybrid_Uncensored_pruned_hybrid_int8_convrot_pruned.safetensors", "diffusion_models"),
    ("qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "text_encoders"),
    ("qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors", "text_encoders"),
    ("minimax_h3_video_vae_fp16.safetensors", "vae"),
    ("minimax_h3_audio_vae_fp32.safetensors", "vae"),
    ("minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors", "loras"),
]

for target_filename, dest_folder in tasks:
    dest_path = os.path.join(MODEL_BASE, dest_folder, target_filename)
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1024:
        print(f"⏭️ 已存在，跳过: {target_filename}")
        continue

    found = False
    for repo_id, files in repo_file_map.items():
        matched = [f for f in files if f.endswith(target_filename)]
        if matched:
            real_path = matched[0]
            print(f"⬇️ 正在从 {repo_id} 下载: {real_path}")
            cached_path = hf_hub_download(repo_id=repo_id, filename=real_path)
            shutil.move(cached_path, dest_path)
            print(f"✅ 已保存至: {dest_path}")
            found = True
            break

    if not found:
        raise FileNotFoundError(f"❌ 在所有候选仓库中均未找到: {target_filename}")

print("🎉 全部 6 个模型已下载并就位！")
PYEOF

echo "=================================================="
echo "✅ 部署全部完成！你可以运行以下命令测试启动 ComfyUI："
echo "python /root/ComfyUI/main.py --listen 0.0.0.0 --port 8188 --use-sage-attention"
echo "=================================================="
EOF

chmod +x /root/setup_minimax_h3.sh