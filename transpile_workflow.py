import json
import subprocess
import time
import urllib.request
from pathlib import Path
import modal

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
        "pip install 'comfy-script[default]'",
    )
)

vol = modal.Volume.from_name("minimax-h3-models", create_if_missing=True)
app = modal.App("transpile-workflow", image=image)


@app.function(
    volumes={"/models_vol": vol},
    timeout=600,
)
def run_transpile(workflow_json_str: str, output_filename: str = "minimax_h3_transpiled.py"):
    """在纯 CPU 环境下启动无头 ComfyUI，过滤前端 UI 节点并将 API 工作流转译为 ComfyScript 代码"""
    extra_paths = """
modal_models:
    base_path: /models_vol/
    diffusion_models: diffusion_models/
    text_encoders: text_encoders/
    vae: vae/
    loras: loras/
"""
    with open("/root/ComfyUI/extra_model_paths.yaml", "w", encoding="utf-8") as f:
        f.write(extra_paths)

    # 纯 CPU 模式启动无界面 ComfyUI，无需排队申请 GPU
    proc = subprocess.Popen(
        ["python", "/root/ComfyUI/main.py", "--cpu", "--listen", "127.0.0.1", "--port", "8188"]
    )

    try:
        object_info = {}
        for _ in range(60):
            try:
                with urllib.request.urlopen("http://127.0.0.1:8188/object_info", timeout=2) as resp:
                    object_info = json.loads(resp.read().decode("utf-8"))
                    break
            except Exception:
                time.sleep(2)
        else:
            raise RuntimeError("ComfyUI 服务端启动超时，未能获取 /object_info")

        # 自动剔除纯前端控制/展示节点（如国产组开关 '忽略多组孤海' 等）
        raw_workflow = json.loads(workflow_json_str)
        clean_workflow = {}
        skipped_nodes = []

        for node_id, node_data in raw_workflow.items():
            class_type = node_data.get("class_type")
            if class_type in object_info:
                clean_workflow[node_id] = node_data
            else:
                skipped_nodes.append((node_id, class_type))

        if skipped_nodes:
            print(f"🧹 已自动过滤 {len(skipped_nodes)} 个非后端计算节点: {skipped_nodes}")

        with open("/root/workflow_clean.json", "w", encoding="utf-8") as f:
            json.dump(clean_workflow, f, ensure_ascii=False, indent=2)

        # 直接捕获 stdout 中的转译结果并写入存储卷
        result = subprocess.run(
            ["python", "-m", "comfy_script.transpile", "/root/workflow_clean.json", "--api", "http://127.0.0.1:8188/"],
            capture_output=True,
            text=True,
            check=True,
        )

        output_path = f"/models_vol/{output_filename}"
        with open(output_path, "w", encoding="utf-8") as dst:
            dst.write(result.stdout)

        vol.commit()
        print(f"✅ 转译完成并已保存至 Volume 根目录: {output_filename}")
    finally:
        proc.terminate()


@app.local_entrypoint()
def main(
    json_path: str = "/content/workflows/H3无损融合单采【官方满血API画布级本地流】_api -删除国产忽略多组孤海-未绕过preview.json",
    output_name: str = "minimax_h3_transpiled.py",
):
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到工作流文件: {path}")

    workflow_str = path.read_text(encoding="utf-8")
    call = run_transpile.spawn(workflow_str, output_name)
    print(f"🚀 已提交云端异步转译任务 (Call ID: {call.object_id})")
    print(f"📂 完成后可前往 Modal Storage -> minimax-h3-models 下载: {output_name}")