"""Serve Llama 3.2 3B Instruct with vLLM on one T1-class GPU.

A T1-class card here is a single ~16 GB GPU such as an NVIDIA T4
(compute capability 7.5). The weights are about 6 GB in float16, so the
model fits on that card with no quantization and no tensor parallel.

ui.py is the page Cloudera AI proxies, so this process listens on
127.0.0.1:$VLLM_PORT (default 8000) and does not take CDSW_APP_PORT.

Llama 3.2 3B Instruct can emit JSON tool calls. It has no thinking or
reasoning channel, so there is no --reasoning-parser.
"""

import os
import shutil
import subprocess
import sys

# Keep this id identical in ui.py. vLLM publishes it as the model name.
MODEL = "meta-llama/Llama-3.2-3B-Instruct"
HOST = "127.0.0.1"
PORT = int(os.environ.get("VLLM_PORT", "8000"))


def check_port():
    app_port = os.environ.get("CDSW_APP_PORT")
    if app_port and int(app_port) == PORT:
        raise SystemExit(
            f"VLLM_PORT ({PORT}) is the same as CDSW_APP_PORT. "
            "The Gradio UI needs the app port. Choose another VLLM_PORT."
        )


def probe():
    """Print package and GPU facts, then release the GPU before vLLM starts.

    The probe runs in a child process. Importing torch here would keep a
    CUDA context open in this process and steal memory from vLLM.
    """
    print("--- dependency probe ---")
    if shutil.which("nvidia-smi"):
        subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv",
            ],
            check=False,
        )
    else:
        print("nvidia-smi is not on PATH")

    code = r"""
import sys
print("python", sys.version.split()[0])
try:
    import torch
    import vllm
except Exception as exc:
    print("missing dependency:", exc)
    print("run install.py in this environment first")
    raise SystemExit(1)

print("torch", torch.__version__, "cuda build", torch.version.cuda)
print("vllm", vllm.__version__)
if not torch.cuda.is_available():
    print("CUDA is not available. This server needs one GPU.")
    raise SystemExit(1)

count = torch.cuda.device_count()
name = torch.cuda.get_device_name(0)
major, minor = torch.cuda.get_device_capability(0)
gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"gpu count {count}")
print(f"gpu0 {name}  cc {major}.{minor}  {gib:.1f} GiB")
if count != 1:
    print("only gpu0 is used; tensor parallel is 1")
# T1-class target is a T4 (cc 7.5). Anything older cannot run this build.
if major < 7 or (major == 7 and minor < 5):
    print("this GPU is older than a T1-class card (T4, cc 7.5)")
    raise SystemExit(1)
if gib < 14:
    print("warning: under 14 GiB; lower --max-model-len if startup runs out of memory")
"""
    result = subprocess.run([sys.executable, "-c", code])
    if result.returncode != 0:
        raise SystemExit(result.returncode)

    # Gated Hugging Face repo. A cached copy can still start without the token.
    if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
        print(
            "No HF_TOKEN or HUGGING_FACE_HUB_TOKEN. "
            "Accept the Llama 3.2 license and export HF_TOKEN before the first download."
        )


def main():
    check_port()
    if shutil.which("vllm") is None:
        raise SystemExit("vllm is not on PATH. Run install.py first.")
    probe()

    cmd = [
        "vllm", "serve", MODEL,
        # One card. Splitting a 3B model across GPUs only adds overhead.
        "--tensor-parallel-size", "1",
        # The checkpoint is bfloat16. A T1-class T4 has no bfloat16 units
        # (those start at compute capability 8.0), so float16 is the fastest
        # dtype this GPU can run. 3B does not need quantization on 16 GB.
        "--dtype", "float16",
        # The model card allows 128k tokens. One 128k KV cache does not fit
        # beside the weights on 16 GB. 8192 is the context RoPE was trained
        # at before scaling, and it still leaves room for several chats.
        "--max-model-len", "8192",
        # This card decodes a 3B model at a few dozen tokens per second in
        # total. A small cap keeps one chat from waiting behind a long queue.
        "--max-num-seqs", "16",
        # Tool schemas and the system prompt are sent on every turn.
        # Prefix caching skips re-reading that repeated front of the prompt.
        "--enable-prefix-caching",
        # JSON tool calls, mapped into the OpenAI tool_calls field.
        # The checkpoint's own chat template already accepts tools, so no
        # extra Jinja file is required. The pythonic tool format needs that
        # extra template and cannot mix normal text with a tool call.
        # No --reasoning-parser: this model has no thinking channel.
        "--enable-auto-tool-choice",
        "--tool-call-parser", "llama3_json",
        "--host", HOST,
        "--port", str(PORT),
    ]
    print("starting:", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        print(f"vLLM exited with status {exc.returncode}")
        raise SystemExit(exc.returncode)


if __name__ == "__main__":
    main()
