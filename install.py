"""Install vLLM and the chat UI libraries into this session.

Cloudera AI already provides the Python environment. This script installs
into that environment with the current interpreter. It does not create a
virtualenv. Run it once, then serve.py, then ui.py.
"""

import subprocess
import sys


def run(args):
    print("+", " ".join(args))
    subprocess.run(args, check=True)


pip = [sys.executable, "-m", "pip", "install"]

# Latest stable vLLM. It brings its own torch build.
run(pip + ["vllm"])

# Some session images ship NumPy/pandas builds whose dtypes disagree with
# the wheels vLLM just installed. Upgrade them in place afterwards.
run(pip + ["--upgrade", "numpy", "pandas"])

# Gradio hosts the chat page. The openai package is the client Gradio uses
# to call vLLM's OpenAI-compatible API.
run(pip + ["gradio", "openai"])


# Confirm the imports, not only that pip reported success.
PROBE = r"""
import sys
print("python", sys.version.split()[0])
modules = ("vllm", "torch", "numpy", "pandas", "gradio", "openai")
for name in modules:
    try:
        module = __import__(name)
    except Exception as exc:
        print(f"{name}: import failed: {exc}")
        raise SystemExit(1)
    print(f"{name} {getattr(module, '__version__', 'imported')}")

import torch
print("torch cuda build", torch.version.cuda)
print("cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu count", torch.cuda.device_count())
    print("gpu0", torch.cuda.get_device_name(0))
    major, minor = torch.cuda.get_device_capability(0)
    print(f"compute capability {major}.{minor}")
"""

print("\n--- dependency probe ---")
run([sys.executable, "-c", PROBE])
run(["vllm", "--version"])
