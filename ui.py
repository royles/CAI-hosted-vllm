"""Gradio chat page for the vLLM server started by serve.py.

Cloudera AI proxies CDSW_APP_PORT, so Gradio listens on
127.0.0.1:$CDSW_APP_PORT. vLLM stays on VLLM_PORT (default 8000).

When this page runs on a worker, set
VLLM_BASE_URL=http://$CDSW_MASTER_IP:$VLLM_PORT/v1
so the client calls the master instead of the worker's loopback.
"""

import json
import os
import urllib.request

import gradio as gr

# Same id serve.py passes to `vllm serve`.
MODEL = "meta-llama/Llama-3.2-3B-Instruct"
VLLM_PORT = os.environ.get("VLLM_PORT", "8000")
APP_PORT = int(os.environ.get("CDSW_APP_PORT", "8090"))
BASE_URL = os.environ.get("VLLM_BASE_URL", f"http://127.0.0.1:{VLLM_PORT}/v1")


def probe():
    """Confirm the UI libraries and that vLLM is already answering."""
    print("--- dependency probe ---")
    print("gradio", gr.__version__)
    try:
        import openai
        print("openai", openai.__version__)
    except Exception as exc:
        print("openai client is not importable:", exc)
        print("run install.py in this environment first")
        raise SystemExit(1)

    if str(APP_PORT) == str(VLLM_PORT):
        raise SystemExit(
            f"CDSW_APP_PORT ({APP_PORT}) matches VLLM_PORT. "
            "They must be different ports."
        )

    url = BASE_URL.rstrip("/") + "/models"
    print("checking", url)
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            body = json.loads(response.read().decode())
    except Exception as exc:
        print(f"vLLM is not reachable at {BASE_URL}: {exc}")
        print("Start serve.py in this session, then run ui.py again.")
        raise SystemExit(1)

    ids = [item.get("id") for item in body.get("data", [])]
    print("models:", ", ".join(str(item) for item in ids) or "(none)")
    if MODEL not in ids:
        print(f"warning: {MODEL} is not served by this vLLM process")


probe()

# Trailing slash so clients join /chat/completions onto /v1/ rather than
# replacing the /v1 path segment.
gr.load_chat(BASE_URL.rstrip("/") + "/", model=MODEL).launch(
    server_name="127.0.0.1",
    server_port=APP_PORT,
)
