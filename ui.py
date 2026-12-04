"""Gradio chat page for the vLLM application started by serve.py.

This file is its own Cloudera AI application, in a separate container
from serve.py. Gradio listens on 127.0.0.1:$CDSW_APP_PORT.

The two containers do not share a network namespace, so this page
cannot call vLLM on loopback. Set VLLM_BASE_URL to the serve
application's OpenAI base URL, for example
https://<serve-subdomain>.$CDSW_DOMAIN/v1.
"""

import json
import os
import urllib.request

import gradio as gr

# Same id serve.py passes to `vllm serve`.
MODEL = "meta-llama/Llama-3.2-3B-Instruct"
# This container's proxied port. Independent of the port serve.py binds.
APP_PORT = int(os.environ.get("CDSW_APP_PORT", "8090"))
BASE_URL = os.environ.get("VLLM_BASE_URL", "").strip()


def probe():
    """Confirm the UI libraries and that the other app's vLLM is answering."""
    print("--- dependency probe ---")
    print("gradio", gr.__version__)
    try:
        import openai
        print("openai", openai.__version__)
    except Exception as exc:
        print("openai client is not importable:", exc)
        print("run install.py in this environment first")
        raise SystemExit(1)

    print(f"Gradio will listen on http://127.0.0.1:{APP_PORT}")
    if not BASE_URL:
        domain = os.environ.get("CDSW_DOMAIN", "<CDSW_DOMAIN>")
        print("Set VLLM_BASE_URL to the serve application's OpenAI URL.")
        print(f"Example: https://<serve-subdomain>.{domain}/v1")
        raise SystemExit(1)

    url = BASE_URL.rstrip("/") + "/models"
    print("checking", url)
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            body = json.loads(response.read().decode())
    except Exception as exc:
        print(f"vLLM is not reachable at {BASE_URL}: {exc}")
        print("Start the serve.py application, and point VLLM_BASE_URL at it.")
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
