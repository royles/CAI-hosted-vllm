"""Gradio chat page for the vLLM application started by serve.py.

This file is its own Cloudera AI application, in a separate container
from serve.py. Gradio listens on 127.0.0.1:$CDSW_APP_PORT.

The page always starts, even with no endpoint. The endpoint and model
are fields on the page, so they can be set or changed at any time.
The endpoint field starts from VLLM_BASE_URL, which should be the
serve application's OpenAI base URL, for example
https://<serve-subdomain>.$CDSW_DOMAIN/v1.

The two containers do not share a network namespace, so this page
cannot reach vLLM on loopback.
"""

import os

import gradio as gr
from openai import OpenAI

# Same id serve.py passes to `vllm serve`.
DEFAULT_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
# This container's proxied port. Independent of the port serve.py binds.
APP_PORT = int(os.environ.get("CDSW_APP_PORT", "8090"))
# Optional. Empty means "set it on the page".
DEFAULT_ENDPOINT = os.environ.get("VLLM_BASE_URL", "").strip()
# vLLM ignores the key unless serve.py is given one, but the client needs a value.
API_KEY = os.environ.get("VLLM_API_KEY", "EMPTY")


def client_for(endpoint):
    return OpenAI(base_url=endpoint.strip().rstrip("/") + "/", api_key=API_KEY, timeout=60)


def check(endpoint):
    """Report whether the endpoint answers and which models it serves."""
    if not endpoint.strip():
        return "No endpoint set. Enter the serve application's /v1 URL."
    try:
        ids = [model.id for model in client_for(endpoint).models.list().data]
    except Exception as exc:
        return f"Not reachable: {exc}"
    return "Reachable. Models: " + (", ".join(ids) or "(none)")


def chat(message, history, endpoint, model):
    if not endpoint.strip():
        yield "No endpoint set. Enter the serve application's /v1 URL above."
        return
    messages = history + [{"role": "user", "content": message}]
    reply = ""
    try:
        stream = client_for(endpoint).chat.completions.create(
            model=model.strip() or DEFAULT_MODEL,
            messages=messages,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                reply += chunk.choices[0].delta.content
                yield reply
    except Exception as exc:
        yield f"Request to {endpoint} failed: {exc}"


with gr.Blocks(title="Llama 3.2 3B chat") as demo:
    gr.Markdown("## Llama 3.2 3B chat")
    with gr.Row():
        endpoint = gr.Textbox(
            label="vLLM endpoint",
            value=DEFAULT_ENDPOINT,
            placeholder="https://<serve-subdomain>.<CDSW_DOMAIN>/v1",
            scale=3,
        )
        model = gr.Textbox(label="Model", value=DEFAULT_MODEL, scale=2)
    with gr.Row():
        check_button = gr.Button("Check endpoint", scale=0)
        status = gr.Textbox(
            label="Status",
            value="" if DEFAULT_ENDPOINT else "No endpoint set.",
            interactive=False,
            scale=4,
        )
    check_button.click(check, inputs=endpoint, outputs=status)
    gr.ChatInterface(chat, additional_inputs=[endpoint, model])

print(f"Gradio will listen on http://127.0.0.1:{APP_PORT}")
demo.launch(server_name="127.0.0.1", server_port=APP_PORT)
