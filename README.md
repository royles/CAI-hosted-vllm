# CAI-hosted-vllm

Serve [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) with vLLM on one T1-class GPU, and open a Gradio chat on the Cloudera AI app port. Built with Llama.

A T1-class card is one ~16 GB GPU (T4-class, compute capability 7.5). The server uses that single GPU, float16, and an 8192-token context. The model supports 128k tokens and JSON tool calls. It has no thinking or reasoning mode.

## Run

Create two applications in the same project. Each runs in its own container and listens on `127.0.0.1:$CDSW_APP_PORT`. The serve application needs one GPU. Accept the Llama 3.2 license on Hugging Face and set `HF_TOKEN` on that application before the first download.

| Application | Script | Listens on |
| --- | --- | --- |
| Model | `serve.py` | `127.0.0.1:$CDSW_APP_PORT` |
| Chat | `ui.py` | `127.0.0.1:$CDSW_APP_PORT` |

`install.py` installs into the current environment and does not create a virtualenv. Run it once in each application's runtime. The chat page starts with or without an endpoint. It has an editable endpoint field (the model application's OpenAI base URL, such as `https://<serve-subdomain>.<CDSW_DOMAIN>/v1`), a model field, and a **Check endpoint** button. The chat container cannot reach vLLM on loopback.

| Variable | Where | Purpose |
| --- | --- | --- |
| `CDSW_APP_PORT` | both, set by Cloudera AI | Port that application listens on. |
| `VLLM_BASE_URL` | `ui.py`, optional | Initial value of the endpoint field. Can be changed on the page. |
| `VLLM_API_KEY` | `ui.py`, optional | API key sent to the endpoint. Defaults to `EMPTY`. |
| `HF_TOKEN` | `serve.py` | Hugging Face token for the gated model download. |
