# CAI-hosted-vllm

Serve [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) with vLLM on one T1-class GPU, and open a Gradio chat on the Cloudera AI app port. Built with Llama.

A T1-class card is one ~16 GB GPU (T4-class, compute capability 7.5). The server uses that single GPU, float16, and an 8192-token context. The model supports 128k tokens and JSON tool calls. It has no thinking or reasoning mode.

## Run

The session needs one GPU. Accept the Llama 3.2 license on Hugging Face and export `HF_TOKEN` before the first download.

```bash
python install.py   # once; installs into the current environment
python serve.py     # OpenAI API on 127.0.0.1:8000
python ui.py        # Gradio on 127.0.0.1:$CDSW_APP_PORT
```

`install.py` does not create a virtualenv. `serve.py` prints a dependency and GPU probe, then starts vLLM. `ui.py` checks that the server is up before it binds the app port.

| Variable | Default | Purpose |
| --- | --- | --- |
| `VLLM_PORT` | `8000` | vLLM listen port. Must not be `CDSW_APP_PORT`. |
| `CDSW_APP_PORT` | set by Cloudera AI | Gradio listen port. |
| `VLLM_BASE_URL` | `http://127.0.0.1:$VLLM_PORT/v1` | Where the UI sends chat requests. On a worker, set this to `http://$CDSW_MASTER_IP:$VLLM_PORT/v1`. |
| `HF_TOKEN` | unset | Hugging Face token for the gated model download. |
