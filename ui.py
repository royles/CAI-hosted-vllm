#!pip install gradio
#!pip install openai

import gradio as gr

gr.load_chat("http://localhost/v1/", 
             model="llama3.1").launch(server_name="127.0.0.1", server_port=8090)
