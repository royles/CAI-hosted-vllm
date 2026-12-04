import subprocess
import os


#Sanity check GPU Capacity and availability
import torch
print('Torch Version: ',torch.__version__)
print('Cuda Available: ',torch.cuda.is_available())
print('GPU Count: ',torch.cuda.device_count())
print('Device id: ',torch.cuda.current_device())
print('Cuda Version: ',torch.version.cuda)
#12.8

port=int(os.getenv("CDSW_APP_PORT", "8090"))

cmd = f'vllm serve unsloth/Meta-Llama-3.1-8B-Instruct'\
  ' --tensor-parallel-size 1'\
  ' --gpu-memory-utilization 0.90'\
  ' --max-num-seqs 256'\
  ' --enable-auto-tool-choice'\
  ' --tool-call-parser llama3_json'\
  ' --dtype bfloat16'\
  ' --max-model-len 8192'\
  ' --port 8090'\
  ' --host 127.0.0.1'

try:
  subprocess.run(cmd, shell=True)
except subprocess.CalledProcessError as e:
  print(f"An error occurred: {e}")
  
