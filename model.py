import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


model="meta-llama/Llama-3.1-8B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model)

model = AutoModelForCausalLM.from_pretrained(
    model,torch_dtype=torch.bfloat16,device_map="cuda")