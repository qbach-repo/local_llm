import argparse
import os
import threading
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer

MODEL_PATHS = {
    name.replace("_model", ""): os.path.join(".", name)
    for name in os.listdir(".")
    if name.endswith("_model") and os.path.isdir(name)
}

if not MODEL_PATHS:
    print("❌ No models found! Please download a model first.")
    exit(1)

parser = argparse.ArgumentParser(description="Local Terminal LLM Chat with Streaming")
parser.add_argument(
    "--model",
    type=str,
    default=list(MODEL_PATHS.keys())[0],
    choices=MODEL_PATHS.keys(),
    help=f"Choose which model to run: {', '.join(MODEL_PATHS.keys())}"
)
args = parser.parse_args()
model_key = args.model
model_path = MODEL_PATHS[model_key]

print(f"📦 Loading model: {model_key} from {model_path} ...")

tokenizer = AutoTokenizer.from_pretrained(model_path)

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

try:
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        device_map="auto",
        low_cpu_mem_usage=True,
        use_safetensors=True
    )
except RuntimeError as e:
    print(f"❌ Failed to load model: {e}")
    print("Try using a smaller model or enabling 8-bit quantization.")
    exit(1)

print("✅ Model loaded! Type 'exit' or 'quit' to stop.")

while True:
    prompt = input("\nYou: ")
    if prompt.lower() in ["exit", "quit"]:
        break

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    streamer = TextIteratorStreamer(tokenizer, skip_special_tokens=True, timeout=10.0)

    thread = threading.Thread(
        target=model.generate,
        kwargs={
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "max_new_tokens": 200,
            "do_sample": True,
            "temperature": 0.7,
            "streamer": streamer
        }
    )
    thread.start()

    print("LLM: ", end="", flush=True)
    for token in streamer:
        print(token, end="", flush=True)
    print()
