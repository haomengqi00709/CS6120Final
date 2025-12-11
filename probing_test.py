from transformers import AutoModelForCausalLM, AutoTokenizer
import torch, time

model_name = "Qwen/Qwen3-0.6B"

# ----- Device & dtype -----
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
dtype = torch.float16 if device.type == "mps" else "auto"

# ----- Load -----
t_load0 = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=dtype,
)
model.to(device)
t_load1 = time.perf_counter()

# ----- Prompt -----
prompt = "translate the following text from English to Chinese: I am a student, I had a very good day today. I am very happy. What is your name? How are you? You look very nice.You look very sexy, do you have a boyfriend?"
messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False
)

# ----- Tokenize inputs -----
t_tok0 = time.perf_counter()
model_inputs = tokenizer([text], return_tensors="pt").to(device)
t_tok1 = time.perf_counter()

# Helper to get accurate wall time on MPS
def _sync():
    if device.type == "mps":
        torch.mps.synchronize()

# ----- Generate (timed) -----
gen_kwargs = dict(
    max_new_tokens=512,      # 32768 is huge; 512 is better for quick benchmarking. Increase if you want.
    do_sample=False,         # deterministic speed test
    use_cache=True
)

_sync()
t_gen0 = time.perf_counter()
with torch.inference_mode():
    generated_ids = model.generate(**model_inputs, **gen_kwargs)
_sync()
t_gen1 = time.perf_counter()

# ----- Post-process output -----
output_ids_all = generated_ids[0]
new_token_count = output_ids_all.size(0) - model_inputs.input_ids[0].size(0)

# If you still want to parse "thinking" content; keep your original logic
output_ids = output_ids_all[len(model_inputs.input_ids[0]):].tolist()
try:
    # rindex finding 151668 (</think>)
    idx = len(output_ids) - output_ids[::-1].index(151668)
except ValueError:
    idx = 0

thinking_content = tokenizer.decode(output_ids[:idx], skip_special_tokens=True).strip("\n")
content = tokenizer.decode(output_ids[idx:], skip_special_tokens=True).strip("\n")

print("content:", content)

# ----- Report timings -----
load_time_s = t_load1 - t_load0
tok_time_s  = t_tok1 - t_tok0
gen_time_s  = t_gen1 - t_gen0
tok_per_sec = (new_token_count / gen_time_s) if gen_time_s > 0 else float("nan")

print("\n==== Benchmark ====")
print(f"Device: {device.type.upper()}")
print(f"Input tokens: {model_inputs.input_ids[0].size(0)}")
print(f"New tokens generated: {new_token_count}")
print(f"Model load time: {load_time_s:.3f} s")
print(f"Tokenization time: {tok_time_s:.3f} s")
print(f"Generation time: {gen_time_s:.3f} s")
print(f"Throughput: {tok_per_sec:.2f} tokens/s")

# Optional: show versions for reproducibility
import transformers, sys
print(f"PyTorch: {torch.__version__} | Transformers: {transformers.__version__} | Python: {sys.version.split()[0]}")
