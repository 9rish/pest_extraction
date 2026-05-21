"""
Run this first to benchmark your Ollama setup and find the fastest config.
python check_ollama_speed.py
"""
import ollama
import time
import json

TEST_QUERY  = "Control girdle beetle in soybean?"
TEST_ANSWER = "सोयाबीन में गर्डल बीटल के नियंत्रण के लिए बीटा-साइफ्लुथ्रिन 15 ml प्रति पम्प।"

SIMPLE_PROMPT = """/no_think
Extract pests and pesticides from this text. Return ONLY JSON:
{"pests": ["pest names"], "pesticides": ["chemical names"]}

QUERY: """ + TEST_QUERY + """
ANSWER: """ + TEST_ANSWER

def benchmark(model, prompt, label):
    try:
        t0 = time.time()
        r = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}])
        elapsed = time.time() - t0
        print(f"  {label}: {elapsed:.1f}s  |  response: {r['message']['content'][:80]}")
        return elapsed
    except Exception as e:
        print(f"  {label}: ERROR — {e}")
        return 999

print("=" * 60)
print("Ollama speed benchmark")
print("=" * 60)

## Check what models are available
models = []

try:
    models = [m['name'] for m in ollama.list()['models']]
    print(f"\nAvailable models: {models}\n")
except Exception as e:
    print(f"Could not list models: {e}\n")

print("--- Testing with /no_think prefix (fast mode) ---")
benchmark("qwen3", SIMPLE_PROMPT, "qwen3 (simple prompt)")

print("\n--- Testing smaller/faster models if available ---")
for m in ["qwen3:8b", "qwen3:4b", "gemma2:2b", "llama3.2:3b", "phi3:mini"]:
    if any(m in mod for mod in models):
        benchmark(m, SIMPLE_PROMPT, m)

print("\n--- Testing num_ctx reduction (reduces memory + time) ---")
try:
    t0 = time.time()
    r = ollama.chat(
        model="qwen3",
        messages=[{"role": "user", "content": SIMPLE_PROMPT}],
        options={"num_ctx": 1024}   # reduce context window
    )
    print(f"  qwen3 num_ctx=1024: {time.time()-t0:.1f}s")
except Exception as e:
    print(f"  num_ctx test: {e}")

print("\n--- Testing concurrent calls ---")
import threading
results = {}
def call_model(model, idx):
    t0 = time.time()
    try:
        ollama.chat(model=model, messages=[{"role":"user","content": SIMPLE_PROMPT}])
        results[idx] = time.time() - t0
    except Exception as e:
        results[idx] = f"ERR:{e}"

t0 = time.time()
threads = [
    threading.Thread(target=call_model, args=("qwen3", 0)),
    threading.Thread(target=call_model, args=("gemma2:9b", 1)),
]
for t in threads: t.start()
for t in threads: t.join()
total = time.time() - t0
print(f"  Sequential would be: {sum(v for v in results.values() if isinstance(v,float)):.1f}s")
print(f"  Concurrent actual:   {total:.1f}s")
print(f"  Speedup: {sum(v for v in results.values() if isinstance(v,float))/total:.1f}x")