import requests
import time
from concurrent.futures import ThreadPoolExecutor

url = "http://localhost:8000/v1/chat/completions"

questions = [
    "Explain RAG architecture.",
    "What is a vector database?",
    "Explain transformer architecture.",
    "What is attention mechanism?"
]

def send_request(question):

    payload = {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "user", "content": question}
        ],
        "max_tokens": 100,
        "temperature": 0.2
    }

    start = time.perf_counter()

    try:
        response = requests.post(url, json=payload, timeout=300)
        response.raise_for_status()

        result = response.json()

        latency = time.perf_counter() - start

        usage = result.get("usage", {})
        completion_tokens = usage.get("completion_tokens", 0)
        prompt_tokens = usage.get("prompt_tokens", 0)

        return {
            "question": question,
            "answer": result["choices"][0]["message"]["content"],
            "latency": round(latency, 2),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tokens_per_second": round(completion_tokens / latency, 2)
        }

    except requests.RequestException as e:
        return {"question": question, "error": str(e)}


start = time.perf_counter()

with ThreadPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(send_request, questions))

total_time = time.perf_counter() - start

print("\n========== BENCHMARK RESULTS ==========")
print("Concurrent requests:", len(questions))
print("Workers:", 4)
print("Total execution time:", round(total_time, 2), "seconds")

for i, result in enumerate(results, start=1):

    print(f"\n--- Request {i} ---")
    print("Question:", result["question"])

    if "error" in result:
        print("Error:", result["error"])
        continue

    print("Answer:", result["answer"])
    print("Latency:", result["latency"], "seconds")
    print("Prompt tokens:", result["prompt_tokens"])
    print("Generated tokens:", result["completion_tokens"])
    print("Generation speed:", result["tokens_per_second"], "tokens/sec")