
import ollama
import time

client = ollama.Client(host="http://127.0.0.1:11434")

print("Testing LLM...")

start = time.perf_counter()

response = client.generate(
    model="qwen2.5-coder:7b",
    prompt="Explain what a Python class is in 3 sentences.",
    options={"temperature": 0}
)

print(response.response)
print(f"Response time: {time.perf_counter() - start:.2f} seconds")

print("\nTesting Embeddings...")

result = client.embed(
    model="nomic-embed-text",
    input="search_query: Python authentication function"
)

vector = result.embeddings[0]

print("Embedding dimension:", len(vector))
print("First 5 values:", vector[:5])

print("\nAll models are working!")
