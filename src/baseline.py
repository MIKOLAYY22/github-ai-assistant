from ollama import Client
from time import perf_counter

MODEL = "qwen2.5-coder:7b"

client = Client(
    host="http://127.0.0.1:11434"
)


def generate_answer(question):
    prompt = f"""
You are a software engineering assistant.
Answer the following question about the Flask repository.

Give a concise and accurate answer.
If you do not know the answer, say so.

Question: {question}

Answer:
"""

    start = perf_counter()

    response = client.generate(
        model=MODEL,
        prompt=prompt,
        options={
            "temperature": 0,
            "num_predict": 512,
            "num_ctx": 8192
        }
    )

    elapsed = perf_counter() - start

    return {
        "question": question,
        "answer": response["response"].strip(),
        "response_time": round(elapsed, 3),
        "method": "baseline"
    }


if __name__ == "__main__":
    question = "How does Flask handle user sessions?"

    result = generate_answer(question)

    print("Method:", result["method"])
    print("\nQuestion:", result["question"])
    print("\nAnswer:", result["answer"])
    print("\nResponse time:",
          result["response_time"], "seconds")
