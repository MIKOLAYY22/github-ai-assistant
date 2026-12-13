from pathlib import Path
from rank_bm25 import BM25Okapi
from time import perf_counter
import numpy as np
import json
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def tokenize(text):
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


class BM25Retriever:

    def __init__(self, chunks):
        self.chunks = chunks

        if not chunks:
            raise ValueError("No chunks available")

        self.tokenized_corpus = [
            tokenize(chunk["content"])
            for chunk in chunks
        ]

        self.index = BM25Okapi(self.tokenized_corpus)

    def search(self, question, top_k=5):
        tokens = tokenize(question)

        scores = self.index.get_scores(tokens)

        indices = np.argsort(-scores)[:top_k]

        results = []

        for index in indices:
            chunk = self.chunks[int(index)].copy()
            chunk["score"] = float(scores[index])
            results.append(chunk)

        return results


if __name__ == "__main__":

    chunks_path = PROJECT_ROOT / "data/chunks.json"

    with chunks_path.open(encoding="utf-8") as file:
        chunks = json.load(file)

    print("Building BM25 index...")

    retriever = BM25Retriever(chunks)

    print("Indexed chunks:", len(chunks))

    question = "How does Flask handle user sessions?"

    start = perf_counter()

    results = retriever.search(question, top_k=5)

    elapsed = perf_counter() - start

    print("\nQuestion:", question)
    print("Search time:", round(elapsed, 4), "seconds")

    for rank, result in enumerate(results, start=1):

        print("\nRank:", rank)
        print("File:", result["file_path"])
        print("Lines:", result["start_line"],
              "-", result["end_line"])
        print("Score:", round(result["score"], 4))
        print("Content:", result["content"][:300])
        print("-" * 50)
