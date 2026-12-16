from pathlib import Path
from ollama import Client
from tqdm import tqdm
from time import perf_counter
import numpy as np
import faiss
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL = "nomic-embed-text"

client = Client(
    host="http://127.0.0.1:11434"
)


class EmbeddingRetriever:

    def __init__(self, chunks):
        if not chunks:
            raise ValueError("No chunks available")

        self.chunks = chunks
        self.index = None

    def build_index(self, batch_size=16, truncate=False):

        embeddings = []

        for start in tqdm(
            range(0, len(self.chunks), batch_size),
            desc="Creating embeddings"
        ):

            batch = self.chunks[
                start:start + batch_size
            ]

            texts = [
                "search_document: " + chunk["content"]
                for chunk in batch
            ]

            response = client.embed(
                model=MODEL,
                input=texts,
                truncate=truncate
            )

            embeddings.extend(response["embeddings"])

        vectors = np.array(
            embeddings,
            dtype=np.float32
        )

        faiss.normalize_L2(vectors)

        dimension = vectors.shape[1]

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(vectors)

        print("Embedding shape:", vectors.shape)
        print("Indexed vectors:", self.index.ntotal)

    def search(self, question, top_k=5):

        if self.index is None:
            raise RuntimeError("Build the index first")

        response = client.embed(
            model=MODEL,
            input="search_query: " + question,
            truncate=False
        )

        query_vector = np.array(
            response["embeddings"],
            dtype=np.float32
        )

        faiss.normalize_L2(query_vector)

        top_k = min(top_k, len(self.chunks))

        scores, indices = self.index.search(
            query_vector,
            top_k
        )

        results = []

        for score, index in zip(
            scores[0], indices[0]
        ):

            chunk = self.chunks[int(index)].copy()
            chunk["score"] = float(score)

            results.append(chunk)

        return results

    def save_index(self, path):

        path = Path(path)
        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        faiss.write_index(
            self.index,
            str(path)
        )


if __name__ == "__main__":

    chunks_path = PROJECT_ROOT / "data/chunks.json"

    with chunks_path.open(encoding="utf-8") as file:
        chunks = json.load(file)

    retriever = EmbeddingRetriever(chunks)

    start = perf_counter()

    retriever.build_index()

    print(
        "Index build time:",
        round(perf_counter() - start, 3),
        "seconds"
    )

    index_path = (
        PROJECT_ROOT / "data/indexes/flask.faiss"
    )

    retriever.save_index(index_path)

    print("Index saved to:", index_path)

    question = "How does Flask handle user sessions?"

    start = perf_counter()

    results = retriever.search(question, top_k=5)

    print("\nQuestion:", question)

    print(
        "Search time:",
        round(perf_counter() - start, 4),
        "seconds"
    )

    for rank, result in enumerate(results, start=1):

        print("\nRank:", rank)
        print("File:", result["file_path"])
        print("Lines:", result["start_line"],
              "-", result["end_line"])
        print("Score:", round(result["score"], 4))
        print("Content:", result["content"][:300])
        print("-" * 50)
