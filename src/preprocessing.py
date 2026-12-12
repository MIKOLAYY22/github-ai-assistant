from pathlib import Path
from collections import Counter
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHUNK_SIZE = 80
CHUNK_OVERLAP = 20


def chunk_documents(documents, chunk_size=80, overlap=20):
    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    chunks = []
    step = chunk_size - overlap

    for document in documents:
        lines = document["content"].splitlines()

        for start in range(0, len(lines), step):
            end = min(start + chunk_size, len(lines))

            content = "\n".join(lines[start:end])

            if content.strip():
                chunks.append({
                    "chunk_id": len(chunks) + 1,
                    "document_id": document["id"],
                    "file_path": document["file_path"],
                    "extension": document["extension"],
                    "start_line": start + 1,
                    "end_line": end,
                    "content": content
                })

            if end == len(lines):
                break

    return chunks


if __name__ == "__main__":
    input_path = PROJECT_ROOT / "data/documents.json"
    output_path = PROJECT_ROOT / "data/chunks.json"

    with input_path.open(encoding="utf-8") as file:
        documents = json.load(file)

    chunks = chunk_documents(
        documents,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("Preprocessing completed!")
    print("Total documents:", len(documents))
    print("Total chunks:", len(chunks))
    print("Chunk size:", CHUNK_SIZE)
    print("Overlap:", CHUNK_OVERLAP)

    print("\nChunks by file type:")

    for extension, count in Counter(
        chunk["extension"] for chunk in chunks
    ).items():
        print(extension, count)

    if chunks:
        print("\nExample chunk:")
        print("File:", chunks[0]["file_path"])
        print("Start line:", chunks[0]["start_line"])
        print("End line:", chunks[0]["end_line"])
        print("Content:")
        print(chunks[0]["content"][:500])

    print("\nChunks saved to:", output_path)
