from collections import Counter
from time import perf_counter

from repository_manager import (
    clone_repository,
    get_repository_commit,
    validate_github_url
)

from repository_loader import load_repository
from preprocessing import chunk_documents


def process_repository(url, chunk_size=80, overlap=20):

    start = perf_counter()

    url = validate_github_url(url)

    # Step 1: Clone repository
    repo_path = clone_repository(url)

    # Step 2: Get repository version
    commit = get_repository_commit(repo_path)

    # Step 3: Load documents
    documents = load_repository(repo_path)

    if not documents:
        raise ValueError(
            "No supported documents found."
        )

    # Step 4: Create chunks
    chunks = chunk_documents(
        documents,
        chunk_size=chunk_size,
        overlap=overlap
    )

    if not chunks:
        raise ValueError("No chunks created.")

    # Step 5: Repository statistics
    extensions = Counter(
        doc["extension"] for doc in documents
    )

    total_lines = sum(
        doc["lines"] for doc in documents
    )

    stats = {
        "repository": url,
        "repository_path": str(repo_path),
        "commit": commit,
        "documents": len(documents),
        "chunks": len(chunks),
        "total_lines": total_lines,
        "extensions": dict(extensions),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "processing_time": round(
            perf_counter() - start, 3
        )
    }

    return {
        "documents": documents,
        "chunks": chunks,
        "statistics": stats
    }


if __name__ == "__main__":

    result = process_repository(
        "https://github.com/pallets/click"
    )

    print("\nREPOSITORY STATISTICS")
    print("=" * 50)

    for key, value in result["statistics"].items():
        print(f"{key}: {value}")

    print("\nFIRST CHUNK")
    print("=" * 50)

    chunk = result["chunks"][0]

    print("File:", chunk["file_path"])
    print("Start line:", chunk["start_line"])
    print("End line:", chunk["end_line"])

    print("\nContent preview:")
    print(chunk["content"][:500])
