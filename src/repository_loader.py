from pathlib import Path
from collections import Counter
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_EXTENSIONS = {".py", ".md", ".rst"}

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    "node_modules"
}


def load_repository(repo_path):
    repo_path = Path(repo_path)

    if not repo_path.is_dir():
        raise FileNotFoundError(repo_path)

    documents = []

    for file_path in sorted(repo_path.rglob("*")):
        if not file_path.is_file() or file_path.is_symlink():
            continue

        relative_path = file_path.relative_to(repo_path)

        if any(part in EXCLUDED_DIRS
               for part in relative_path.parts):
            continue

        if file_path.suffix not in ALLOWED_EXTENSIONS:
            continue

        try:
            content = file_path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as error:
            print(f"Skipped {relative_path}: {error}")
            continue

        if not content.strip():
            continue

        documents.append({
            "id": len(documents) + 1,
            "file_path": relative_path.as_posix(),
            "extension": file_path.suffix,
            "content": content,
            "lines": len(content.splitlines())
        })

    return documents


if __name__ == "__main__":
    repo_path = PROJECT_ROOT / "data/repositories/flask"

    documents = load_repository(repo_path)

    output_path = PROJECT_ROOT / "data/documents.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            documents,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("Repository loaded successfully!")
    print("Total documents:", len(documents))

    print("\nFile types:")
    for extension, count in Counter(
        doc["extension"] for doc in documents
    ).items():
        print(extension, count)

    print("\nFirst 5 documents:")

    for doc in documents[:5]:
        print(doc["id"], doc["file_path"], doc["lines"])

    print("\nDataset saved to:", output_path)
