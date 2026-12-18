from pathlib import Path
import subprocess
import sys
import json

ROOT = Path(__file__).resolve().parent

REPOSITORY = ROOT / "data/repositories/flask"

COMMIT = "49943b5a94413a530761350f04e896f76e8d620e"

REPOSITORY.parent.mkdir(parents=True, exist_ok=True)


def run(command):
    subprocess.run(
        command,
        cwd=ROOT,
        check=True
    )


if not REPOSITORY.exists():

    run([
        "git",
        "clone",
        "https://github.com/pallets/flask.git",
        str(REPOSITORY)
    ])

    run([
        "git",
        "-C",
        str(REPOSITORY),
        "checkout",
        "--detach",
        COMMIT
    ])


actual_commit = subprocess.check_output(
    ["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"],
    text=True
).strip()

if actual_commit != COMMIT:
    raise RuntimeError(
        f"Expected Flask commit: {COMMIT}\n"
        f"Actual commit: {actual_commit}\n"
        "Please restore the benchmark commit before continuing."
    )


print("\nStep 1: Loading documents")

run([
    sys.executable,
    "src/repository_loader.py"
])


print("\nStep 2: Creating chunks")

run([
    sys.executable,
    "src/preprocessing.py"
])


documents = json.loads(
    (ROOT / "data/documents.json").read_text()
)

chunks = json.loads(
    (ROOT / "data/chunks.json").read_text()
)

assert len(documents) == 165
assert len(chunks) == 601


print("\nStep 3: Building embedding index")

run([
    sys.executable,
    "src/embedding_retriever.py"
])


print("\nBenchmark preparation completed.")
print("Documents:", len(documents))
print("Chunks:", len(chunks))
print("Flask commit:", COMMIT)
