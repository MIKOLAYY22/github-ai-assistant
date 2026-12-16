from pathlib import Path
from statistics import mean
from tqdm import tqdm
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "src"))

from rag_pipeline import RAGPipeline
from evaluate import hit_at_k

METHODS = ["baseline", "bm25", "embedding"]
TOP_K = 5

DATASET = ROOT / "evaluation/test/questions.json"
OUTPUT = ROOT / "evaluation/results/test_results.json"
CHECKPOINT = ROOT / "evaluation/results/test_checkpoint.json"


def fingerprint():
    paths = [
        DATASET,
        ROOT / "data/chunks.json",
        ROOT / "data/indexes/flask.faiss",
        *sorted((ROOT / "src").glob("*.py")),
        Path(__file__),
        ROOT / "evaluation/evaluate.py"
    ]

    digest = hashlib.sha256()

    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())

    return digest.hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    temp.replace(path)


def evaluate():

    if OUTPUT.exists():
        print("Final evaluation already completed.")
        print("Existing results:", OUTPUT)
        return

    questions = json.loads(
        DATASET.read_text(encoding="utf-8")
    )

    assert len(questions) == 100

    expected = {
        (q["id"], method)
        for q in questions
        for method in METHODS
    }

    assert len(expected) == 300

    signature = fingerprint()

    if CHECKPOINT.exists():

        state = json.loads(
            CHECKPOINT.read_text(encoding="utf-8")
        )

        if state["fingerprint"] != signature:
            raise RuntimeError(
                "Configuration changed since checkpoint"
            )

        results = state["results"]

    else:
        results = []

    completed = {
        (r["id"], r["method"])
        for r in results
    }

    assert len(completed) == len(results)
    assert completed.issubset(expected)

    print("Completed answers:", len(results))
    print("Remaining answers:", 300 - len(results))

    pipeline = RAGPipeline()

    with tqdm(
        total=300,
        initial=len(results),
        desc="Final evaluation",
        unit="answer"
    ) as progress:

        for item in questions:

            for method in METHODS:

                key = (item["id"], method)

                if key in completed:
                    continue

                result = pipeline.answer(
                    item["question"],
                    method=method,
                    top_k=TOP_K
                )

                result.update({
                    "id": item["id"],
                    "category": item["category"],
                    "reference_answer": item["reference_answer"],
                    "source_document": item["source_document"],
                    "source_start_line": item.get("source_start_line"),
                    "source_end_line": item.get("source_end_line"),
                    "correctness": None
                })

                for k in [1, 3, 5]:

                    result[f"hit_at_{k}"] = (
                        None
                        if method == "baseline"
                        else hit_at_k(
                            result["sources"],
                            item["source_document"],
                            k
                        )
                    )

                results.append(result)
                completed.add(key)

                save_json(CHECKPOINT, {
                    "fingerprint": signature,
                    "results": results
                })

                progress.update(1)

    assert len(results) == 300
    assert completed == expected

    save_json(OUTPUT, results)

    print("\nFINAL TEST RESULTS")
    print("=" * 60)

    for method in METHODS:

        rows = [
            r for r in results
            if r["method"] == method
        ]

        print("\nMethod:", method.upper())
        print("Questions:", len(rows))

        print(
            "Average response time:",
            round(mean(
                r["response_time"]
                for r in rows
            ), 3),
            "seconds"
        )

        if method != "baseline":

            for k in [1, 3, 5]:

                score = mean(
                    r[f"hit_at_{k}"]
                    for r in rows
                )

                print(
                    f"Hit Rate@{k}:",
                    round(score * 100, 2),
                    "%"
                )

            print(
                "Average retrieval time:",
                round(mean(
                    r["retrieval_time"]
                    for r in rows
                ), 4),
                "seconds"
            )

    print("\nTotal answers:", len(results))
    print("Results saved to:", OUTPUT)


if __name__ == "__main__":
    evaluate()
