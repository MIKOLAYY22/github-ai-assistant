from pathlib import Path
from statistics import mean
from tqdm import tqdm
import sys
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_pipeline import RAGPipeline

METHODS = ["baseline", "bm25", "embedding"]
TOP_K = 5


def hit_at_k(sources, expected_file, k):
    return int(
        any(
            source["file_path"] == expected_file
            for source in sources[:k]
        )
    )


def evaluate(split="dev"):

    dataset_path = (
        PROJECT_ROOT
        / "evaluation"
        / split
        / "questions.json"
    )

    with dataset_path.open(encoding="utf-8") as file:
        questions = json.load(file)

    pipeline = RAGPipeline()

    results = []

    for item in tqdm(
        questions,
        desc=f"Evaluating {split}"
    ):

        for method in METHODS:

            result = pipeline.answer(
                item["question"],
                method=method,
                top_k=TOP_K
            )

            sources = result["sources"]

            result["id"] = item["id"]
            result["category"] = item["category"]

            result["reference_answer"] = (
                item["reference_answer"]
            )

            result["source_document"] = (
                item["source_document"]
            )

            result["correctness"] = None

            for k in [1, 3, 5]:

                result[f"hit_at_{k}"] = (
                    None
                    if method == "baseline"
                    else hit_at_k(
                        sources,
                        item["source_document"],
                        k
                    )
                )

            results.append(result)

    output_dir = (
        PROJECT_ROOT / "evaluation/results"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / f"{split}_results.json"
    )

    with output_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nEVALUATION RESULTS")
    print("=" * 50)

    for method in METHODS:

        rows = [
            row for row in results
            if row["method"] == method
        ]

        print("\nMethod:", method.upper())
        print("Questions:", len(rows))

        print(
            "Average response time:",
            round(mean(
                row["response_time"]
                for row in rows
            ), 3),
            "seconds"
        )

        if method != "baseline":

            for k in [1, 3, 5]:

                score = mean(
                    row[f"hit_at_{k}"]
                    for row in rows
                )

                print(
                    f"Hit Rate@{k}:",
                    round(score * 100, 2),
                    "%"
                )

            print(
                "Average retrieval time:",
                round(mean(
                    row["retrieval_time"]
                    for row in rows
                ), 4),
                "seconds"
            )

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    evaluate("dev")
