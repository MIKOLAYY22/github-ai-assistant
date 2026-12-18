import json
import random
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent

PATH = ROOT / "evaluation/results/test_results_reviewed.json"

QUESTIONS = ROOT / "evaluation/test/questions.json"

st.set_page_config(
    page_title="Human Evaluation",
    page_icon="📋",
    layout="wide"
)

records = json.loads(PATH.read_text(encoding="utf-8"))

questions = {
    q["id"]: q
    for q in json.loads(
        QUESTIONS.read_text(encoding="utf-8")
    )
}

order = list(range(len(records)))
random.Random(376).shuffle(order)

pending = [
    i for i in order
    if records[i].get("human_correctness") is None
]

completed = len(records) - len(pending)

st.title("Human Evaluation Dashboard")

st.progress(completed / len(records))

st.metric(
    "Reviewed Answers",
    f"{completed} / {len(records)}"
)

if not pending:
    st.success("Human evaluation completed!")
    st.stop()

i = pending[0]

record = records[i]
gold = questions[record["id"]]

st.subheader("Question")
st.write(record["question"])

left, right = st.columns(2)

with left:
    st.subheader("Reference Answer")
    st.write(gold["reference_answer"])

with right:
    st.subheader("Generated Answer")
    st.write(record["answer"])

st.subheader("Reference Evidence")

source = gold["source_document"]
start = gold["source_start_line"]
end = gold["source_end_line"]

st.write(f"{source} — Lines {start}-{end}")

source_path = ROOT / "data/repositories/flask" / source

if source_path.exists():
    lines = source_path.read_text(
        encoding="utf-8"
    ).splitlines()

    with st.expander("View original source"):
        st.code("\n".join(lines[start-1:end]))

st.divider()

st.write(
    "Does the generated answer contain the essential "
    "correct information without significant factual errors?"
)

note = st.text_area(
    "Review note (optional)",
    key=f"note_{i}"
)

def save_review(label):
    records[i]["human_correctness"] = label
    records[i]["human_review_note"] = note

    temp = PATH.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            records,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temp.replace(PATH)

    st.rerun()

left, right = st.columns(2)

with left:
    if st.button(
        "Correct (1)",
        use_container_width=True
    ):
        save_review(1)

with right:
    if st.button(
        "Incorrect (0)",
        use_container_width=True
    ):
        save_review(0)
