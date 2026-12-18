# GitHub AI Assistant Using Local RAG

![Python](https://img.shields.io/badge/Python-3.9-blue)
![Ollama](https://img.shields.io/badge/Ollama-Local_AI-black)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-red)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-green)
![RAG](https://img.shields.io/badge/NLP-RAG-purple)

## Course Information

- Course: INF 376 — Natural Language Processing
- Project Track: Track E — Retrieval-Augmented Generation
- Project Type: Final Project

## 1. Project Overview

GitHub AI Assistant is a local NLP application that allows
users to ask natural language questions about public GitHub
repositories containing supported source code and documentation.

The system retrieves relevant code fragments and documentation,
provides them to a local large language model, and generates
answers with inspectable repository sources.

All embedding and answer generation operations are performed
locally using Ollama. No paid external LLM API is required.

## 2. Problem Statement

Understanding unfamiliar software repositories can require
significant time and manual effort.

General-purpose language models may provide outdated,
incorrect, or unsupported information about a repository.

This project investigates whether Retrieval-Augmented
Generation improves answer correctness by providing
repository-specific evidence to a local language model.

## 3. Research Objectives

- Develop a local repository question-answering system.
- Compare an LLM-only baseline against two RAG approaches.
- Evaluate lexical and semantic retrieval performance.
- Analyze answer correctness and generation errors.
- Build an interactive application for repository exploration.

## 4. System Architecture

```mermaid
flowchart TD
    A[GitHub Repository] --> B[Repository Loader]
    B --> C[Document Chunking]
    C --> D[BM25 Index]
    C --> E[Embedding Model]
    E --> F[FAISS Index]
    Q[User Question] --> G{Method Selection}
    G --> H[Baseline LLM]
    G --> D
    G --> F
    D --> I[Retrieved Context]
    F --> I
    I --> J[Prompt Construction]
    J --> K[Local Qwen2.5-Coder]
    H --> K
    K --> L[Generated Answer]
    L --> M[Streamlit Interface]
    I --> M
```

## 5. NLP Approaches

### Baseline LLM

The baseline generates answers using only the pretrained
language model without repository retrieval.

### BM25 RAG

BM25 performs lexical retrieval by ranking text chunks
according to query terms and their statistical relevance.

The top-ranked chunks are provided to the language model
as additional context.

### Embedding RAG

The semantic retrieval system converts documents and
questions into dense vector representations using
nomic-embed-text.

FAISS performs similarity search over normalized
document embeddings.

The retrieved chunks are provided to the generation model.

## 6. Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Ollama | Local model execution |
| Qwen2.5-Coder 7B | Answer generation |
| Nomic Embed Text | Text embeddings |
| BM25 | Lexical retrieval |
| FAISS | Vector similarity search |
| NumPy | Numerical operations |
| Pandas | Evaluation and analysis |
| Streamlit | Web application |
| Jupyter Notebook | Experimental analysis |
| Git and GitHub | Version control |

## 7. Dataset

The experimental dataset was collected from the official
Flask GitHub repository.

Repository:
https://github.com/pallets/flask

Benchmark commit:
49943b5a94413a530761350f04e896f76e8d620e

| Dataset Property | Value |
|---|---:|
| Source documents | 165 |
| Python files | 80 |
| reStructuredText files | 79 |
| Markdown files | 6 |
| Text chunks | 601 |
| Chunk size | 80 lines |
| Chunk overlap | 20 lines |
| Development questions | 20 |
| Test questions | 100 |
| Total questions | 120 |
| Final generated answers | 300 |
| Embedding dimension | 768 |

Each evaluation question includes a reference answer,
a reference source document, and a source line range.

The development set was used for system optimization.
The separate test set was used for final evaluation.

## 8. Experimental Configuration

| Parameter | Value |
|---|---|
| Generation model | qwen2.5-coder:7b |
| Embedding model | nomic-embed-text |
| Temperature | 0 |
| Top-K | 5 |
| Context window | 8192 tokens |
| Maximum generated tokens | 512 |
| Vector similarity | Inner product on normalized vectors |

The interactive application uses a separate generation
configuration with a maximum output of 1024 tokens.

This application adjustment was made after the benchmark.
It is not included in the reported experimental results.

## 9. Final Experimental Results

The final evaluation generated 300 answers across
100 questions and three systems.

Total execution time: 36 minutes and 40 seconds.

| Metric | Baseline | BM25 RAG | Embedding RAG |
|---|---:|---:|---:|
| Test Questions | 100 | 100 | 100 |
| Hit Rate@1 | N/A | 53% | 40% |
| Hit Rate@3 | N/A | 81% | 67% |
| Hit Rate@5 | N/A | 87% | 76% |
| Average Response Time | 1.325 s | 11.130 s | 9.522 s |
| Average Retrieval Time | N/A | 2.1 ms | 17.4 ms |
| AI-assisted Answer Correctness | 36% | 78% | 70% |

Full-test answer correctness scores are AI-assisted annotations.
A separate subset of 90 answers was reviewed and confirmed
by the student.

Hit Rate@K measures whether the reference document
appears among the first K retrieved chunks.

BM25 achieved the highest document retrieval hit rate
on the Flask benchmark.

These results are specific to the selected dataset,
models, and experimental configuration.

### Human-Verified Evaluation

A random subset of 30 test questions was selected
using a fixed random seed of 42.

All three methods were evaluated on these questions,
resulting in 90 human-verified answers.

| Method | Correct | Incorrect | Accuracy |
|---|---:|---:|---:|
| Baseline LLM | 9/30 | 21 | 30.00% |
| BM25 RAG | 22/30 | 8 | 73.33% |
| Embedding RAG | 20/30 | 10 | 66.67% |

The evaluation was AI-assisted and subsequently
reviewed and confirmed by the student.

BM25 improved accuracy over the baseline by
43.33 percentage points on the verified subset.

The remaining 210 answers are not human-verified.

## 10. Error Analysis

BM25 RAG achieved the highest answer correctness
in both evaluations.

The full AI-assisted evaluation identified
22 incorrect BM25 answers.

| Error Category | Count | Percentage |
|---|---:|---:|
| Incorrect Fact | 8 | 36.36% |
| Incomplete Answer | 6 | 27.27% |
| Wrong Entity | 6 | 27.27% |
| Unanswered | 1 | 4.55% |
| Incorrect Example | 1 | 4.55% |
| Total | 22 | 100% |

Eight errors were confirmed by the student.
The remaining 14 retain their AI-assisted labels.

Among the 22 incorrect answers:

- 15 retrieved the expected document within Top-5.
- 7 did not retrieve the expected document within Top-5.

Document-level retrieval success does not guarantee
passage relevance or correct answer generation.

### Representative Errors

| Question ID | Reference Answer | Generated Answer |
|---|---|---|
| test-024 | HTTP 404 | Automatic redirect |
| test-028 | appcontext_popped | appcontext_tearing_down |
| test-052 | response_class | current_app.json |
| test-072 | Greenlet 1.0 | PyPy 7.3.7 |
| test-083 | HTTP 308 | HTTP 303 |

### Evaluation Artifacts

- [Full test results](evaluation/results/test_results.json)
- [Reviewed results](evaluation/results/test_results_reviewed.json)
- [Human evaluation](evaluation/results/human_review_summary.json)
- [Error analysis](evaluation/results/error_analysis.json)
- [Final notebook](notebooks/final_project.ipynb)

## 11. Application Features

- Public GitHub repository loading
- Automatic document processing
- BM25 lexical retrieval
- FAISS semantic retrieval
- Local LLM answer generation
- Three selectable NLP approaches
- Configurable Top-K retrieval
- Interactive chat interface
- Retrieved source inspection
- GitHub links with source line numbers
- Repository statistics
- Response time measurements
- Answer truncation warnings
- Chat history display
- Dark user interface

## 12. Installation

### Prerequisites

- Python 3.9.6 (current application environment)
- Git
- Ollama

Clone this repository:

```bash
git clone https://github.com/MIKOLAYY22/github-ai-assistant.git
cd github-ai-assistant
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Download the local models:

```bash
ollama pull qwen2.5-coder:7b
ollama pull nomic-embed-text
```

Make sure Ollama is running.

## 13. Running the Application

```bash
python -m streamlit run app.py
```

Open:

http://127.0.0.1:8501

Enter a public GitHub repository URL, load the repository,
select a retrieval method, and ask a question.

Example repositories:

- https://github.com/pallets/flask
- https://github.com/pallets/click

Example questions:

- How does Flask handle user sessions?
- What is the purpose of click.Context?
- How does Click define command-line options?

### Reproducing the Benchmark

After installing dependencies and downloading the Ollama models, run:

    python prepare_benchmark.py

This script prepares the pinned Flask revision,
165 documents, 601 chunks and the FAISS index.

To open the final notebook, run:

    python -m jupyter notebook notebooks/final_project.ipynb

The saved experimental results can be inspected
without repeating the full evaluation.

## 14. Project Structure

```text
github-ai-assistant/
├── app.py
├── .streamlit/
│   └── config.toml
├── src/
│   ├── repository_loader.py
│   ├── repository_manager.py
│   ├── repository_processor.py
│   ├── preprocessing.py
│   ├── baseline.py
│   ├── bm25_retriever.py
│   ├── embedding_retriever.py
│   ├── rag_pipeline.py
│   └── dynamic_rag.py
├── evaluation/
│   ├── dev/
│   ├── test/
│   ├── results/
│   ├── evaluate.py
│   └── final_evaluate.py
├── data/
├── notebooks/
├── requirements.txt
└── README.md
```

## 15. Hardware

The experiments were conducted locally on:

- Apple MacBook Pro
- Apple M4 Pro processor
- 24 GB unified memory

No external GPU server or paid LLM API was used.

## 16. Limitations

- Only Python, Markdown, and reStructuredText files
  are currently supported.
- Large repositories may require substantial memory
  and indexing time.
- Retrieved documents are not guaranteed to support
  every generated statement.
- Long embedding inputs may be truncated in the
  interactive application.
- The language model may generate incorrect information.
- Chat history is displayed but is not currently
  included in subsequent generation prompts.
- Benchmark results are based on one repository.
- Human verification covers 90 of 300 generated answers.
- The remaining 210 answers retain AI-assisted annotations.

## 17. Conclusion

This project developed a local Retrieval-Augmented
Generation system for GitHub repository question answering.

BM25 RAG achieved the strongest performance
on the evaluated Flask benchmark.

Key findings:

- Full AI-assisted accuracy: 36% baseline,
  78% BM25, and 70% embedding RAG.
- Human-verified accuracy: 30.00% baseline,
  73.33% BM25, and 66.67% embedding RAG.
- BM25 improved full-test accuracy by
  42 percentage points over the baseline.
- BM25 achieved 87% document-level Hit@5.
- Retrieval improved correctness but introduced
  additional response latency.
- Retrieval did not eliminate factual errors.

The final Jupyter Notebook contains 95 cells,
including 52 successfully executed code cells
and 19 saved visualizations, with zero execution errors.

The interactive Streamlit application supports
repository loading, local answer generation,
retrieval method selection, and source inspection.

The results are specific to the evaluated repository,
models, and experimental configuration.

## References

- Flask: https://github.com/pallets/flask
- Click: https://github.com/pallets/click
- Ollama: https://ollama.com
- Qwen2.5-Coder: https://ollama.com/library/qwen2.5-coder
- Nomic Embed Text: https://ollama.com/library/nomic-embed-text
- FAISS: https://github.com/facebookresearch/faiss
- BM25: https://github.com/dorianbrown/rank_bm25
- Streamlit: https://streamlit.io
