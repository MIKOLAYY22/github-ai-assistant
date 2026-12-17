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
| Preliminary Answer Correctness | 36% | 78% | 70% |

Answer correctness scores are preliminary AI-assisted
annotations and require independent human confirmation.

Hit Rate@K measures whether the reference document
appears among the first K retrieved chunks.

BM25 achieved the highest document retrieval hit rate
on the Flask benchmark.

These results are specific to the selected dataset,
models, and experimental configuration.

## 10. Preliminary Error Analysis

The preliminary error analysis identifies several
categories of incorrect answers:

- Incorrect factual information
- Wrong functions, classes, or attributes
- Incomplete answers
- Contradictory explanations
- Incorrect code examples
- Unanswered questions

Retrieving the correct document does not guarantee
that the language model will generate a correct answer.

The original generated answers and preliminary
annotations are stored separately for transparency.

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
- Preliminary correctness annotations require
  human confirmation.

## 17. Conclusion

The experiment demonstrates that local repository retrieval
can provide useful evidence for software question answering.

BM25 achieved higher retrieval hit rates than semantic
retrieval on the selected Flask benchmark.

The project also provides an interactive implementation
that combines repository processing, information retrieval,
local language models, and a web interface.

## References

- Flask: https://github.com/pallets/flask
- Click: https://github.com/pallets/click
- Ollama: https://ollama.com
- Qwen2.5-Coder: https://ollama.com/library/qwen2.5-coder
- Nomic Embed Text: https://ollama.com/library/nomic-embed-text
- FAISS: https://github.com/facebookresearch/faiss
- BM25: https://github.com/dorianbrown/rank_bm25
- Streamlit: https://streamlit.io
