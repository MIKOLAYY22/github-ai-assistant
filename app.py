from pathlib import Path
from urllib.parse import quote
import sys
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dynamic_rag import DynamicRAG

st.set_page_config(
    page_title="GitHub AI Assistant",
    page_icon="🤖",
    layout="wide"
)

# Session state
if "engine" not in st.session_state:
    st.session_state.engine = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# Retrieval methods
METHODS = {
    "Baseline LLM": "baseline",
    "BM25 RAG": "bm25",
    "Embedding RAG": "embedding"
}

# Sidebar
with st.sidebar:

    st.title("Repository Settings")

    url = st.text_input(
        "GitHub Repository URL",
        value="https://github.com/pallets/flask",
        placeholder="https://github.com/owner/repository"
    )

    if st.button(
        "Load Repository",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Loading repository and building indexes..."
            ):

                engine = DynamicRAG(url)

            st.session_state.engine = engine
            st.session_state.messages = []

            st.success("Repository loaded successfully!")

        except Exception as error:

            st.error(f"Failed to load repository: {error}")

    st.divider()

    selected_method = st.radio(
        "Retrieval Method",
        list(METHODS.keys()),
        index=1
    )

    top_k = st.slider(
        "Number of retrieved sources",
        min_value=1,
        max_value=5,
        value=5
    )

    st.divider()

    engine = st.session_state.engine

    if engine is not None:

        stats = engine.statistics

        st.subheader("Repository Statistics")

        st.caption(stats["repository"])

        st.metric(
            "Documents",
            stats["documents"]
        )

        st.metric(
            "Indexed Chunks",
            stats["chunks"]
        )

        st.metric(
            "Total Lines",
            f"{stats['total_lines']:,}"
        )

        st.metric(
            "Indexing Time",
            f"{stats['indexing_time']:.2f} s"
        )

        st.caption(
            f"Commit: {stats['commit'][:12]}"
        )

        st.write("File types:", stats["extensions"])

    st.divider()

    st.subheader("Local AI Models")

    st.caption("Generation Model")
    st.code("qwen2.5-coder:7b")

    st.caption("Embedding Model")
    st.code("nomic-embed-text")

    if st.button(
        "Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()


# Main interface
st.title("GitHub AI Assistant")

st.caption(
    "Local Retrieval-Augmented Generation | "
    "INF 376 Natural Language Processing"
)

st.divider()


def display_result(result):

    st.markdown(result["answer"])

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Response Time",
        f"{result['response_time']:.2f} s"
    )

    col2.metric(
        "Retrieval Time",
        f"{result['retrieval_time'] * 1000:.2f} ms"
    )

    col3.metric(
        "Retrieved Sources",
        len(result["sources"])
    )

    st.caption(
        f"Method: {result['method'].upper()}"
    )

    if result.get("done_reason") == "length":

        st.warning(
            "The answer may have been truncated."
        )

    if result["sources"]:

        st.markdown("**Retrieved Sources**")

        for source in result["sources"]:

            title = (
                f"[Source {source['source_number']}] "
                f"{source['file_path']} "
                f"(Lines {source['start_line']}"
                f"-{source['end_line']})"
            )

            with st.expander(title):

                st.caption(
                    f"Retrieval score: {source['score']:.4f}"
                )

                repository = result[
                    "repository"
                ].removesuffix(".git")

                commit = st.session_state.engine.statistics[
                    "commit"
                ]

                file_path = quote(
                    source["file_path"],
                    safe="/"
                )

                source_url = (
                    f"{repository}/blob/{commit}/"
                    f"{file_path}"
                    f"#L{source['start_line']}"
                    f"-L{source['end_line']}"
                )

                st.markdown(
                    f"[View source on GitHub]({source_url})"
                )

                language = {
                    ".py": "python",
                    ".md": "markdown",
                    ".rst": "rst"
                }.get(
                    Path(source["file_path"]).suffix,
                    "text"
                )

                st.code(
                    source["content"],
                    language=language
                )

    else:

        st.caption(
            "Baseline LLM: no repository context used."
        )


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.markdown(message["content"])

        else:

            display_result(message["result"])


# Welcome message
if st.session_state.engine is None:

    st.info(
        "Enter a public GitHub repository URL "
        "in the sidebar and click Load Repository."
    )

    st.subheader("What can you ask?")

    st.markdown(
        """
        - How does the application work?
        - What is the purpose of this function?
        - How is the repository structured?
        - How are errors handled?
        - Which configuration options are supported?
        """
    )


# Chat input
question = st.chat_input(
    "Ask a question about your repository...",
    disabled=st.session_state.engine is None
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner("Generating answer locally..."):

                result = st.session_state.engine.answer(
                    question,
                    method=METHODS[selected_method],
                    top_k=top_k
                )

            display_result(result)

            st.session_state.messages.append({
                "role": "assistant",
                "result": result
            })

        except Exception as error:

            st.error(f"Generation failed: {error}")
