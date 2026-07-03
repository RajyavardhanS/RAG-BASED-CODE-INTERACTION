import streamlit as st
import os
import sys
import shutil
import zipfile
import stat
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="Chat with your Codebase", page_icon="💻", layout="wide")
st.title("💻 Chat with your Codebase")
st.markdown("Ingest any GitHub repo or upload your code files — then ask questions in plain English.")

# ---- Session state init ----
if "messages" not in st.session_state:
    st.session_state.messages = []
if "index_ready" not in st.session_state:
    st.session_state.index_ready = False
if "ingest_summary" not in st.session_state:
    st.session_state.ingest_summary = None


def force_remove(func, path, excinfo):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def run_ingestion(folder_path):
    """Runs ingestion with live progress updates in Streamlit"""
    sys.path.append(".")
    from ingest import ingest

    progress_bar = st.progress(0)
    status_text = st.empty()

    def progress_callback(step, current, total, message):
        if step == "chunking":
            pct = int((current / total) * 50)  # chunking = first 50%
            progress_bar.progress(pct)
            status_text.text(message)
        elif step == "embedding":
            progress_bar.progress(55)
            status_text.text(message)
        elif step == "done":
            progress_bar.progress(100)
            status_text.text("✅ Indexing complete!")

    summary = ingest(folder_path, progress_callback=progress_callback)
    return summary


# ---- Input tabs ----
tab1, tab2 = st.tabs(["🔗 GitHub Repo", "📁 Upload Files"])

with tab1:
    repo_url = st.text_input("GitHub Repo URL", placeholder="https://github.com/user/repo")
    if st.button("Clone & Ingest", type="primary", key="github_btn"):
        if not repo_url.startswith("https://github.com"):
            st.error("Please enter a valid GitHub URL.")
        else:
            with st.spinner("Cloning repository..."):
                try:
                    import git

                    clone_dir = "cloned_repo"
                    if os.path.exists(clone_dir):
                        shutil.rmtree(clone_dir, onerror=force_remove)

                    git.Repo.clone_from(repo_url, clone_dir)
                    st.success("Repository cloned successfully.")
                except Exception as e:
                    st.error(f"Clone failed: {e}")
                    st.stop()

            st.info("Building index...")
            try:
                summary = run_ingestion(clone_dir)
                st.session_state.index_ready = True
                st.session_state.ingest_summary = summary
                st.session_state.messages = []
                st.rerun()
            except Exception as e:
                st.error(f"Ingestion failed: {e}")

with tab2:
    uploaded = st.file_uploader(
        "Upload code files or a ZIP",
        type=["py", "js", "ts", "jsx", "tsx", "md", "txt", "json", "html", "css", "zip"],
        accept_multiple_files=True
    )
    if st.button("Ingest Files", type="primary", key="upload_btn"):
        if not uploaded:
            st.error("Please upload at least one file.")
        else:
            try:
                upload_dir = "uploaded_code"
                if os.path.exists(upload_dir):
                    shutil.rmtree(upload_dir)
                os.makedirs(upload_dir)

                for file in uploaded:
                    if file.name.endswith(".zip"):
                        zip_path = os.path.join(upload_dir, file.name)
                        with open(zip_path, "wb") as f:
                            f.write(file.read())
                        with zipfile.ZipFile(zip_path, "r") as z:
                            z.extractall(upload_dir)
                        os.remove(zip_path)
                    else:
                        file_path = os.path.join(upload_dir, file.name)
                        with open(file_path, "wb") as f:
                            f.write(file.read())

                summary = run_ingestion(upload_dir)
                st.session_state.index_ready = True
                st.session_state.ingest_summary = summary
                st.session_state.messages = []
                st.rerun()

            except Exception as e:
                st.error(f"Ingestion failed: {e}")

# ---- Ingestion summary + status ----
st.divider()

if st.session_state.index_ready and st.session_state.ingest_summary:
    summary = st.session_state.ingest_summary
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📁 Files Indexed", summary["total_files"])
    col2.metric("🧩 Total Chunks", summary["total_chunks"])
    col3.metric("🔍 Embedding Model", "nomic-embed-text")
    col4.metric("💬 Messages", len(st.session_state.messages))

    colA, colB = st.columns([4, 1])
    with colA:
        st.success("✅ Codebase indexed and ready — ask your question below")
    with colB:
        if st.button("🔄 Reset"):
            st.session_state.index_ready = False
            st.session_state.messages = []
            st.session_state.ingest_summary = None
            st.rerun()
else:
    st.info("⚠️ No codebase loaded yet — use one of the tabs above")

# ---- Chat area ----
if st.session_state.index_ready:
    st.divider()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if question := st.chat_input("Ask anything about your codebase..."):
        if not api_key:
            st.error("GROQ_API_KEY not found in .env file.")
        else:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Searching codebase..."):
                    from query import get_answer
                    # Pass full chat history for conversation memory
                    answer, sources = get_answer(
                        question,
                        api_key,
                        chat_history=st.session_state.messages[:-1]  # exclude current question
                    )
                st.markdown(answer)
                with st.expander("📂 Source files used"):
                    for s in sources:
                        st.code(s)

            st.session_state.messages.append({"role": "assistant", "content": answer})