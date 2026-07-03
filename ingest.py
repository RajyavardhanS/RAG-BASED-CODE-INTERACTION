import os
import re
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import streamlit as st

SUPPORTED_EXTENSIONS = (".py", ".js", ".ts", ".jsx", ".tsx", ".md", ".txt", ".json", ".css", ".html")

EXCLUDE_DIRS = {"node_modules", ".git", "dist", "build", "__pycache__", "venv", ".next", ".vercel"}


def load_code_files(folder_path):
    documents = []
    for root, dirs, files in os.walk(folder_path):
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
        for file in files:
            if file.endswith(SUPPORTED_EXTENSIONS):
                full_path = os.path.join(root, file)
                try:
                    with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                    documents.append({
                        "content": content,
                        "metadata": {"source": full_path, "filename": file}
                    })
                except Exception as e:
                    print(f"Skipped {full_path}: {e}")
    return documents


def smart_chunk(content, file_path):
    """
    Function-level chunking — splits at natural code boundaries
    (def, class, function, const, export) instead of arbitrary character counts.
    Falls back to RecursiveCharacterTextSplitter for non-code files.
    """
    ext = os.path.splitext(file_path)[1]

    # For code files: split at function/class boundaries
    if ext in (".py", ".js", ".ts", ".jsx", ".tsx"):
        # Split on function/class definitions
        pattern = r'(?=\n(?:def |class |async def |function |const |export |module\.exports))'
        chunks = re.split(pattern, content)
        chunks = [c.strip() for c in chunks if c.strip()]

        # If chunks are too large, further split with text splitter
        splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=150)
        final_chunks = []
        for chunk in chunks:
            if len(chunk) > 1500:
                final_chunks.extend(splitter.split_text(chunk))
            else:
                final_chunks.append(chunk)
        return final_chunks

    # For markdown/text files: paragraph-based splitting
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            separators=["\n\n", "\n", ".", " "]
        )
        return splitter.split_text(content)


def ingest(folder_path, progress_callback=None):
    print("Loading files...")
    docs = load_code_files(folder_path)
    total_files = len(docs)
    print(f"Total files loaded: {total_files}")

    if total_files == 0:
        raise ValueError("No supported files found in the provided folder.")

    print("Splitting into smart chunks...")
    chunks = []
    metadatas = []

    for i, doc in enumerate(docs):
        file_chunks = smart_chunk(doc["content"], doc["metadata"]["source"])
        chunks.extend(file_chunks)
        metadatas.extend([doc["metadata"]] * len(file_chunks))

        # Report progress if callback provided
        if progress_callback:
            progress_callback(
                step="chunking",
                current=i + 1,
                total=total_files,
                message=f"Chunking files... ({i+1}/{total_files})"
            )

    total_chunks = len(chunks)
    print(f"Total chunks: {total_chunks}")

    print("Creating embeddings with nomic-embed-text...")
    if progress_callback:
        progress_callback(
            step="embedding",
            current=0,
            total=1,
            message=f"Creating embeddings for {total_chunks} chunks (this takes a few minutes)..."
        )

    # nomic-embed-text-v1.5 — significantly better at code than all-MiniLM-L6-v2
    # trained on both code and natural language, 768-dim vectors vs 384-dim
    embeddings = HuggingFaceEmbeddings(
        model_name="nomic-ai/nomic-embed-text-v1.5",
        model_kwargs={"trust_remote_code": True},
        encode_kwargs={"normalize_embeddings": True}
    )

    db = FAISS.from_texts(chunks, embeddings, metadatas=metadatas)
    db.save_local("codebase_index")

    if progress_callback:
        progress_callback(
            step="done",
            current=1,
            total=1,
            message="Done!"
        )

    print("Index saved to codebase_index/")

    # Return summary for display
    return {
        "total_files": total_files,
        "total_chunks": total_chunks,
        "folder": folder_path
    }


if __name__ == "__main__":
    folder = input("Enter path to your code folder: ")
    summary = ingest(folder)
    print(f"\nIndexed {summary['total_files']} files into {summary['total_chunks']} chunks.")