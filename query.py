import os
from groq import Groq
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


def get_answer(question, api_key, chat_history=None):
    client = Groq(api_key=api_key)

    embeddings = HuggingFaceEmbeddings(
        model_name="nomic-ai/nomic-embed-text-v1.5",
        model_kwargs={"trust_remote_code": True},
        encode_kwargs={"normalize_embeddings": True}
    )
    db = FAISS.load_local("codebase_index", embeddings, allow_dangerous_deserialization=True)

    docs = db.similarity_search(question, k=5)

    context = "\n\n".join([
        f"File: {d.metadata['source']}\n{d.page_content}"
        for d in docs
    ])

    history_text = ""
    if chat_history:
        history_text = "Previous conversation:\n"
        for msg in chat_history[-6:]:
            role = "User" if msg["role"] == "user" else "Assistant"
            history_text += f"{role}: {msg['content']}\n"
        history_text += "\n"

    prompt = f"""You are an expert code assistant helping a developer understand their codebase.
Use the provided code context to answer the question accurately.
Always mention which file the answer comes from.
If the answer isn't in the provided context, say so clearly — do not guess.

{history_text}
Relevant code context:
{context}

Current question: {question}

Answer:"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    sources = list(set([d.metadata['source'] for d in docs]))
    return response.choices[0].message.content, sources