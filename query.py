import os
from dotenv import load_dotenv
from groq import Groq
import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

_embedder = DefaultEmbeddingFunction()

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
chroma_client = chromadb.PersistentClient(path="./chroma_db")


def get_embedding(text: str) -> list:
    return [float(x) for x in _embedder([text])[0]]

def get_relevant_chunks(question: str, collection_name: str, n_results: int = 5) -> list:
    collection = chroma_client.get_or_create_collection(name=collection_name)
    question_embedding = get_embedding(question)

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=n_results
    )

    chunks = []
    for i in range(len(results["documents"][0])):
        chunks.append({
            "text": results["documents"][0][i],
            "page": results["metadatas"][0][i]["page"]
        })
    return chunks

def generate_answer(question: str, chunks: list, chat_history: list = []) -> str:
    context = ""
    for chunk in chunks:
        context += f"[Page {chunk['page']}]\n{chunk['text']}\n\n"

    system_prompt = f"""You are a helpful assistant for answering questions about a document(pdf).
Answer the question based only on the context below.
If the answer is not in the context, say "I could not find the answer in the document.
Answer in plain text. Do not use tables or markdown formatting. For lists, put each item on its own line starting with "- "."

Context:
{context}"""

    messages = [{"role": "system", "content": system_prompt}]

    for msg in chat_history:
        if msg.get("role") in ["user", "assistant"] and msg.get("content"):
            messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": question})

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages
    )

    return response.choices[0].message.content

def ask(question: str, collection_name: str, chat_history: list = []) -> dict:
    chunks = get_relevant_chunks(question, collection_name)
    answer = generate_answer(question, chunks, chat_history)

    return {
        "question": question,
        "answer": answer,
        "sources": [f"Page {p}" for p in sorted({chunk['page'] for chunk in chunks})]
    }