
import requests
import chromadb
from sentence_transformers import SentenceTransformer
from config import (
    CHROMA_DIR,
    EMBEDDING_MODEL,
    OPENROUTER_URL,
    OPENROUTER_MODEL,
    OPENROUTER_API_KEY
)

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

client = chromadb.PersistentClient(path=str(CHROMA_DIR))

collection = client.get_or_create_collection(
    name="company_policies",
    metadata={"hnsw:space": "cosine"}
)


def retrieve(question, k=4, department=None, year=None):
    question_embedding = embedding_model.encode(
        [question]
    ).tolist()

    filters = []

    if department is not None:
        filters.append({"department": department})

    if year is not None:
        filters.append({"year": year})

    where = None

    if len(filters) == 1:
        where = filters[0]
    elif len(filters) > 1:
        where = {"$and": filters}

    query_arguments = {
        "query_embeddings": question_embedding,
        "n_results": k,
        "include": ["documents", "metadatas", "distances"]
    }

    if where is not None:
        query_arguments["where"] = where

    result = collection.query(**query_arguments)

    chunks = []

    if not result["documents"] or not result["documents"][0]:
        return chunks

    for i in range(len(result["documents"][0])):
        distance = result["distances"][0][i]
        similarity = 1 - distance

        chunks.append({
            "id": result["ids"][0][i],
            "text": result["documents"][0][i],
            "source": result["metadatas"][0][i]["source"],
            "page": result["metadatas"][0][i]["page"],
            "department": result["metadatas"][0][i].get("department", "Unknown"),
            "year": result["metadatas"][0][i].get("year", "Unknown"),
            "score": similarity
        })

    return chunks


def fit_context(chunks, budget=500):
    selected_chunks = []
    total_words = 0

    for chunk in chunks:
        chunk_words = len(chunk["text"].split())

        if total_words + chunk_words <= budget:
            selected_chunks.append(chunk)
            total_words += chunk_words

    return selected_chunks


def create_context(chunks):
    context = ""

    for chunk in chunks:
        context += (
            f"[Source: {chunk['source']}, Page {chunk['page']}]\n"
            f"{chunk['text']}\n\n"
        )

    return context


def call_openrouter(prompt):
    if not OPENROUTER_API_KEY:
        raise ValueError(
            "OPENROUTER_API_KEY is missing. Check your .env file."
        )

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {
                "role": "system",
                "content": "You are a helpful company policy assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.1,
        "max_tokens": 500
    }

    response = requests.post(
        OPENROUTER_URL,
        headers=headers,
        json=payload,
        timeout=60
    )

    response.raise_for_status()

    result = response.json()

    return result["choices"][0]["message"]["content"]


def answer(question, k=4, budget=500, threshold=0.30):
    chunks = retrieve(question, k)

    if not chunks:
        return {
            "answer": "I don't have information on that.",
            "sources": [],
            "chunks": []
        }

    if chunks[0]["score"] < threshold:
        return {
            "answer": "I don't have information on that.",
            "sources": [],
            "chunks": chunks
        }

    selected_chunks = fit_context(chunks, budget)

    context = create_context(selected_chunks)

    prompt = f"""
Answer the question using ONLY the information in the context.

Do not use outside knowledge.
If the answer is not available in the context, say:
I don't have information on that.

Add a source citation after every factual statement.
Use this citation format:
[Source: filename, Page number]

Context:
{context}

Question:
{question}

Answer:
"""

    generated_answer = call_openrouter(prompt)

    sources = []

    for chunk in selected_chunks:
        source_info = {
            "source": chunk["source"],
            "page": chunk["page"]
        }

        if source_info not in sources:
            sources.append(source_info)

    return {
        "answer": generated_answer,
        "sources": sources,
        "chunks": selected_chunks
    }


if __name__ == "__main__":
    question = "How many casual leaves are available per year?"

    result = answer(question)

    print("Question:", question)
    print("Answer:", result["answer"])
    print("Sources:", result["sources"])
