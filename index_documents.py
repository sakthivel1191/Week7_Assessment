
import hashlib
import json
import chromadb
from sentence_transformers import SentenceTransformer
from config import POLICY_DIR, CHROMA_DIR, CHUNKS_FILE, EMBEDDING_MODEL


def split_text(text, chunk_size=80, overlap=15):
    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = words[start:end]

        if chunk:
            chunks.append(" ".join(chunk))

        if end >= len(words):
            break

        start = end - overlap

    return chunks


def load_documents():
    documents = []

    for file_path in POLICY_DIR.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8").strip()

        if not text:
            print("Skipping empty file:", file_path.name)
            continue

        department = "HR"

        if "work_from_home" in file_path.name:
            department = "Engineering"

        if "it_security" in file_path.name:
            department = "IT"

        year = 2024 if "2024" in file_path.name else 2026

        if "Page:" in text:
            pages = text.split("Page:")[1:]
        else:
            pages = [text]

        for page_number, page_text in enumerate(pages, start=1):
            chunks = split_text(page_text)

            for chunk_number, chunk in enumerate(chunks):
                stable_text = (
                    f"{file_path.name}-{page_number}-"
                    f"{chunk_number}-{chunk}"
                )

                chunk_id = hashlib.md5(
                    stable_text.encode("utf-8")
                ).hexdigest()

                documents.append({
                    "id": chunk_id,
                    "text": chunk,
                    "source": file_path.name,
                    "page": page_number,
                    "department": department,
                    "year": year
                })

    return documents


def main():
    documents = load_documents()

    if not documents:
        print("No documents or chunks found.")
        print("Check your data/policies folder and policy text files.")
        return

    model = SentenceTransformer(EMBEDDING_MODEL)

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_or_create_collection(
        name="company_policies",
        metadata={"hnsw:space": "cosine"}
    )

    existing_ids = collection.get()["ids"]

    if existing_ids:
        collection.delete(ids=existing_ids)

    texts = [item["text"] for item in documents]

    embeddings = model.encode(
        texts,
        show_progress_bar=True
    ).tolist()

    collection.upsert(
        ids=[item["id"] for item in documents],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {
                "source": item["source"],
                "page": item["page"],
                "department": item["department"],
                "year": item["year"]
            }
            for item in documents
        ]
    )

    CHUNKS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(CHUNKS_FILE, "w", encoding="utf-8") as file:
        for item in documents:
            file.write(json.dumps(item) + "\n")

    print("Documents loaded:", len(list(POLICY_DIR.glob("*.txt"))))
    print("Chunks created:", len(documents))
    print("Chunks stored:", collection.count())
    print("Indexing completed successfully")


if __name__ == "__main__":
    main()
