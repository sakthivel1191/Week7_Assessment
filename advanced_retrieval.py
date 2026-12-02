
import json
import time
from pathlib import Path

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from rag_pipeline import retrieve, call_openrouter


BASE_DIR = Path(__file__).parent
CHUNKS_FILE = BASE_DIR / "data" / "chunks.jsonl"

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    documents = [json.loads(line) for line in file if line.strip()]

tokenized_documents = [
    document["text"].lower().split()
    for document in documents
]

bm25 = BM25Okapi(tokenized_documents)

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def bm25_search(question, k=50):
    query_tokens = question.lower().split()

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []

    for index in ranked_indices[:k]:
        document = documents[index]

        results.append({
            "id": document["id"],
            "text": document["text"],
            "source": document["source"],
            "page": document["page"],
            "department": document.get("department", "Unknown"),
            "year": document.get("year", "Unknown"),
            "score": float(scores[index])
        })

    return results


def vector_search(question, k=50, department=None, year=None):
    return retrieve(
        question,
        k=k,
        department=department,
        year=year
    )


def reciprocal_rank_fusion(result_lists, k=60):
    scores = {}
    document_lookup = {}

    for result_list in result_lists:
        for rank, document in enumerate(result_list, start=1):
            document_id = document["id"]

            scores[document_id] = (
                scores.get(document_id, 0)
                + 1 / (k + rank)
            )

            document_lookup[document_id] = document

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    fused_results = []

    for document_id in ranked_ids:
        document = document_lookup[document_id].copy()
        document["rrf_score"] = scores[document_id]
        fused_results.append(document)

    return fused_results


def hybrid_search(question, k=50):
    bm25_results = bm25_search(question, k)
    vector_results = vector_search(question, k)

    return reciprocal_rank_fusion(
        [bm25_results, vector_results]
    )


def rerank(question, candidates, top_k=5):
    if not candidates:
        return []

    pairs = [
        [question, document["text"]]
        for document in candidates
    ]

    scores = reranker.predict(pairs)

    for i in range(len(candidates)):
        candidates[i]["rerank_score"] = float(scores[i])

    ranked_results = sorted(
        candidates,
        key=lambda document: document["rerank_score"],
        reverse=True
    )

    return ranked_results[:top_k]


def rewrite_question(question):
    prompt = f"""
Rewrite the following company policy question in three different ways.

Keep the original meaning.
Return only three alternative questions.
Put each alternative on a separate line.

Question:
{question}
"""

    response = call_openrouter(prompt)

    alternatives = [
        line.strip(" -123456789.")
        for line in response.splitlines()
        if line.strip()
    ]

    alternatives = alternatives[:3]

    return alternatives


def rewritten_search(question, top_k=3):
    start_time = time.time()

    alternatives = rewrite_question(question)

    all_result_lists = []

    original_results = hybrid_search(question, 50)
    all_result_lists.append(original_results)

    for alternative in alternatives:
        results = hybrid_search(alternative, 50)
        all_result_lists.append(results)

    merged_results = reciprocal_rank_fusion(all_result_lists)

    final_results = merged_results[:top_k]

    latency = time.time() - start_time

    return final_results, latency


def hit_at_3(results, expected_source):
    for rank, result in enumerate(results[:3], start=1):
        if result["source"] == expected_source:
            return 1

    return 0


def metadata_filter_test():
    question = "What is the meal reimbursement limit?"

    print("\nMetadata filtering test")

    all_results = retrieve(question, k=10)

    filtered_results = retrieve(
        question,
        k=10,
        department="HR",
        year=2026
    )

    print("\nResults without metadata filter:")

    for result in all_results:
        print(
            result["source"],
            "Department:", result["department"],
            "Year:", result["year"]
        )

    print("\nResults with department=HR and year=2026:")

    for result in filtered_results:
        print(
            result["source"],
            "Department:", result["department"],
            "Year:", result["year"]
        )

    print("\nOutdated 2024 document removed from filtered results:")

    outdated_found = any(
        result["year"] == 2024
        or result["source"] == "travel_policy_2024.txt"
        for result in filtered_results
    )

    print(not outdated_found)


def main():
    questions = [
        ("How many casual leaves are available?", "leave_policy.txt"),
        ("What is the earned leave carry forward limit?", "leave_policy.txt"),
        ("How many days can employees work from home?", "work_from_home.txt"),
        ("What are the office working hours?", "attendance_policy.txt"),
        ("What is the daily meal reimbursement limit?", "expense_policy.txt"),
        ("How soon should travel expenses be submitted?", "expense_policy.txt"),
        ("What security step is required when logging in?", "it_security.txt"),
        ("What should an employee do if a company device is lost?", "it_security.txt"),
        ("How often are employee performance reviews conducted?", "performance_policy.txt"),
        ("How long is eligible maternity leave?", "parental_leave.txt"),
        ("How many days of paternity leave are provided?", "parental_leave.txt"),
        ("Which department can use the work from home policy?", "work_from_home.txt")
    ]

    bm25_hits = 0
    vector_hits = 0
    hybrid_hits = 0
    rerank_hits = 0
    rewrite_hits = 0

    print("\nTask 2: Retrieval comparison")

    for question, expected_source in questions:
        print("\nQuestion:", question)
        print("Expected source:", expected_source)

        bm25_results = bm25_search(question, 50)
        vector_results = vector_search(question, 50)

        hybrid_results = reciprocal_rank_fusion(
            [bm25_results, vector_results]
        )

        reranked_results = rerank(
            question,
            hybrid_results[:50],
            5
        )

        rewritten_results, latency = rewritten_search(
            question,
            3
        )

        bm25_hit = hit_at_3(bm25_results, expected_source)
        vector_hit = hit_at_3(vector_results, expected_source)
        hybrid_hit = hit_at_3(hybrid_results, expected_source)
        rerank_hit = hit_at_3(reranked_results, expected_source)
        rewrite_hit = hit_at_3(rewritten_results, expected_source)

        bm25_hits += bm25_hit
        vector_hits += vector_hit
        hybrid_hits += hybrid_hit
        rerank_hits += rerank_hit
        rewrite_hits += rewrite_hit

        print("BM25 Hit@3:", bm25_hit)
        print("Vector Hit@3:", vector_hit)
        print("Hybrid Hit@3:", hybrid_hit)

        print("\nHybrid rank before reranking:")

        for rank, result in enumerate(hybrid_results[:5], start=1):
            print(rank, result["source"])

        print("\nRank after reranking:")

        for rank, result in enumerate(reranked_results, start=1):
            print(rank, result["source"])

        print("Reranked Hit@3:", rerank_hit)
        print("Query rewriting Hit@3:", rewrite_hit)
        print("Query rewriting latency:", round(latency, 2), "seconds")

    total = len(questions)

    print("\nFinal Hit@3 results")

    print("BM25:", bm25_hits, "/", total)
    print("Vector:", vector_hits, "/", total)
    print("Hybrid:", hybrid_hits, "/", total)
    print("Reranking:", rerank_hits, "/", total)
    print("Query rewriting:", rewrite_hits, "/", total)

    print("\nHit@3 percentages")

    print("BM25:", round(bm25_hits / total * 100, 2), "%")
    print("Vector:", round(vector_hits / total * 100, 2), "%")
    print("Hybrid:", round(hybrid_hits / total * 100, 2), "%")
    print("Reranking:", round(rerank_hits / total * 100, 2), "%")
    print("Query rewriting:", round(rewrite_hits / total * 100, 2), "%")

    metadata_filter_test()


if __name__ == "__main__":
    main()
