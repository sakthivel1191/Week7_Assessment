
import re
import csv
from pathlib import Path

from rag_pipeline import retrieve, fit_context, create_context, call_openrouter


BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

questions = [
    "How many casual leaves are available per year?",
    "How many earned leaves can be carried forward?",
    "How many days per week can employees work from home?",
    "What are the office working hours?",
    "What is the daily meal reimbursement limit?",
    "How many days are allowed for submitting travel expenses?",
    "What security step is required for employee accounts?",
    "How long is maternity leave?",
    "What is the company's international relocation allowance?",
    "How many paid holidays are provided for overseas contractors?"
]


def validate_citations(answer, retrieved_chunks):
    citation_pattern = r"\[Source: ([^,\]]+), Page (\d+)\]"

    citations = re.findall(citation_pattern, answer)

    retrieved_sources = set()

    for chunk in retrieved_chunks:
        retrieved_sources.add(
            (chunk["source"], str(chunk["page"]))
        )

    invalid_citations = []

    for citation in citations:
        if citation not in retrieved_sources:
            invalid_citations.append(citation)

    return citations, invalid_citations


def generate_answer(question, context, prompt_version):
    if prompt_version == 1:
        prompt = f"""
Answer the following company policy question.

Context:
{context}

Question:
{question}

Answer:
"""

    elif prompt_version == 2:
        prompt = f"""
Answer the question using only the information in the context.

Do not use outside knowledge.

Context:
{context}

Question:
{question}

Answer:
"""

    else:
        prompt = f"""
You are a company policy assistant.

Use ONLY the provided context.
Do not use outside knowledge.
If the answer is not available in the context, reply exactly:
I don't have information on that.

Add a citation after every factual statement.

Use this exact citation format:
[Source: filename, Page number]

Do not create or guess source names or page numbers.

Context:
{context}

Question:
{question}

Answer:
"""

    return call_openrouter(prompt)


def main():
    results = []

    print("Task 3: Citation and prompt comparison")

    for question in questions:
        print("\nQuestion:", question)

        chunks = retrieve(question, k=4)
        selected_chunks = fit_context(chunks, budget=500)
        context = create_context(selected_chunks)

        for prompt_version in [1, 2, 3]:
            print("\nPrompt version:", prompt_version)

            generated_answer = generate_answer(
                question,
                context,
                prompt_version
            )

            citations, invalid_citations = validate_citations(
                generated_answer,
                selected_chunks
            )

            print("Answer:")
            print(generated_answer)

            print("Citations:", citations)
            print("Invalid citations:", invalid_citations)

            results.append({
                "question": question,
                "prompt_version": prompt_version,
                "answer": generated_answer,
                "citations": str(citations),
                "invalid_citations": str(invalid_citations)
            })

    output_file = RESULTS_DIR / "citation_results.csv"

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        fieldnames = [
            "question",
            "prompt_version",
            "answer",
            "citations",
            "invalid_citations"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nResults saved to:", output_file)


def manual_faithfulness_check():
    print("\nManual faithfulness check")
    print("Review five answers against their retrieved context.")

    for question in questions[:5]:
        chunks = retrieve(question, k=4)
        selected_chunks = fit_context(chunks, budget=500)
        context = create_context(selected_chunks)

        answer = generate_answer(
            question,
            context,
            3
        )

        print("\nQuestion:", question)
        print("\nRetrieved context:")
        print(context)

        print("\nGenerated answer:")
        print(answer)

        print("\nCheck whether every factual statement is supported by the context.")


if __name__ == "__main__":
    main()
    manual_faithfulness_check()
