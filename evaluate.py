
import json
import pandas as pd
from rag_pipeline import answer
from config import RESULTS_DIR

def load_golden():

    with open(
        "data/golden.jsonl",
        encoding="utf-8"
    ) as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]

def main():

    questions = load_golden()

    results = []

    for item in questions:

        output = answer(
            item["question"],
            k=4
        )

        retrieved_sources = [
            chunk["source"]
            for chunk in output["chunks"]
        ]

        if item["type"] == "unanswerable":

            retrieval_ok = (
                output["answer"] ==
                "I don't have information on that."
            )

        else:

            retrieval_ok = (
                item["source"] in retrieved_sources
            )

        results.append({

            "question": item["question"],
            "expected_answer": item["answer"],
            "generated_answer": output["answer"],
            "expected_source": item["source"],
            "retrieved_sources": ", ".join(retrieved_sources),
            "retrieval_ok": retrieval_ok

        })

        print("\nQuestion:", item["question"])
        print("Expected:", item["answer"])
        print("Generated:", output["answer"])
        print("Retrieval correct:", retrieval_ok)

    df = pd.DataFrame(results)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        RESULTS_DIR / "golden_results.csv",
        index=False
    )

    print("\nTotal questions:", len(df))

    print(
        "Pass rate:",
        round(df["retrieval_ok"].mean(), 2)
    )

    print("Results saved successfully")

if __name__ == "__main__":
    main()
