
import json
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)
from ragas.llms import llm_factory
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig
from langchain_huggingface import HuggingFaceEmbeddings
from openai import AsyncOpenAI
from rag_pipeline import answer
from config import (
    OPENROUTER_API_KEY,
    OPENROUTER_MODEL,
    RESULTS_DIR
)


def main():

    if not OPENROUTER_API_KEY:
        print("ERROR: OpenRouter API key is missing.")
        return

    questions = []
    answers = []
    contexts = []
    ground_truths = []

    with open("data/golden.jsonl", encoding="utf-8") as file:
        golden_data = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    print("Loading golden dataset...")

    for item in golden_data:
        result = answer(item["question"], k=4)

        questions.append(item["question"])
        answers.append(result["answer"])

        contexts.append([
            chunk["text"]
            for chunk in result["chunks"]
        ])

        ground_truths.append(item["answer"])

    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    })

    print("Connecting to OpenRouter...")

    client = AsyncOpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
        timeout=180.0,
        max_retries=2
    )

    evaluator_llm = llm_factory(
        OPENROUTER_MODEL,
        client=client
    )

    print("Loading local Hugging Face embeddings...")

    local_embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

    evaluator_embeddings = LangchainEmbeddingsWrapper(
        local_embeddings
    )

    print("Starting RAGAS evaluation...")

    results = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        ],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        run_config=RunConfig(
            max_workers=2,
            timeout=180,
            max_retries=2
        )
    )

    print("\nRAGAS Evaluation Results")
    print(results)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_pandas().to_csv(
        RESULTS_DIR / "ragas_scores.csv",
        index=False
    )

    print("\nRAGAS results saved successfully")
    print("File: results/ragas_scores.csv")


if __name__ == "__main__":
    main()
