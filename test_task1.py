
from rag_pipeline import answer, retrieve, fit_context

question = "How many casual leaves are provided?"

for k in [2, 5, 10]:

    chunks = retrieve(question, k)

    selected = fit_context(chunks, budget=100)

    print("\nK value:", k)
    print("Retrieved chunks:", len(chunks))
    print("Selected chunks:", len(selected))

    result = answer(question, k=k, budget=100)

    print("Answer:", result["answer"])
