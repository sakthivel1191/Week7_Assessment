# Week 7 – RAG Policy Q&A Assistant

## Project Overview

This project develops a Retrieval-Augmented Generation (RAG) based Company Policy Q&A Assistant.

The assistant retrieves information from company policy documents and generates answers using the OpenRouter API. It provides source citations and refuses to answer questions when the required information is unavailable.

## Technologies Used

- Python
- OpenRouter API
- Sentence Transformers
- ChromaDB
- BM25
- Reciprocal Rank Fusion
- CrossEncoder
- FastAPI
- RAGAS

## Task 1 – RAG Pipeline

Implemented document loading, parsing, chunking, embeddings and vector storage. Added similarity-based fallback, context budget management and grounded answer generation.

## Task 2 – Advanced Retrieval

Implemented BM25, vector retrieval, hybrid search, Reciprocal Rank Fusion, cross-encoder reranking, query rewriting and metadata filtering.

## Task 3 – Citations and Hallucination Control

Implemented source citations, citation validation, prompt comparison, manual faithfulness checking and a protected FastAPI endpoint.

## Task 4 – Golden Dataset and RAGAS

Created a 15-question golden dataset and evaluated the RAG pipeline using faithfulness, answer relevancy, context precision and context recall.

## Conclusion

The project demonstrates how RAG can help employees retrieve company policy information accurately. It uses document-based retrieval, grounded generation, citations and evaluation to reduce unsupported answers and improve trust in the assistant.