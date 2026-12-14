
import os
import json
import faiss
import numpy as np

from pathlib import Path
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

# 1. Set project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# 2. Load API key
load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found in .env")

# 3. Initialize Gemini
client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-4-hydrogen"

# 4. Load embedding model
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# 5. Load FAISS index
index = faiss.read_index(
    str(BASE_DIR / "models" / "faq_index.faiss")
)

# 6. Load FAQ metadata
with open(
    BASE_DIR / "models" / "faq_metadata.json",
    "r",
    encoding="utf-8"
) as file:
    documents = json.load(file)


def retrieve_faqs(question, top_k=3):

    # Convert question into embedding
    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    # Search FAISS
    scores, indices = index.search(
        query_embedding,
        top_k
    )

    retrieved_documents = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        retrieved_documents.append({
            "score": float(score),
            "document": documents[idx]
        })

    return retrieved_documents


def generate_response(question):

    # Retrieve relevant FAQs
    results = retrieve_faqs(question)

    context = "\n\n".join(
        item["document"] for item in results
    )

    # Build prompt
    prompt = f"""
You are an AI customer support assistant.

Answer the customer's question using ONLY the
company information provided below.

If the information is insufficient, clearly say
that the issue needs to be checked by support.
Do not invent refund approvals, transaction
statuses, or company policies.

Company knowledge base:
{context}

Customer question:
{question}

Write a polite, clear and concise response.
"""

    # Generate response using Gemini
    response = client.interactions.create(
        model=MODEL_NAME,
        input=prompt
    )

    return response.output_text, results


# 7. Test the complete RAG pipeline
if __name__ == "__main__":

    question = (
        "My money was deducted twice "
        "for one order. What should I do?"
    )

    print("\nCustomer Question:")
    print(question)

    answer, retrieved = generate_response(question)

    print("\nRetrieved FAQs:")

    for item in retrieved:
        print(
            f"\nSimilarity: {item['score']:.4f}"
        )
        print(item["document"])

    print("\nAI Generated Response:")
    print(answer)
