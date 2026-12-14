
import json
import numpy as np
import faiss

from pathlib import Path
from sentence_transformers import SentenceTransformer

# Find project directories
BASE_DIR = Path(__file__).resolve().parents[1]

# 1. Load FAQ knowledge base
faq_path = BASE_DIR / "knowledge_base" / "faqs.json"

with open(faq_path, "r", encoding="utf-8") as file:
    faqs = json.load(file)

print("Total FAQs loaded:", len(faqs))

# 2. Load Sentence Transformer
print("\nLoading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Embedding model loaded!")

# 3. Prepare FAQ documents
documents = []

for faq in faqs:
    document = (
        f"Category: {faq['category']}. "
        f"Question: {faq['question']}. "
        f"Answer: {faq['answer']}"
    )

    documents.append(document)

# 4. Convert FAQs into embeddings
embeddings = embedding_model.encode(
    documents,
    convert_to_numpy=True,
    normalize_embeddings=True
)

embeddings = embeddings.astype("float32")

print("\nEmbedding shape:", embeddings.shape)

# 5. Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

# Add FAQ embeddings to index
index.add(embeddings)

print("FAISS index created!")
print("Total indexed documents:", index.ntotal)

# 6. Save FAISS index
models_dir = BASE_DIR / "models"
models_dir.mkdir(exist_ok=True)

faiss.write_index(
    index,
    str(models_dir / "faq_index.faiss")
)

# 7. Save corresponding FAQ documents
metadata_path = models_dir / "faq_metadata.json"

with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(documents, file, indent=4)

print("\nFAISS index and metadata saved!")

# 8. Test retrieval with a sample query
query = "My money was deducted twice for one order."

query_embedding = embedding_model.encode(
    [query],
    convert_to_numpy=True,
    normalize_embeddings=True
).astype("float32")

# Retrieve top 3 similar FAQs
scores, indices = index.search(query_embedding, 3)

print("\nCustomer Query:", query)
print("\nMost Relevant FAQs:\n")

for rank, (score, idx) in enumerate(
    zip(scores[0], indices[0]), start=1
):
    print(f"Result {rank}")
    print("Similarity Score:", round(float(score), 4))
    print("FAQ:", documents[idx])
    print("-" * 60)
