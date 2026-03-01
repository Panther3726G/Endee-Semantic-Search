from sentence_transformers import SentenceTransformer
import requests

model = SentenceTransformer("all-MiniLM-L6-v2")

documents = [
    "Endee is a high performance vector database.",
    "Vector databases are used in AI applications.",
    "RAG combines retrieval and generation.",
    "Semantic search understands meaning not keywords."
]

BASE_URL = "http://localhost:8080"

# Create index
requests.post(
    f"{BASE_URL}/api/v1/index/create",
    json={"index_name": "ai_index", "dimension": 384}
)

for i, doc in enumerate(documents):
    embedding = model.encode(doc).tolist()

    data = {
        "index_name": "ai_index",
        "vectors": [{
            "id": str(i),
            "values": embedding,
            "metadata": {"text": doc}
        }]
    }

    requests.post(
        f"{BASE_URL}/api/v1/vector/upsert",
        json=data
    )

print("✅ Documents embedded successfully!")
