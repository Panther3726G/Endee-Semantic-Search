from fastapi import FastAPI
from sentence_transformers import SentenceTransformer
import requests

# Create FastAPI app
app = FastAPI()

# Endee Server URL (Docker running on port 8080)
BASE_URL = "http://localhost:8080"

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# ---------------- HOME ROUTE ----------------
@app.get("/")
def home():
    return {"message": "Endee Semantic Search API Running"}


# ---------------- SEARCH ROUTE ----------------
@app.get("/search")
def search(query: str):

    # Convert text → vector embedding
    embedding = model.encode(query).tolist()

    # Send vector search request to Endee
    response = requests.post(
	f"{BASE_URL}/api/v1/index/search",
        json={
            "index_name": "ai_index",
            "vector": embedding,
            "top_k": 2
        }
    )

    # Safe response handling
    try:
        return response.json()
    except:
        return {
            "status": response.status_code,
            "response": response.text
        }
