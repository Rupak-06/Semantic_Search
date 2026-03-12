from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os

from core.embeddings import Embedder
from core.vector_store import VectorStore
from core.clustering import FuzzyCluster
from core.semantic_cache import SemanticCache
from core.search import SemanticSearch

app = FastAPI(
    title="Semantic Search API",
    description="Semantic search with fuzzy clustering and semantic cache.",
    version="1.0.0"
)

INDEX_DIR = "index"

INDEX_PATH    = os.path.join(INDEX_DIR, "faiss.index")
DOCS_PATH     = os.path.join(INDEX_DIR, "documents.pkl")
CLUSTER_PATH  = os.path.join(INDEX_DIR, "cluster_model.pkl")


# ── Startup: load pre-built index ────────────────────────────────────────────

if not os.path.exists(INDEX_PATH):
    raise RuntimeError(
        f"Index not found at '{INDEX_PATH}'. "
        "Please run:  python -m scripts.build_index"
    )

print("Loading embedder...")
embedder = Embedder()

print("Loading vector store from disk...")
vector_store = VectorStore.load(INDEX_PATH, DOCS_PATH)

print("Loading cluster model from disk...")
clusterer = FuzzyCluster.load(CLUSTER_PATH)

cache = SemanticCache()
search_engine = SemanticSearch(vector_store)

print("API ready.")


# ── Models ───────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/query")
def query(req: QueryRequest):

    query_text = req.query

    embedding = embedder.encode([query_text])[0]

    cluster = int(clusterer.dominant_cluster(embedding))

    cache_result = cache.lookup(embedding, cluster=cluster)

    if cache_result["hit"]:

        entry = cache_result["entry"]

        return {
            "query": query_text,
            "cache_hit": True,
            "matched_query": entry["query"],
            "similarity_score": cache_result["score"],
            "result": entry["result"],
            "dominant_cluster": entry["cluster"]
        }

    results = search_engine.query(embedding)

    result = results[0]

    cache.store(query_text, embedding, result, cluster)

    return {
        "query": query_text,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": result,
        "dominant_cluster": cluster
    }


@app.get("/cache/stats")
def cache_stats():

    return cache.stats()


@app.delete("/cache")
def clear_cache():

    cache.clear()

    return {"message": "cache cleared"}