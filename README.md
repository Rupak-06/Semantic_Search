# Semantic Search System with Fuzzy Clustering and Semantic Cache

## Overview

This project implements a **lightweight semantic search system** built on the **20 Newsgroups dataset (~20,000 documents)**.  
The system retrieves semantically relevant documents for natural language queries while avoiding redundant computation using a **semantic cache**.

Unlike traditional caching systems that rely on exact query matching, this implementation detects **semantically similar queries** using **vector embeddings and cosine similarity**.

The system is composed of three major components:

1. **Vector Embedding + Vector Database**
2. **Fuzzy Clustering of the corpus**
3. **Semantic Cache built from first principles**
4. **FastAPI service exposing the cache and search system**

---

# Dataset

Dataset used:

**20 Newsgroups Dataset**

Source:

https://archive.ics.uci.edu/dataset/113/twenty+newsgroups

The dataset contains approximately **20,000 documents across 20 categories**.

Example categories include:

- comp.graphics
- sci.space
- rec.sport.baseball
- talk.politics.guns
- misc.forsale

Although the dataset provides **20 labelled groups**, the real semantic structure of documents is more complex and overlapping.

---

# Data Preprocessing

The raw dataset contains several noisy elements including:

- Email headers
- Quoted replies
- Signature blocks
- Formatting artifacts

To improve semantic representation, the following preprocessing steps were applied:

- Removed headers and metadata
- Ignored quoted reply chains
- Ignored malformed text blocks
- Lowercased text for consistency

These choices ensure embeddings represent **semantic content rather than formatting noise**.

---

# Embedding Model

The system uses the **Sentence Transformers** model:

```
all-MiniLM-L6-v2
```

Reasons for choosing this model:

- Produces **high quality semantic sentence embeddings**
- Generates **384 dimensional vectors**
- Fast inference suitable for real-time systems
- Lightweight model size

Each document and query is converted into a **384-dimensional embedding vector**.

Example:

```
"The dog chased the ball"

→ [0.21, -0.18, 0.72, ... 384 values]
```

These embeddings represent the **semantic meaning of text in vector space**.

---

# Vector Database

Document embeddings are stored in a **FAISS vector index**.

FAISS was chosen because:

- It enables **fast similarity search**
- Efficient for thousands to millions of vectors
- Optimized for **cosine similarity / inner product search**
- Lightweight and easy to integrate with Python

This allows the system to retrieve **top-k semantically similar documents** for a query.

---

# Fuzzy Clustering

Traditional clustering assigns each document to **one cluster only**.

However, real-world documents often belong to **multiple topics simultaneously**.

Example:

```
"Political debate about gun legislation"
```

This document relates to both:

- Politics
- Firearms
- Law

To model this, the system uses **Gaussian Mixture Models (GMM)** to perform **fuzzy clustering**.

Instead of assigning a single label, each document receives a **probability distribution across clusters**.

Example:

```
Document 542

Cluster 1 (Politics) → 0.55
Cluster 2 (Firearms) → 0.32
Cluster 3 (Law) → 0.13
```

This approach captures **topic overlap and uncertainty** within the corpus.

---

# Determining the Number of Clusters

The number of clusters is not fixed at 20.

Instead, several values of **k** are evaluated and clustering quality is analyzed using:

- **Bayesian Information Criterion (BIC)**
- Cluster interpretability
- Boundary document analysis

The final cluster count is selected based on **semantic coherence and BIC score minimization**.

---

# Semantic Cache

Traditional caching systems (e.g., Redis) rely on **exact key matching**.

Example:

```
Query A: What caused the Challenger disaster?
Query B: Why did the Challenger shuttle explode?
```

Traditional cache:

```
MISS
```

However, these queries are **semantically equivalent**.

The implemented **semantic cache** solves this problem by:

1. Embedding incoming queries
2. Comparing them with cached query embeddings
3. Using cosine similarity to detect semantic matches

If similarity exceeds a configurable **threshold**, the cached result is reused.

Example:

```
Similarity = 0.91
Threshold = 0.85

→ Cache HIT
```

---

# Cache Data Structure

The cache stores entries in the following format:

```json
{
  "query": "...",
  "embedding": [...],
  "result": "...",
  "cluster": 3
}
```

Each cached entry contains:

- Original query
- Query embedding
- Retrieved result
- Dominant cluster assignment

---

# Cache Threshold Experiment

A critical tunable parameter is the **similarity threshold**.

Lower thresholds increase cache hits but may introduce incorrect matches.

Example observations:

| Threshold | Behaviour |
|--------|--------|
| 0.70 | high hit rate but weaker semantic precision |
| 0.85 | balanced performance |
| 0.95 | very strict matching |

Through experimentation, **0.85** provided the best trade-off between **accuracy and reuse efficiency**.

---

# Cluster-Aware Cache Lookup

Cluster membership is used to **optimize cache lookup efficiency**.

Instead of comparing the query with every cached entry, the system:

1. Identifies the **dominant cluster of the query**
2. Searches cache entries within that cluster

This reduces search cost as the cache grows.

---

# FastAPI Service

The system exposes a REST API built using **FastAPI**.

## Endpoint: Query

```
POST /query
```

Request body:

```json
{
 "query": "space shuttle explosion"
}
```

Example response:

```json
{
 "query": "space shuttle explosion",
 "cache_hit": true,
 "matched_query": "NASA shuttle disaster",
 "similarity_score": 0.91,
 "result": "...",
 "dominant_cluster": 3
}
```

If the query is not in the cache, the system performs a semantic search and stores the result.

---

## Endpoint: Cache Statistics

```
GET /cache/stats
```

Example output:

```json
{
 "total_entries": 42,
 "hit_count": 17,
 "miss_count": 25,
 "hit_rate": 0.405
}
```

---

## Endpoint: Clear Cache

```
DELETE /cache
```

This clears all cached entries and resets statistics.

---

# Running the Project

Create a virtual environment:

```
python -m venv venv
```

Activate the environment and install dependencies:

```
pip install -r requirements.txt
```

Start the API server:

```
uvicorn api.main:app --reload
```

Open the API documentation:

```
http://127.0.0.1:8000/docs
```

---

# Project Architecture

```
semantic-search-system
│
├── data
│
├── core
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── clustering.py
│   ├── semantic_cache.py
│   └── search.py
│
├── api
│   └── main.py
│
├── scripts
│   └── build_index.py
│
├── requirements.txt
└── README.md
```

---

# Key Design Decisions

| Component | Choice | Reason |
|--------|--------|--------|
| Embeddings | MiniLM | fast + high quality |
| Vector DB | FAISS | efficient similarity search |
| Clustering | Gaussian Mixture Model | supports fuzzy memberships |
| Cache | Custom implementation | required by assignment |
| API | FastAPI | lightweight production framework |

---

# Conclusion

This project demonstrates a **complete semantic retrieval pipeline**, combining:

- vector embeddings
- probabilistic clustering
- intelligent semantic caching
- API deployment

The design prioritizes **semantic understanding, efficiency, and system modularity**, providing a scalable architecture for semantic search applications.