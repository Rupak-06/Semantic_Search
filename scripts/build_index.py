import os
from tqdm import tqdm

from core.embeddings import Embedder
from core.vector_store import VectorStore
from core.clustering import FuzzyCluster

DATA_DIR = "data/20_newsgroups"
INDEX_DIR = "index"

def load_documents():

    docs = []

    for root, _, files in os.walk(DATA_DIR):

        for f in files:

            path = os.path.join(root, f)

            with open(path, "r", errors="ignore") as file:
                docs.append(file.read())

    return docs


def main():

    os.makedirs(INDEX_DIR, exist_ok=True)

    embedder = Embedder()

    print(f"Loading documents from {DATA_DIR}...")
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")

    print("Embedding documents... (this may take a few minutes)")
    embeddings = embedder.encode(docs)

    dim = embeddings.shape[1]

    print("Building vector store...")
    store = VectorStore(dim)
    store.add(embeddings, docs)
    store.save(
        os.path.join(INDEX_DIR, "faiss.index"),
        os.path.join(INDEX_DIR, "documents.pkl")
    )

    print("Fitting cluster model...")
    clusterer = FuzzyCluster()
    clusterer.fit(embeddings)
    clusterer.save(os.path.join(INDEX_DIR, "cluster_model.pkl"))

    print("Index built and saved successfully.")
    print(f"Files saved to: {INDEX_DIR}/")


if __name__ == "__main__":
    main()