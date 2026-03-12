import faiss
import numpy as np
import pickle
import os


class VectorStore:

    def __init__(self, dim):

        self.index = faiss.IndexFlatIP(dim)
        self.documents = []

    def add(self, vectors, docs):

        self.index.add(np.array(vectors).astype("float32"))
        self.documents.extend(docs)

    def search(self, query_vector, k=5):

        scores, indices = self.index.search(query_vector, k)

        results = []
        for i in indices[0]:
            results.append(self.documents[i])

        return results

    def save(self, index_path, docs_path):

        faiss.write_index(self.index, index_path)

        with open(docs_path, "wb") as f:
            pickle.dump(self.documents, f)

        print(f"Vector store saved: {index_path}, {docs_path}")

    @classmethod
    def load(cls, index_path, docs_path):

        index = faiss.read_index(index_path)

        with open(docs_path, "rb") as f:
            documents = pickle.load(f)

        dim = index.d
        instance = cls(dim)
        instance.index = index
        instance.documents = documents

        print(f"Vector store loaded: {len(documents)} documents")
        return instance