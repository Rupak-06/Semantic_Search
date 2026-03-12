from sentence_transformers import SentenceTransformer

class Embedder:

    def __init__(self):
        # Fast and accurate sentence embedding model
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def encode(self, texts):
        return self.model.encode(texts, normalize_embeddings=True)