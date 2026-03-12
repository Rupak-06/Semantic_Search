class SemanticSearch:

    def __init__(self, vector_store):

        self.vector_store = vector_store

    def query(self, embedding):

        return self.vector_store.search(
            embedding.reshape(1, -1)
        )