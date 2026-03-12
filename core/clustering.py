from sklearn.mixture import GaussianMixture
import pickle


class FuzzyCluster:

    def __init__(self, n_clusters=15):

        self.model = GaussianMixture(
            n_components=n_clusters,
            covariance_type="full"
        )

    def fit(self, embeddings):

        self.model.fit(embeddings)

    def get_distribution(self, embedding):

        return self.model.predict_proba([embedding])[0]

    def dominant_cluster(self, embedding):

        probs = self.get_distribution(embedding)
        return probs.argmax()

    def save(self, path):

        with open(path, "wb") as f:
            pickle.dump(self.model, f)

        print(f"Cluster model saved: {path}")

    @classmethod
    def load(cls, path):

        with open(path, "rb") as f:
            model = pickle.load(f)

        n_clusters = model.n_components
        instance = cls(n_clusters)
        instance.model = model

        print(f"Cluster model loaded: {n_clusters} clusters")
        return instance