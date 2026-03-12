import numpy as np

class SemanticCache:

    def __init__(self, threshold=0.85):

        self.entries = []
        self.threshold = threshold

        self.hit_count = 0
        self.miss_count = 0

    def cosine(self, a, b):

        return np.dot(a, b)

    def lookup(self, query_vector, cluster=None):

        best_score = 0
        best_entry = None

        for entry in self.entries:

            if cluster is not None and entry.get("cluster") != cluster:
                continue

            score = self.cosine(query_vector, entry["embedding"])

            if score > best_score:
                best_score = score
                best_entry = entry

        if best_entry and best_score >= self.threshold:

            self.hit_count += 1

            return {
                "hit": True,
                "entry": best_entry,
                "score": float(best_score)
            }

        self.miss_count += 1
        return {"hit": False}

    def store(self, query, embedding, result, cluster):

        self.entries.append({
            "query": query,
            "embedding": embedding,
            "result": result,
            "cluster": cluster
        })

    def stats(self):

        total = len(self.entries)

        hit_rate = 0
        if total > 0:
            hit_rate = self.hit_count / (self.hit_count + self.miss_count)

        return {
            "total_entries": total,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": hit_rate
        }

    def clear(self):

        self.entries = []
        self.hit_count = 0
        self.miss_count = 0