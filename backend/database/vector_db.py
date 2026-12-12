from backend.algorithms.brute_force import BruteForceSearch
from backend.algorithms.kdtree import KDTree
from backend.algorithms.hnsw import HNSW
from backend.metrics.cosine import cosine_similarity
from backend.metrics.euclidean import euclidean_distance
from backend.metrics.manhattan import manhattan_distance
from backend.models.vector_item import VectorItem

# metric name -> (scoring function, higher_is_better)
METRICS = {
    "cosine": (cosine_similarity, True),
    "euclidean": (euclidean_distance, False),
    "manhattan": (manhattan_distance, False),
}

ALGORITHMS = ("brute_force", "kd_tree", "hnsw")


class VectorDB:

    def __init__(self):
        self.vectors = []
        self.brute_force = BruteForceSearch()
        self.kdtree = None
        self.hnsw = HNSW()

    def insert(self, vector_item: VectorItem):
        # 1. Track the element in our primary master record list
        self.vectors.append(vector_item)

        # 2. Rebuild the KD-Tree structure completely from the new collection array
        self.kdtree = KDTree(self.vectors)

        # 3. Stream the entry dynamically into our continuous HNSW graph
        self.hnsw.insert(vector_item)

    def insert_many(self, vectors: list[VectorItem]):
        for vector in vectors:
            self.insert(vector)

    def delete(self, vector_id) -> bool:
        """Remove one vector by id. Returns True when a record was removed."""
        target = str(vector_id)
        remaining = [v for v in self.vectors if str(v.id) != target]

        if len(remaining) == len(self.vectors):
            return False

        self._rebuild_indexes(remaining)
        return True

    def _rebuild_indexes(self, vectors: list[VectorItem]):
        """Reload every index from the remaining records so they stay in sync."""
        self.vectors = list(vectors)
        self.kdtree = KDTree(self.vectors) if self.vectors else None

        self.hnsw = HNSW()
        for item in self.vectors:
            self.hnsw.insert(item)

    @staticmethod
    def resolve_metric(metric: str):
        """Return (scoring function, higher_is_better) for a metric name."""
        key = (metric or "cosine").lower()
        if key not in METRICS:
            raise ValueError(
                f"Unknown metric '{metric}'. Use one of: {', '.join(METRICS)}."
            )
        return METRICS[key]

    def search(
        self,
        query_vector: list[float],
        algorithm: str = "brute_force",
        metric: str = "cosine",
        top_k: int = 5,
    ):
        """Search the collection. Always returns a list of (VectorItem, score)."""
        algorithm = (algorithm or "brute_force").lower()
        metric_fn, higher_is_better = self.resolve_metric(metric)
        top_k = max(1, int(top_k))

        if algorithm not in ALGORITHMS:
            raise ValueError(
                f"Unknown search algorithm '{algorithm}'. "
                f"Use one of: {', '.join(ALGORITHMS)}."
            )

        if not self.vectors:
            return []

        if algorithm == "brute_force":
            return self.brute_force.search(
                self.vectors,
                query_vector,
                metric_fn,
                top_k=top_k,
                reverse=higher_is_better,
            )

        if algorithm == "kd_tree":
            return self._search_kdtree(query_vector, metric_fn, higher_is_better, top_k)

        return self._search_hnsw(query_vector, metric_fn, higher_is_better, top_k)

    def _search_kdtree(self, query_vector, metric_fn, higher_is_better, top_k):
        if self.kdtree is None:
            return []

        # The tree ranks candidates with Euclidean distance, then the selected
        # metric re-scores them.
        candidates = self.kdtree.search_knn(query_vector, top_k)
        return self._rescore(query_vector, candidates, metric_fn, higher_is_better, top_k)

    def _search_hnsw(self, query_vector, metric_fn, higher_is_better, top_k):
        if self.hnsw.entry_point is None:
            return []

        candidates = self.hnsw.search_top_k(query_vector, top_k)
        return self._rescore(query_vector, candidates, metric_fn, higher_is_better, top_k)

    @staticmethod
    def _rescore(query_vector, candidates, metric_fn, higher_is_better, top_k):
        scored = [
            (item, metric_fn(query_vector, item.vector))
            for item, _distance in candidates
        ]
        scored.sort(key=lambda pair: pair[1], reverse=higher_is_better)
        return scored[:top_k]

    def search_top_k(self, query_vector: list[float], top_k: int = 5):
        """Return the top_k most similar vectors ranked by cosine similarity."""
        return self.search(
            query_vector,
            algorithm="brute_force",
            metric="cosine",
            top_k=top_k,
        )

    def get_statistics(self) -> dict:
        return {
            "vectors": len(self.vectors),
            "kdtree": self.kdtree is not None,
            "hnsw_nodes": len(self.hnsw.nodes),
        }
