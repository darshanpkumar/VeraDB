from backend.models.vector_item import VectorItem
from backend.metrics.euclidean import euclidean_distance


class KDNode:
    """
    Represents a single node in the KD-Tree.
    """

    def __init__(
        self,
        vector_item: VectorItem,
        axis: int
    ):
        self.vector_item = vector_item
        self.axis = axis

        self.left = None
        self.right = None


class KDTree:
    """
    KD-Tree implementation for nearest neighbor search.
    """

    def __init__(
        self,
        vectors: list[VectorItem]
    ):
        self.root = None

        if vectors:
            # Work on a copy: building the tree sorts the list.
            self.root = self.build_tree(list(vectors), depth=0)

    def build_tree(
        self,
        vectors: list[VectorItem],
        depth: int
    ):
        if not vectors:
            return None

        dimensions = len(vectors[0].vector)
        axis = depth % dimensions

        vectors.sort(
            key=lambda item: item.vector[axis]
        )

        median = len(vectors) // 2

        node = KDNode(
            vector_item=vectors[median],
            axis=axis
        )

        node.left = self.build_tree(
            vectors[:median],
            depth + 1
        )

        node.right = self.build_tree(
            vectors[median + 1:],
            depth + 1
        )

        return node

    def search(self, query_vector):
        """Return the single nearest (VectorItem, distance) pair."""
        results = self.search_knn(query_vector, 1)

        if not results:
            return None, float("inf")

        return results[0]

    def search_knn(self, query_vector, k: int = 5):
        """Return up to k nearest (VectorItem, distance) pairs, nearest first."""
        results = []

        if self.root is None or k <= 0:
            return results

        self._knn_recursive(self.root, query_vector, k, results)
        results.sort(key=lambda pair: pair[1])

        return results

    def _knn_recursive(self, node, query_vector, k, results):
        if node is None:
            return

        distance = euclidean_distance(
            query_vector,
            node.vector_item.vector
        )

        results.append((node.vector_item, distance))
        results.sort(key=lambda pair: pair[1])
        del results[k:]

        axis = node.axis
        difference = query_vector[axis] - node.vector_item.vector[axis]

        if difference < 0:
            next_branch = node.left
            opposite_branch = node.right
        else:
            next_branch = node.right
            opposite_branch = node.left

        self._knn_recursive(
            next_branch,
            query_vector,
            k,
            results
        )

        # Only cross the splitting plane when it can still hold a better point.
        worst_distance = results[-1][1] if len(results) >= k else float("inf")

        if abs(difference) <= worst_distance:
            self._knn_recursive(
                opposite_branch,
                query_vector,
                k,
                results
            )
