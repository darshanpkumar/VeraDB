import random

from backend.models.vector_item import VectorItem
from backend.metrics.euclidean import euclidean_distance


class HNSWNode:
    """
    Represents one node in the HNSW graph.
    """

    def __init__(
        self,
        vector_item: VectorItem,
        level: int
    ):
        self.vector_item = vector_item
        self.level = level

        # neighbors[level] = list of connected nodes
        self.neighbors = {
            i: [] for i in range(level + 1)
        }


class HNSW:
    """
    Hierarchical Navigable Small World Graph.

    Every node keeps at most `max_connections` (M) neighbors per layer, so the
    graph stays bounded instead of turning into a complete graph.
    """

    def __init__(
        self,
        max_connections: int = 8
    ):
        self.entry_point = None
        self.max_level = -1
        self.max_connections = max_connections
        self.nodes = []

    def random_level(self, probability: float = 0.5) -> int:
        """
        Generate a random level for a new node.
        """
        level = 0
        while random.random() < probability:
            level += 1
        return level

    def _distance_between(self, node1: HNSWNode, node2: HNSWNode) -> float:
        return euclidean_distance(
            node1.vector_item.vector,
            node2.vector_item.vector
        )

    def _link(self, source: HNSWNode, target: HNSWNode, level: int):
        """
        Add one directed edge, keeping the neighbor list within max_connections.
        """
        neighbors = source.neighbors.setdefault(level, [])

        if target in neighbors:
            return

        if len(neighbors) < self.max_connections:
            neighbors.append(target)
            return

        # Full list: keep the target only when it is closer than the worst link.
        worst = max(
            neighbors,
            key=lambda neighbor: self._distance_between(source, neighbor)
        )

        if self._distance_between(source, target) < self._distance_between(source, worst):
            neighbors.remove(worst)
            neighbors.append(target)

    def connect_nodes(self, node1: HNSWNode, node2: HNSWNode, level: int):
        """
        Connect two nodes at a given level in both directions.
        """
        self._link(node1, node2, level)
        self._link(node2, node1, level)

    def distance(self, node: HNSWNode, query_vector: list[float]) -> float:
        """
        Calculate the Euclidean distance between a node's vector and the query vector.
        """
        return euclidean_distance(
            node.vector_item.vector,
            query_vector
        )

    def insert(self, vector_item: VectorItem):
        level = self.random_level()
        node = HNSWNode(
            vector_item,
            level
        )
        self.nodes.append(node)

        # Handle the First Node case
        if self.entry_point is None:
            self.entry_point = node
            self.max_level = level
            return

        # Update Global Highest Level if this node surpasses it
        if level > self.max_level:
            self.max_level = level
            self.entry_point = node

        # Step 2: Link the new node, capped at max_connections per layer
        for existing in self.nodes[:-1]:
            max_shared_level = min(
                existing.level,
                node.level
            )

            for layer in range(max_shared_level + 1):
                self.connect_nodes(existing, node, layer)

    def search_layer(self, query_vector: list[float], entry_node: HNSWNode, level: int) -> HNSWNode:
        """
        Search a single HNSW layer using a greedy local neighbor check.
        """
        if level > entry_node.level:
            return entry_node

        current = entry_node
        current_distance = self.distance(current, query_vector)

        changed = True
        while changed:
            changed = False

            # Scan all neighbors specifically on this layer level
            for neighbor in current.neighbors.get(level, []):
                distance = self.distance(neighbor, query_vector)

                # If a neighbor gets us strictly closer to the target, move there
                if distance < current_distance:
                    current = neighbor
                    current_distance = distance
                    changed = True

        return current

    def search_layer_ef(
        self,
        query_vector: list[float],
        entry_node: HNSWNode,
        level: int,
        ef: int
    ) -> list[tuple[float, HNSWNode]]:
        """
        Best-first search on one layer that keeps the closest `ef` candidates.
        """
        if level > entry_node.level:
            return [(self.distance(entry_node, query_vector), entry_node)]

        visited = {id(entry_node)}
        entry_distance = self.distance(entry_node, query_vector)

        to_visit = [(entry_distance, entry_node)]
        results = [(entry_distance, entry_node)]

        while to_visit:
            to_visit.sort(key=lambda pair: pair[0])
            candidate_distance, candidate = to_visit.pop(0)

            worst = results[-1][0] if len(results) >= ef else float("inf")

            if candidate_distance > worst:
                break

            for neighbor in candidate.neighbors.get(level, []):
                if id(neighbor) in visited:
                    continue

                visited.add(id(neighbor))
                neighbor_distance = self.distance(neighbor, query_vector)
                worst = results[-1][0] if len(results) >= ef else float("inf")

                if len(results) < ef or neighbor_distance < worst:
                    to_visit.append((neighbor_distance, neighbor))
                    results.append((neighbor_distance, neighbor))
                    results.sort(key=lambda pair: pair[0])
                    del results[ef:]

        return results

    def greedy_search(self, query_vector: list[float]):
        """
        Search from the highest graph layer down to layer 0.
        """
        if self.entry_point is None:
            return None

        current = self.entry_point

        # Walk down from the highest express layer to layer 0
        for level in range(self.max_level, -1, -1):
            current = self.search_layer(query_vector, current, level)

        return current.vector_item

    def search(self, query_vector: list[float]):
        """
        Public search execution layer. Returns the single best match.
        """
        return self.greedy_search(query_vector)

    def search_top_k(self, query_vector: list[float], top_k: int = 5):
        """
        Return up to top_k (VectorItem, distance) pairs, nearest first.
        """
        if self.entry_point is None or top_k <= 0:
            return []

        current = self.entry_point

        # Greedy descent through the upper layers
        for level in range(self.max_level, 0, -1):
            current = self.search_layer(query_vector, current, level)

        ef = max(top_k, self.max_connections)
        results = self.search_layer_ef(query_vector, current, 0, ef)
        results.sort(key=lambda pair: pair[0])

        return [
            (node.vector_item, distance)
            for distance, node in results[:top_k]
        ]
