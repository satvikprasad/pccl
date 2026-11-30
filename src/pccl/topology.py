"""Physical network topology: nodes (NPUs and switches) and directed links."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Link:
    src: int
    dst: int
    alpha_ns: int  # latency of this link
    bw_bytes_per_ns: float  # bandwidth of this link, in 1 byte/ns (1 GB/s)

    def transfer_time_ns(self, size_bytes: float) -> float:
        """Alpha-beta model (Sec. 4.6): alpha + m * beta, where beta = 1 / bandwidth."""
        return self.alpha_ns + size_bytes / self.bw_bytes_per_ns


@dataclass
class Topology:
    num_nodes: int
    links: dict[tuple[int, int], Link]  # edge set, keyed by (src, dst)
    switches: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        for (src, dst), link in self.links.items():
            if (link.src, link.dst) != (src, dst):
                raise ValueError(f"link keyed by {(src, dst)} connects {(link.src, link.dst)}")
            if src == dst:
                raise ValueError(f"self-loop on node {src}")
            self._check_node(src)
            self._check_node(dst)
        for switch in self.switches:
            self._check_node(switch)
        # Ascending node id: the index order of d in the paper's TEN[t][s][d] matrix.
        self._neighbors: list[list[int]] = [[] for _ in range(self.num_nodes)]
        for src, dst in sorted(self.links):
            self._neighbors[src].append(dst)

    @classmethod
    def from_links(cls, num_nodes: int, links: list[Link], switches: frozenset[int] = frozenset()) -> Topology:
        keyed: dict[tuple[int, int], Link] = {}
        for link in links:
            key = (link.src, link.dst)
            if key in keyed:
                raise ValueError(f"duplicate link {key}")
            keyed[key] = link
        return cls(num_nodes, keyed, switches)

    @property
    def npus(self) -> list[int]:
        return [n for n in range(self.num_nodes) if n not in self.switches]

    def is_switch(self, node: int) -> bool:
        return node in self.switches

    def neighbors(self, u: int) -> list[int]:
        """Nodes reachable from `u` over one outgoing link, in ascending id order."""
        return self._neighbors[u]

    def link(self, src: int, dst: int) -> Link:
        return self.links[(src, dst)]

    def hop_distances(self, src: int) -> dict[int, int]:
        """Unweighted shortest-path hop count from `src` to every reachable node."""
        dist = {src: 0}
        queue = deque([src])
        while queue:
            u = queue.popleft()
            for v in self._neighbors[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        return dist

    def _check_node(self, node: int) -> None:
        if not 0 <= node < self.num_nodes:
            raise ValueError(f"node {node} out of range [0, {self.num_nodes})")
