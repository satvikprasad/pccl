"""ASTRA-sim analytical (congestion-aware) network configuration for a `Custom` topology.

The `Custom` topology is added to the pinned backend by
`patches/astra-network-analytical/0001-custom-topology.patch`; its file format follows
upstream ASTRA-sim's.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path

import yaml

from pccl.topology import Topology

Routes = Mapping[tuple[int, int], Sequence[int]]


def network_config(topology: Topology, routes: Routes | None = None) -> dict:
    """Describe `topology` link by link, with optional explicit multi-hop `routes`.

    ASTRA-sim numbers NPUs before switches, so switches must hold the highest node ids.
    Messages between devices that are not directly connected need an entry in `routes`.
    """
    npus = topology.npus
    if npus != list(range(len(npus))):
        raise ValueError("ASTRA-sim requires NPUs to be nodes 0..N-1, with switches numbered after them")
    routes = routes or {}
    for (src, dst), hops in routes.items():
        if len(hops) < 2 or hops[0] != src or hops[-1] != dst:
            raise ValueError(f"route {src}->{dst} must list nodes from src to dst inclusive: {hops}")
        missing = [(a, b) for a, b in pairwise(hops) if (a, b) not in topology.links]
        if missing:
            raise ValueError(f"route {src}->{dst} uses missing links {missing}")

    bandwidth: dict[int, dict[int, float]] = {}
    latency: dict[int, dict[int, float]] = {}
    for (src, dst), link in sorted(topology.links.items()):
        # 1 byte/ns == 1 GB/s (10^9 B/s), the unit of the network file.
        bandwidth.setdefault(src, {})[dst] = float(link.bw_bytes_per_ns)
        latency.setdefault(src, {})[dst] = float(link.alpha_ns)

    config = {
        "topology": ["Custom"],
        "npus_count": [len(npus)],
        "num_devices": [topology.num_nodes],
        "bandwidth": bandwidth,
        "latency": latency,
    }
    if routes:
        nested: dict[int, dict[int, list[int]]] = {}
        for (src, dst), hops in sorted(routes.items()):
            nested.setdefault(src, {})[dst] = list(hops)
        config["routes"] = nested
    return config


def write_network_config(path: Path, topology: Topology, routes: Routes | None = None) -> None:
    path.write_text(yaml.safe_dump(network_config(topology, routes), sort_keys=False, default_flow_style=None))
