"""BFS pathfinding (Algorithm 2) and collective synthesis (Algorithm 3).

Choices the pseudocode leaves implicit are resolved by the paper's worked examples
(Figs. 6, 7, 15), which the tests reproduce:

- `t` advances once per BFS level (Fig. 6(d): NPU 5 is reached at t=1, not later), and a
  node reached at level t forwards no earlier than its arrival (Sec. 4.6 arrival times;
  with unit durations this is the same as scanning a snapshot of `visited` per level).
- `visited` is scanned, and NextDevices returned, in ascending node id; the first
  predecessor found at a level wins. Scanning in insertion order instead contradicts
  Fig. 15 (chunk 11 must reach NPU 8 via 5, not directly from 7).
- Conditions of equal distance keep their input order (stable sort).
"""

from __future__ import annotations

from pccl.collective import Collective, Condition
from pccl.schedule import Schedule, Transfer
from pccl.ten import TimeExpandedNetwork

Path = list[tuple[int, int]]  # [(t, next_node), ...]: send to next_node at timestep t


def bfs(ten: TimeExpandedNetwork, condition: Condition) -> dict[int, Path]:
    """Algorithm 2: grow a BFS over the TEN from c.src until every c.dest is visited.

    Returns a path for every node visited, including ones outside c.dests.
    """
    unreachable = condition.dests - ten.topology.hop_distances(condition.src).keys()
    if unreachable:
        raise ValueError(f"chunk {condition.chunk}: {sorted(unreachable)} unreachable from {condition.src}")

    t = ten.next_available_time(condition.src, 0)
    arrival = {condition.src: 0}  # visited set, extended with arrival time (Sec. 4.6)
    paths: dict[int, Path] = {condition.src: []}
    while not condition.dests <= arrival.keys():
        for current, arrived in sorted(arrival.items()):
            if arrived > t:
                continue
            for nxt in ten.next_devices(current, t):
                if nxt in arrival:
                    continue
                arrival[nxt] = t + ten.duration(current, nxt)
                paths[nxt] = paths[current] + [(t, nxt)]
        t += 1
    return paths


def chunk_transfers(ten: TimeExpandedNetwork, condition: Condition, paths: dict[int, Path]) -> list[Transfer]:
    """Keep only the paths that end at c.dests (Fig. 6(e)) and flatten them into transfers.

    Relays on a kept path stay in; branches leading only to non-destinations are dropped.
    Paths to different destinations share prefixes, so each transfer appears once.
    """
    transfers: dict[tuple[int, int], Transfer] = {}
    for dest in sorted(condition.dests):
        prev = condition.src
        for t, node in paths[dest]:
            transfers.setdefault((prev, node), Transfer(condition.chunk, prev, node, t, t + ten.duration(prev, node)))
            prev = node
    return sorted(transfers.values(), key=lambda tr: (tr.start, tr.src, tr.dst))


def condition_distance(ten: TimeExpandedNetwork, condition: Condition) -> int:
    """c.dist: the maximum shortest-path hop count from c.src to any of c.dests."""
    hops = ten.topology.hop_distances(condition.src)
    return max(hops[d] for d in condition.dests)


def synthesize(ten: TimeExpandedNetwork, collective: Collective) -> Schedule:
    """Algorithm 3: route conditions longest-first, removing each one's TEN links as it is routed.

    Consumes `ten`: links occupied here stay occupied.
    """
    order = sorted(collective, key=lambda c: condition_distance(ten, c), reverse=True)
    transfers: list[Transfer] = []
    for condition in order:
        routed = chunk_transfers(ten, condition, bfs(ten, condition))
        for tr in routed:
            ten.occupy(tr.src, tr.dst, tr.start)
        transfers.extend(routed)
    return Schedule(tuple(transfers))
