"""Chunk-centric collective conditions (Sec. 4.1, Fig. 5).

A collective is an ordered sequence of conditions. Each condition names one chunk,
the NPU that holds it in the precondition, and the NPUs that must hold it in the
postcondition. Order is significant: Algorithm 3 sorts conditions stably, so it is
the tie-break between conditions of equal distance.

Builders emit conditions in the order of the paper's examples: grouped by source,
then by chunk round, then by destination (Fig. 15's condition table).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Condition:
    chunk: int
    src: int
    dests: frozenset[int]

    def __post_init__(self) -> None:
        if not self.dests:
            raise ValueError(f"chunk {self.chunk} has no destinations")


Collective = tuple[Condition, ...]


def concurrent(*collectives: Collective) -> Collective:
    """Run several collectives (e.g. one per process group) at once.

    Chunks are renumbered consecutively so ids stay unique; condition order is preserved.
    """
    merged: list[Condition] = []
    for collective in collectives:
        for c in collective:
            merged.append(Condition(len(merged), c.src, c.dests))
    return tuple(merged)


def _from_triples(triples: Iterable[tuple[int, Iterable[int]]]) -> Collective:
    return tuple(Condition(i, src, frozenset(dests)) for i, (src, dests) in enumerate(triples))


def _check_group(group: Sequence[int]) -> None:
    if len(set(group)) != len(group):
        raise ValueError(f"process group has duplicate NPUs: {group}")
    if not group:
        raise ValueError("empty process group")


def broadcast(root: int, group: Sequence[int], chunks: int = 1) -> Collective:
    _check_group(group)
    return _from_triples((root, group) for _ in range(chunks))


def scatter(root: int, group: Sequence[int], chunks_per_npu: int = 1) -> Collective:
    _check_group(group)
    return _from_triples((root, [d]) for _ in range(chunks_per_npu) for d in group if d != root)


def all_gather(group: Sequence[int], chunks_per_npu: int = 1) -> Collective:
    """Every NPU's chunks must reach every NPU in the group (Fig. 5)."""
    _check_group(group)
    return _from_triples((src, group) for src in group for _ in range(chunks_per_npu))


def all_to_allv(group: Sequence[int], counts: Sequence[Sequence[int]]) -> Collective:
    """`counts[i][j]` chunks travel from group[i] to group[j] (Fig. 15, process group 1).

    Self-sends (i == j) need no transfer and are omitted.
    """
    _check_group(group)
    n = len(group)
    if len(counts) != n or any(len(row) != n for row in counts):
        raise ValueError(f"counts must be {n}x{n}")
    triples = []
    for i, src in enumerate(group):
        for k in range(max(counts[i], default=0)):
            triples.extend((src, [dst]) for j, dst in enumerate(group) if j != i and k < counts[i][j])
    return _from_triples(triples)


def all_to_all(group: Sequence[int], chunks_per_pair: int = 1) -> Collective:
    n = len(group)
    return all_to_allv(group, [[chunks_per_pair] * n for _ in range(n)])
