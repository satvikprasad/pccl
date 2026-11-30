"""Shared setup for the paper's All-to-All experiments: PCCL vs Direct on the same network."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pccl.baselines import direct
from pccl.collective import all_to_all, concurrent
from pccl.routing import dimension_order_routes
from pccl.simulate import simulate
from pccl.synthesizer import synthesize
from pccl.ten import TimeExpandedNetwork
from pccl.topologies import grid

# Link parameters (not stated in the paper; chosen with the user).
LINK_ALPHA_NS = 500
LINK_BW_BYTES_PER_NS = 100.0  # 100 GB/s

MIB = 1 << 20


def banded_rows(rows: int, groups: int) -> list[int]:
    """Rows holding `groups` row-shaped process groups: split the rows into equal bands and
    take the middle row of each.

    Inferred from Fig. 17 (a 6x6 Mesh with groups on rows 1 and 4); the paper does not state
    the placement for other sizes.
    """
    if not 1 <= groups <= rows:
        raise ValueError(f"cannot place {groups} row groups on {rows} rows")
    return [int((i + 0.5) * rows / groups) for i in range(groups)]


def row_groups(rows: int, cols: int, groups: int) -> list[list[int]]:
    return [[r * cols + c for c in range(cols)] for r in banded_rows(rows, groups)]


@dataclass(frozen=True)
class Comparison:
    pccl_ns: int
    direct_ns: int

    @property
    def speedup(self) -> float:
        """PCCL's All-to-All bandwidth normalised to Direct's (= Direct time / PCCL time)."""
        return self.direct_ns / self.pccl_ns


def compare_all_to_all(
    workdir: Path,
    shape: Sequence[int],
    groups: Sequence[Sequence[int]],
    buffer_bytes: int,
    chunks_per_pair: int = 1,
) -> Comparison:
    """Run concurrent All-to-Alls, one per group, with PCCL and with Direct.

    `buffer_bytes` is each NPU's All-to-All buffer (as in Fig. 12, it includes the NPU's own
    share). Each (source, destination) pair's data is split into `chunks_per_pair` chunks, for
    both algorithms, so a chunk is buffer / (group size * chunks_per_pair).
    """
    sizes = {len(g) for g in groups}
    if len(sizes) != 1:
        raise ValueError("groups must have equal size so chunks have one size")
    chunk_bytes = buffer_bytes // (sizes.pop() * chunks_per_pair)

    topology = grid(shape, LINK_ALPHA_NS, LINK_BW_BYTES_PER_NS)
    collective = concurrent(*(all_to_all(list(g), chunks_per_pair) for g in groups))

    pccl_schedule = synthesize(TimeExpandedNetwork(topology), collective)
    pccl = simulate(workdir / "pccl", topology, collective, pccl_schedule, chunk_bytes)

    routes = dimension_order_routes(((c.src, d) for c in collective for d in c.dests), shape)
    baseline = simulate(workdir / "direct", topology, collective, direct(collective), chunk_bytes, routes)
    return Comparison(pccl.collective_time_ns, baseline.collective_time_ns)
