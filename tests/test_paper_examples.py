"""The synthesizer must reproduce the paper's worked examples exactly (Figs. 6, 7, 15)."""

from collections import Counter

import pytest

from pccl.collective import Collective, Condition, all_gather, all_to_allv, concurrent
from pccl.schedule import Schedule, validate
from pccl.synthesizer import bfs, chunk_transfers, synthesize
from pccl.ten import TimeExpandedNetwork
from pccl.topologies import mesh_2d
from pccl.topology import Link, Topology

# Fig. 6(a): 5-NPU asymmetric topology with 8 unidirectional links. Node 0 is unused so
# that ids match the figure.
FIG6_LINKS = [(1, 2), (1, 3), (2, 3), (2, 4), (3, 4), (3, 5), (4, 5), (5, 1)]


@pytest.fixture
def fig6_ten() -> TimeExpandedNetwork:
    topology = Topology.from_links(6, [Link(s, d, alpha_ns=0, bw_bytes_per_ns=1.0) for s, d in FIG6_LINKS])
    return TimeExpandedNetwork(topology)


def test_fig6_bfs_history(fig6_ten):
    paths = bfs(fig6_ten, Condition(chunk=2, src=2, dests=frozenset({1, 2, 3})))
    assert paths == {
        1: [(0, 3), (1, 5), (2, 1)],
        2: [],
        3: [(0, 3)],
        4: [(0, 4)],
        5: [(0, 3), (1, 5)],
    }


def test_fig6_filtered_path_keeps_relay_and_drops_dead_branch(fig6_ten):
    condition = Condition(chunk=2, src=2, dests=frozenset({1, 2, 3}))
    transfers = chunk_transfers(fig6_ten, condition, bfs(fig6_ten, condition))
    assert [(t.src, t.dst, t.start) for t in transfers] == [(2, 3, 0), (3, 5, 1), (5, 1, 2)]


def test_fig7_process_group_all_gather(fig6_ten):
    # Chunk ids 0, 1, 2 are the figure's chunks 1, 2, 3 (sources 1, 2, 3).
    collective = all_gather([1, 2, 3])
    schedule = synthesize(fig6_ten, collective)

    per_chunk = {
        c.src: sorted((t.start, t.src, t.dst) for t in schedule.transfers if t.chunk == c.chunk) for c in collective
    }
    assert per_chunk == {
        2: [(0, 2, 3), (1, 3, 5), (2, 5, 1)],  # Fig. 7(a)
        3: [(0, 3, 5), (1, 5, 1), (2, 1, 2)],  # Fig. 7(c): 4 is visited but filtered out
        1: [(0, 1, 2), (0, 1, 3)],  # Fig. 7(e)
    }
    validate(schedule, collective, {key: 1 for key in FIG6_LINKS})


def _fig15_collective() -> Collective:
    group1 = all_to_allv([0, 1, 2], [[0, 2, 2], [0, 0, 2], [2, 0, 0]])
    group2 = all_gather([6, 7, 8], chunks_per_npu=2)
    return concurrent(group1, group2)


def test_fig15_condition_table():
    table = [(c.chunk, c.src, sorted(c.dests)) for c in _fig15_collective()]
    assert table == [
        (0, 0, [1]), (1, 0, [2]), (2, 0, [1]), (3, 0, [2]),
        (4, 1, [2]), (5, 1, [2]), (6, 2, [0]), (7, 2, [0]),
        (8, 6, [6, 7, 8]), (9, 6, [6, 7, 8]), (10, 7, [6, 7, 8]),
        (11, 7, [6, 7, 8]), (12, 8, [6, 7, 8]), (13, 8, [6, 7, 8]),
    ]  # fmt: skip


# Fig. 15, transcribed as {chunk: {(t, src, dst)}}. The figure also draws an unlabelled
# 1->0 arrow at t=0; no chunk can be on it (chunk 6 reaches NPU 1 only at t=1).
FIG15_SCHEDULE = {
    0: {(0, 0, 3), (1, 3, 4), (2, 4, 1)},
    1: {(0, 0, 1), (1, 1, 2)},
    2: {(2, 0, 1)},
    3: {(1, 0, 1), (2, 1, 2)},
    4: {(0, 1, 2)},
    5: {(0, 1, 4), (1, 4, 5), (2, 5, 2)},
    6: {(0, 2, 1), (1, 1, 0)},
    7: {(1, 2, 1), (2, 1, 0)},
    8: {(0, 6, 7), (1, 7, 8)},
    9: {(1, 6, 7), (2, 7, 8)},
    10: {(0, 7, 6), (0, 7, 8)},
    11: {(0, 7, 4), (1, 4, 3), (2, 3, 6), (2, 4, 5), (3, 5, 8)},
    12: {(0, 8, 7), (1, 7, 6)},
    13: {(1, 8, 7), (2, 7, 6)},
}


def _routes_by_condition(collective: Collective, routes: dict[int, set]) -> Counter:
    """Chunks with identical conditions are interchangeable, so compare routes per condition."""
    by_chunk = {c.chunk: c for c in collective}
    return Counter((by_chunk[k].src, by_chunk[k].dests, frozenset(v)) for k, v in routes.items())


def test_fig15_two_process_groups_on_3x3_mesh():
    topology = mesh_2d(3, 3, alpha_ns=0, bw_bytes_per_ns=1.0)
    collective = _fig15_collective()
    schedule = synthesize(TimeExpandedNetwork(topology), collective)

    validate(schedule, collective, {key: 1 for key in topology.links})
    assert _routes_by_condition(collective, _routes(schedule)) == _routes_by_condition(collective, FIG15_SCHEDULE)
    assert schedule.makespan == 4


def _routes(schedule: Schedule) -> dict[int, set]:
    routes: dict[int, set] = {}
    for t in schedule.transfers:
        routes.setdefault(t.chunk, set()).add((t.start, t.src, t.dst))
    return routes
