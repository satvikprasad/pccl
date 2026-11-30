"""Synthesized schedules must be valid for arbitrary groups, topologies and link durations."""

import random

import pytest

from pccl.collective import all_gather, all_to_all, broadcast, concurrent
from pccl.schedule import validate
from pccl.synthesizer import synthesize
from pccl.ten import TimeExpandedNetwork
from pccl.topologies import mesh_2d
from pccl.topology import Link, Topology


def _random_strongly_connected(n: int, extra: int, rng: random.Random) -> Topology:
    order = list(range(n))
    rng.shuffle(order)
    edges = {(order[i], order[(i + 1) % n]) for i in range(n)}  # a ring keeps it strongly connected
    target = min(n + extra, n * (n - 1))
    while len(edges) < target:
        s, d = rng.sample(range(n), 2)
        edges.add((s, d))
    return Topology.from_links(n, [Link(s, d, alpha_ns=0, bw_bytes_per_ns=1.0) for s, d in edges])


@pytest.mark.parametrize("seed", range(20))
def test_random_asymmetric_heterogeneous_topologies(seed):
    rng = random.Random(seed)
    topology = _random_strongly_connected(rng.randint(3, 12), rng.randint(0, 20), rng)
    durations = {key: rng.randint(1, 4) for key in topology.links}
    npus = topology.npus
    g1 = rng.sample(npus, rng.randint(2, len(npus)))
    g2 = rng.sample(npus, rng.randint(2, len(npus)))
    collective = concurrent(all_to_all(g1, chunks_per_pair=2), all_gather(g2), broadcast(g2[0], g1))

    schedule = synthesize(TimeExpandedNetwork(topology, durations), collective)
    validate(schedule, collective, durations)


def test_all_to_all_on_8x8_mesh_is_valid():
    topology = mesh_2d(8, 8, alpha_ns=0, bw_bytes_per_ns=1.0)
    collective = all_to_all(list(range(64)))
    schedule = synthesize(TimeExpandedNetwork(topology), collective)
    validate(schedule, collective, {key: 1 for key in topology.links})


def test_process_group_uses_links_outside_the_group():
    topology = mesh_2d(3, 3, alpha_ns=0, bw_bytes_per_ns=1.0)
    schedule = synthesize(TimeExpandedNetwork(topology), all_to_all([0, 1, 2], chunks_per_pair=4))
    assert {t.src for t in schedule.transfers} - {0, 1, 2}


def test_reduce_scatter_is_time_mirrored_all_gather():
    topology = mesh_2d(2, 3, alpha_ns=0, bw_bytes_per_ns=1.0)
    all_gather_schedule = synthesize(TimeExpandedNetwork(topology), all_gather(list(range(6))))
    reduce_scatter = all_gather_schedule.reversed()

    assert reduce_scatter.makespan == all_gather_schedule.makespan
    assert all(t.reduce for t in reduce_scatter.transfers)
    mirrored = {(t.chunk, t.dst, t.src, all_gather_schedule.makespan - t.end) for t in all_gather_schedule.transfers}
    assert {(t.chunk, t.src, t.dst, t.start) for t in reduce_scatter.transfers} == mirrored

    all_reduce = reduce_scatter.then(all_gather_schedule)
    assert all_reduce.makespan == 2 * all_gather_schedule.makespan
