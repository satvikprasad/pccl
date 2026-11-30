"""End-to-end runs through ASTRA-sim (skipped until scripts/build_astra_sim.sh has been run)."""

import pytest

from pccl.baselines import direct
from pccl.collective import all_to_all
from pccl.routing import dimension_order_routes
from pccl.simulate import ASTRA_SIM_BINARY, simulate
from pccl.synthesizer import synthesize
from pccl.ten import TimeExpandedNetwork
from pccl.topologies import grid

pytestmark = pytest.mark.skipif(not ASTRA_SIM_BINARY.exists(), reason="ASTRA-sim not built")

MIB = 1 << 20
# 500 ns + 1 MiB / (100 B/ns), truncated to whole ns by the analytical backend.
HOP_NS = 10_985


def _pccl(tmp_path, topology, collective):
    schedule = synthesize(TimeExpandedNetwork(topology), collective)
    return simulate(tmp_path, topology, collective, schedule, MIB)


def test_single_hop_matches_alpha_beta(tmp_path):
    result = _pccl(tmp_path, grid((1, 2), 500, 100.0), all_to_all([0, 1]))
    assert result.finish_ns == {0: HOP_NS, 1: HOP_NS}


def test_relay_is_store_and_forward(tmp_path):
    result = _pccl(tmp_path, grid((1, 3), 500, 100.0), all_to_all([0, 2]))
    assert result.collective_time_ns == 2 * HOP_NS


def test_process_group_beats_direct_by_using_links_outside_it(tmp_path):
    shape = (3, 3)
    topology = grid(shape, 500, 100.0)
    collective = all_to_all([0, 1, 2])
    routes = dimension_order_routes(((c.src, d) for c in collective for d in c.dests), shape)

    pccl_ns = _pccl(tmp_path / "pccl", topology, collective).collective_time_ns
    direct_ns = simulate(tmp_path / "direct", topology, collective, direct(collective), MIB, routes).collective_time_ns
    assert pccl_ns == 2 * HOP_NS
    assert direct_ns > pccl_ns
