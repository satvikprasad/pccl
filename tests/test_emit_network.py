import pytest
import yaml

from pccl.emit.network import network_config, write_network_config
from pccl.topologies import mesh_2d
from pccl.topology import Link, Topology


def test_mesh_round_trips_through_yaml(tmp_path):
    topology = mesh_2d(2, 2, alpha_ns=500, bw_bytes_per_ns=50.0)
    path = tmp_path / "network.yml"
    write_network_config(path, topology, routes={(0, 3): [0, 1, 3]})

    config = yaml.safe_load(path.read_text())
    assert config["topology"] == ["Custom"]
    assert config["npus_count"] == [4] and config["num_devices"] == [4]
    links = {(s, d) for s, dests in config["bandwidth"].items() for d in dests}
    assert links == set(topology.links)
    assert config["bandwidth"][0][1] == 50.0 and config["latency"][0][1] == 500.0
    assert config["routes"] == {0: {3: [0, 1, 3]}}


def test_switches_must_follow_npus():
    links = [Link(0, 1, 0, 1.0), Link(1, 0, 0, 1.0), Link(1, 2, 0, 1.0), Link(2, 1, 0, 1.0)]
    with pytest.raises(ValueError, match="switches numbered after"):
        network_config(Topology.from_links(3, links, switches=frozenset({1})))


def test_route_must_follow_links():
    topology = mesh_2d(2, 2, alpha_ns=0, bw_bytes_per_ns=1.0)
    with pytest.raises(ValueError, match="missing links"):
        network_config(topology, routes={(0, 3): [0, 3]})
