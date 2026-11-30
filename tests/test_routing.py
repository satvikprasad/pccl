from itertools import pairwise

from pccl.routing import dimension_order_route
from pccl.topologies import grid


def test_xy_routing_on_2d_mesh():
    # 3x3 mesh, row-major: X (column) is corrected before Y (row).
    assert dimension_order_route(0, 8, (3, 3)) == [0, 1, 2, 5, 8]
    assert dimension_order_route(8, 0, (3, 3)) == [8, 7, 6, 3, 0]


def test_routes_follow_links_on_3d_grid():
    shape = (3, 4, 2)
    topology = grid(shape, alpha_ns=0, bw_bytes_per_ns=1.0)
    for src in range(24):
        for dst in range(24):
            route = dimension_order_route(src, dst, shape)
            assert route[0] == src and route[-1] == dst
            assert all((a, b) in topology.links for a, b in pairwise(route))
            assert len(route) - 1 == topology.hop_distances(src)[dst]  # minimal
