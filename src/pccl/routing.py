"""Network routing for baseline traffic that is not routed hop by hop by the synthesizer."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from pccl.topologies import grid_coordinates, grid_node

Route = list[int]


def dimension_order_route(src: int, dst: int, shape: Sequence[int]) -> Route:
    """Dimension-order route on a `grid`: correct the last axis (X) first, then earlier axes.

    On a 2D Mesh this is XY routing.
    """
    coords = list(grid_coordinates(src, shape))
    target = grid_coordinates(dst, shape)
    route = [src]
    for axis in reversed(range(len(shape))):
        step = 1 if target[axis] > coords[axis] else -1
        while coords[axis] != target[axis]:
            coords[axis] += step
            route.append(grid_node(coords, shape))
    return route


def dimension_order_routes(pairs: Iterable[tuple[int, int]], shape: Sequence[int]) -> dict[tuple[int, int], Route]:
    return {(s, d): dimension_order_route(s, d, shape) for s, d in pairs if s != d}
