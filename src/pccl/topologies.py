"""Builders for the topologies used in the paper's evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from math import prod

from pccl.topology import Link, Topology


def grid_coordinates(node: int, shape: Sequence[int]) -> tuple[int, ...]:
    """Row-major coordinates of `node` in a grid of `shape` (last axis varies fastest)."""
    coords = []
    for extent in reversed(shape):
        node, c = divmod(node, extent)
        coords.append(c)
    return tuple(reversed(coords))


def grid_node(coords: Sequence[int], shape: Sequence[int]) -> int:
    node = 0
    for c, extent in zip(coords, shape, strict=True):
        node = node * extent + c
    return node


def grid(shape: Sequence[int], alpha_ns: int, bw_bytes_per_ns: float) -> Topology:
    """An N-dimensional mesh without wraparound, bidirectional links between axis neighbours.

    Nodes are numbered row-major, so `grid((rows, cols), ...)` numbers a 2D Mesh as in Fig. 15.
    """
    if not shape or any(extent < 1 for extent in shape):
        raise ValueError(f"invalid grid shape {tuple(shape)}")
    links = []
    for u in range(prod(shape)):
        coords = grid_coordinates(u, shape)
        for axis, extent in enumerate(shape):
            if coords[axis] + 1 < extent:
                neighbour = list(coords)
                neighbour[axis] += 1
                v = grid_node(neighbour, shape)
                links.append(Link(u, v, alpha_ns, bw_bytes_per_ns))
                links.append(Link(v, u, alpha_ns, bw_bytes_per_ns))
    return Topology.from_links(prod(shape), links)


def mesh_2d(rows: int, cols: int, alpha_ns: int, bw_bytes_per_ns: float) -> Topology:
    """A rows x cols 2D Mesh (Fig. 15)."""
    return grid((rows, cols), alpha_ns, bw_bytes_per_ns)
