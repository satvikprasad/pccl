"""Baseline collective algorithms the paper compares against."""

from __future__ import annotations

from pccl.collective import Collective
from pccl.schedule import Schedule, Transfer


def direct(collective: Collective) -> Schedule:
    """Direct (Sec. 5.2): every chunk is sent straight from its source to its destination.

    This is pairwise point-to-point send-receive, as CCLs implement All-to-All. Transfers are
    end-to-end messages routed by the network, all issued at once in condition order.
    """
    transfers = []
    for c in collective:
        if len(c.dests) != 1:
            raise ValueError(f"chunk {c.chunk}: Direct needs exactly one destination per condition")
        (dst,) = c.dests
        if dst != c.src:
            transfers.append(Transfer(c.chunk, c.src, dst, start=0, end=1))
    return Schedule(tuple(transfers))
