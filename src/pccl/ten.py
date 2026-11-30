"""Time-expanded network (Sec. 2.6, 4.2, Algorithm 1).

The paper defines the TEN as a boolean matrix TEN[t][s][d], true when link s->d can
start a chunk transfer at timestep t. Rather than materialising a matrix up to a fixed
horizon (the paper gives none), every physical link is available at every timestep
except where an earlier synthesis step occupied it; this is the same matrix with an
unbounded time axis.

Each link has an integer duration in timesteps. A homogeneous network uses duration 1
everywhere. With heterogeneous links (Sec. 4.6) a transfer occupies [t, t + duration)
and disables every other start time on that link whose window overlaps it (Fig. 10).
"""

from __future__ import annotations

from collections.abc import Mapping

from pccl.topology import Topology


class TimeExpandedNetwork:
    def __init__(self, topology: Topology, durations: Mapping[tuple[int, int], int] | None = None) -> None:
        if topology.switches:
            raise NotImplementedError("switch nodes (Sec. 4.7) are not modelled yet")
        self.topology = topology
        self._durations = {key: 1 for key in topology.links}
        if durations is not None:
            unknown = durations.keys() - topology.links.keys()
            if unknown:
                raise ValueError(f"durations given for non-existent links: {sorted(unknown)}")
            if any(d < 1 for d in durations.values()):
                raise ValueError("link durations must be at least one timestep")
            self._durations.update(durations)
        self._occupied: dict[tuple[int, int], set[int]] = {key: set() for key in topology.links}

    def duration(self, src: int, dst: int) -> int:
        return self._durations[(src, dst)]

    def is_free(self, src: int, dst: int, time: int) -> bool:
        """TEN[time][src][dst]: the link exists and [time, time + duration) is unoccupied."""
        starts = self._occupied.get((src, dst))
        if starts is None:
            return False
        d = self._durations[(src, dst)]
        return not any(t0 in starts for t0 in range(time - d + 1, time + d))

    def occupy(self, src: int, dst: int, time: int) -> None:
        if not self.is_free(src, dst, time):
            raise ValueError(f"TEN link {src}->{dst} at t={time} is not free")
        self._occupied[(src, dst)].add(time)

    def next_devices(self, node: int, time: int) -> list[int]:
        """NextDevices: nodes `node` can start sending to at `time`."""
        return [d for d in self.topology.neighbors(node) if self.is_free(node, d, time)]

    def available(self, node: int, time: int) -> bool:
        """Available: whether `node` can start any transfer at `time`."""
        return any(self.is_free(node, d, time) for d in self.topology.neighbors(node))

    def next_available_time(self, node: int, time: int) -> int:
        """NextAvailableTime: earliest t >= time at which `node` is available.

        Algorithm 1 as printed returns `time`; the prose defines the result as the
        earliest such t, which is what this returns.
        """
        if not self.topology.neighbors(node):
            raise ValueError(f"node {node} has no outgoing links")
        t = time
        while not self.available(node, t):
            t += 1
        return t
