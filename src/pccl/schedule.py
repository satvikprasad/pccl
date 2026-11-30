"""Synthesized collective algorithms: timed chunk transfers, plus validation and composition."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace

from pccl.collective import Collective


@dataclass(frozen=True)
class Transfer:
    """Chunk `chunk` moves over link src->dst during TEN timesteps [start, end).

    `reduce` marks a transfer whose receiver reduces the incoming chunk into its own copy
    (Sec. 4.5) rather than storing it.
    """

    chunk: int
    src: int
    dst: int
    start: int
    end: int
    reduce: bool = False


@dataclass(frozen=True)
class Schedule:
    transfers: tuple[Transfer, ...]

    @property
    def makespan(self) -> int:
        return max((t.end for t in self.transfers), default=0)

    def reversed(self) -> Schedule:
        """Mirror every transfer in time and direction and turn it into a reduction (Sec. 4.5)."""
        span = self.makespan
        return Schedule(
            tuple(
                sorted(
                    (
                        Transfer(t.chunk, t.dst, t.src, span - t.end, span - t.start, reduce=True)
                        for t in self.transfers
                    ),
                    key=_order,
                )
            )
        )

    def then(self, other: Schedule) -> Schedule:
        """Run `other` after this schedule finishes."""
        offset = self.makespan
        shifted = (replace(t, start=t.start + offset, end=t.end + offset) for t in other.transfers)
        return Schedule(self.transfers + tuple(shifted))


def _order(t: Transfer) -> tuple[int, int, int, int]:
    return (t.start, t.chunk, t.src, t.dst)


class InvalidSchedule(Exception):
    pass


def validate(schedule: Schedule, collective: Collective, durations: Mapping[tuple[int, int], int]) -> None:
    """Check a non-reduction schedule against its collective and the link timing.

    - every transfer uses an existing link for exactly that link's duration;
    - a node only forwards a chunk it already holds;
    - no two transfers overlap in time on the same link (congestion freedom, Sec. 4.4);
    - every destination of every condition ends up holding its chunk.
    """
    sources = {c.chunk: c.src for c in collective}
    arrival: dict[tuple[int, int], int] = {(c.chunk, c.src): 0 for c in collective}
    busy: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)

    for t in sorted(schedule.transfers, key=_order):
        if t.reduce:
            raise InvalidSchedule(f"{t}: validate() checks non-reduction schedules only")
        if t.chunk not in sources:
            raise InvalidSchedule(f"{t}: unknown chunk")
        if (t.src, t.dst) not in durations:
            raise InvalidSchedule(f"{t}: no link {t.src}->{t.dst}")
        if t.end - t.start != durations[(t.src, t.dst)]:
            raise InvalidSchedule(f"{t}: duration differs from link duration {durations[(t.src, t.dst)]}")
        held_since = arrival.get((t.chunk, t.src))
        if held_since is None or held_since > t.start:
            raise InvalidSchedule(f"{t}: sender does not hold the chunk at t={t.start}")
        for start, end in busy[(t.src, t.dst)]:
            if start < t.end and t.start < end:
                raise InvalidSchedule(f"{t}: overlaps another transfer on the link during [{start}, {end})")
        busy[(t.src, t.dst)].append((t.start, t.end))
        key = (t.chunk, t.dst)
        arrival[key] = min(arrival.get(key, t.end), t.end)

    for c in collective:
        missing = [d for d in c.dests if (c.chunk, d) not in arrival]
        if missing:
            raise InvalidSchedule(f"chunk {c.chunk} never reaches {sorted(missing)}")
