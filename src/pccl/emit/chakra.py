"""Chakra execution traces for running a schedule as an ASTRA-sim custom collective.

ASTRA-sim's workload layer runs at most one send per NPU at a time, so a schedule is not
emitted as workload send/recv nodes. Instead each NPU's workload is a single collective
node, and the schedule is that collective's custom implementation: one trace per rank of
SEND/RECV nodes, run by ASTRA-sim's CustomAlgorithm, which issues every ready node at once.

Within a rank, nodes are numbered in schedule order (start time, then chunk). With
`patches/astra-sim/0001-...`, CustomAlgorithm issues ready nodes in that order, so sends that
become ready together queue on a link in the order the schedule lists them. A node that
forwards a chunk sends it only after receiving it; nothing else constrains timing.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import BinaryIO

from google.protobuf.message import Message

from pccl.proto import et_def_pb2 as et
from pccl.schedule import Schedule, Transfer

ET_VERSION = "0.0.4"


def _write_delimited(stream: BinaryIO, message: Message) -> None:
    """Varint length prefix + message, the framing Chakra's feeder reads."""
    payload = message.SerializeToString()
    size = len(payload)
    while True:
        byte = size & 0x7F
        size >>= 7
        if size:
            stream.write(bytes([byte | 0x80]))
        else:
            stream.write(bytes([byte]))
            break
    stream.write(payload)


def _int_attr(name: str, value: int) -> et.AttributeProto:
    return et.AttributeProto(name=name, int64_val=value)


def _comm_node(node_id: int, node_type: int, t: Transfer, size: int, deps: list[int]) -> et.Node:
    kind = "send" if node_type == et.COMM_SEND_NODE else "recv"
    node = et.Node(id=node_id, name=f"{kind}_chunk{t.chunk}_{t.src}to{t.dst}", type=node_type, data_deps=deps)
    node.attr.extend(
        [
            et.AttributeProto(name="is_cpu_op", bool_val=False),
            _int_attr("comm_src", t.src),
            _int_attr("comm_dst", t.dst),
            _int_attr("comm_size", size),
            _int_attr("comm_tag", t.chunk),  # (tag, src, dst) is unique: a chunk crosses a link once
        ]
    )
    return node


def rank_programs(
    schedule: Schedule, origins: Mapping[int, int], chunk_bytes: int, num_npus: int
) -> list[list[et.Node]]:
    """The SEND/RECV nodes each rank runs, with forwarding dependencies."""
    if any(t.reduce for t in schedule.transfers):
        raise NotImplementedError("reduction transfers are not emitted yet")
    programs: list[list[et.Node]] = [[] for _ in range(num_npus)]
    received: dict[tuple[int, int], int] = {}  # (rank, chunk) -> RECV node id
    seen_links: set[tuple[int, int, int]] = set()
    pending_sends: list[Transfer] = []

    ordered = sorted(schedule.transfers, key=lambda t: (t.start, t.chunk, t.src, t.dst))
    for t in ordered:
        if (t.chunk, t.src, t.dst) in seen_links:
            raise ValueError(f"chunk {t.chunk} crosses {t.src}->{t.dst} twice")
        seen_links.add((t.chunk, t.src, t.dst))
        if (t.dst, t.chunk) in received:
            raise ValueError(f"chunk {t.chunk} reaches NPU {t.dst} twice")
        program = programs[t.dst]
        received[(t.dst, t.chunk)] = len(program)
        program.append(_comm_node(len(program), et.COMM_RECV_NODE, t, chunk_bytes, deps=[]))
        pending_sends.append(t)

    # Sends are appended after all receives are known, still in schedule order per rank.
    for t in pending_sends:
        deps = []
        if t.src != origins[t.chunk]:
            if (t.src, t.chunk) not in received:
                raise ValueError(f"NPU {t.src} forwards chunk {t.chunk} it never receives")
            deps = [received[(t.src, t.chunk)]]
        program = programs[t.src]
        program.append(_comm_node(len(program), et.COMM_SEND_NODE, t, chunk_bytes, deps))
    return programs


def write_custom_collective(
    prefix: Path, schedule: Schedule, origins: Mapping[int, int], chunk_bytes: int, num_npus: int
) -> None:
    """Write `<prefix>.<rank>.et` for every rank.

    Chakra's feeder cannot load a trace without nodes, so a rank with no transfers gets one
    zero-duration compute node (ASTRA-sim runs it in 1 ns).
    """
    for rank, nodes in enumerate(rank_programs(schedule, origins, chunk_bytes, num_npus)):
        if not nodes:
            nodes = [et.Node(id=0, name="idle", type=et.COMP_NODE, duration_micros=0)]
        with open(f"{prefix}.{rank}.et", "wb") as stream:
            _write_delimited(stream, et.GlobalMetadata(version=ET_VERSION))
            for node in nodes:
                _write_delimited(stream, node)


def write_collective_workload(prefix: Path, comm_type: int, comm_bytes: int, num_npus: int) -> None:
    """Write `<prefix>.<rank>.et`: one collective node per rank, run by its custom implementation."""
    for rank in range(num_npus):
        with open(f"{prefix}.{rank}.et", "wb") as stream:
            _write_delimited(stream, et.GlobalMetadata(version=ET_VERSION))
            node = et.Node(id=0, name="collective", type=et.COMM_COLL_NODE)
            node.attr.extend(
                [
                    et.AttributeProto(name="is_cpu_op", bool_val=False),
                    _int_attr("comm_type", comm_type),
                    _int_attr("comm_size", comm_bytes),
                ]
            )
            _write_delimited(stream, node)
