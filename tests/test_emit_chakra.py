from pccl.collective import all_gather
from pccl.emit.chakra import rank_programs
from pccl.proto import et_def_pb2 as et
from pccl.schedule import Schedule, Transfer


def _attrs(node: et.Node) -> dict:
    return {a.name: a.int64_val for a in node.attr if a.name.startswith("comm_")}


def test_relay_forwards_only_after_receiving():
    # chunk 0 from NPU 0 reaches NPU 2 through relay NPU 1, and NPU 1 also keeps it.
    collective = all_gather([0, 1, 2])[:1]
    schedule = Schedule((Transfer(0, 0, 1, 0, 1), Transfer(0, 1, 2, 1, 2)))
    programs = rank_programs(schedule, {0: 0}, chunk_bytes=4096, num_npus=3)

    assert [(n.type, list(n.data_deps)) for n in programs[0]] == [(et.COMM_SEND_NODE, [])]
    recv, send = programs[1]
    assert (recv.type, send.type) == (et.COMM_RECV_NODE, et.COMM_SEND_NODE)
    assert list(send.data_deps) == [recv.id]
    assert _attrs(send) == {"comm_src": 1, "comm_dst": 2, "comm_size": 4096, "comm_tag": 0}
    assert [n.type for n in programs[2]] == [et.COMM_RECV_NODE]
    assert collective[0].dests == frozenset({0, 1, 2})


def test_sends_are_numbered_in_schedule_order():
    schedule = Schedule((Transfer(1, 0, 1, 3, 4), Transfer(0, 0, 1, 0, 1)))
    sends = rank_programs(schedule, {0: 0, 1: 0}, chunk_bytes=1, num_npus=2)[0]
    assert [_attrs(n)["comm_tag"] for n in sorted(sends, key=lambda n: n.id)] == [0, 1]
