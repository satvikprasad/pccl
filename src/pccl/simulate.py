"""Run a schedule through ASTRA-sim's congestion-aware analytical backend."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from pccl.collective import Collective
from pccl.emit.chakra import write_collective_workload, write_custom_collective
from pccl.emit.network import Routes, write_network_config
from pccl.proto import et_def_pb2 as et
from pccl.schedule import Schedule
from pccl.topology import Topology

ASTRA_SIM_BINARY = (
    Path(__file__).resolve().parents[2]
    / "third_party/astra-sim/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware"
)

_FINISHED = re.compile(r"sys\[(\d+)\] finished, (\d+) cycles")


@dataclass(frozen=True)
class SimulationResult:
    finish_ns: Mapping[int, int]  # per NPU; the analytical backend's cycle is 1 ns

    @property
    def collective_time_ns(self) -> int:
        return max(self.finish_ns.values())


def simulate(
    workdir: Path,
    topology: Topology,
    collective: Collective,
    schedule: Schedule,
    chunk_bytes: int,
    routes: Routes | None = None,
    binary: Path = ASTRA_SIM_BINARY,
) -> SimulationResult:
    """Simulate `schedule` moving `chunk_bytes` per chunk, as one All-to-All on every NPU.

    Every NPU runs the collective so relays outside the process groups can forward chunks; an
    NPU with no transfers finishes immediately. `routes` is needed for transfers between NPUs
    that are not directly linked (e.g. the Direct baseline).
    """
    workdir.mkdir(parents=True, exist_ok=True)
    num_npus = len(topology.npus)
    origins = {c.chunk: c.src for c in collective}
    bytes_per_npu = chunk_bytes * max(sum(1 for c in collective if c.src == n) for n in range(num_npus))

    network = workdir / "network.yml"
    write_network_config(network, topology, routes)
    (workdir / "algorithm").mkdir(exist_ok=True)
    write_custom_collective(workdir / "algorithm/all_to_all", schedule, origins, chunk_bytes, num_npus)
    (workdir / "workload").mkdir(exist_ok=True)
    write_collective_workload(workdir / "workload/all_to_all", et.ALL_TO_ALL, bytes_per_npu, num_npus)
    system = workdir / "system.json"
    system.write_text(
        json.dumps(
            {
                "scheduling-policy": "FIFO",
                "preferred-dataset-splits": 1,
                "all-to-all-implementation-custom": [str(workdir / "algorithm/all_to_all")],
                "local-mem-bw": 50,
            },
            indent=2,
        )
    )
    memory = workdir / "remote_memory.json"
    memory.write_text(json.dumps({"memory-type": "NO_MEMORY_EXPANSION"}))

    proc = subprocess.run(
        [
            str(binary),
            f"--workload-configuration={workdir / 'workload/all_to_all'}",
            f"--system-configuration={system}",
            f"--remote-memory-configuration={memory}",
            f"--network-configuration={network}",
        ],
        check=False,  # failures are reported below with the log path
        cwd=workdir,
        capture_output=True,
        text=True,
    )
    (workdir / "astra_sim.log").write_text(proc.stdout + proc.stderr)
    finish = {int(npu): int(ns) for npu, ns in _FINISHED.findall(proc.stdout)}
    if proc.returncode != 0 or len(finish) != num_npus:
        raise RuntimeError(
            f"ASTRA-sim failed (exit {proc.returncode}, {len(finish)}/{num_npus} NPUs finished); "
            f"see {workdir / 'astra_sim.log'}"
        )
    return SimulationResult(finish)
