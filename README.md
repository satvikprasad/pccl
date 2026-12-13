# pccl

An independent reimplementation of PCCL, a collective-communication algorithm synthesizer for arbitrary topologies and concurrent process groups, described in [arXiv:2606.07019](https://arxiv.org/abs/2606.07019). The synthesized schedules are evaluated with [ASTRA-sim](https://github.com/astra-sim/astra-sim).

> This project is not affiliated with the paper's authors. Results may differ from those reported in the paper; deviations are documented below.

![PCCL bandwidth over Direct for row process groups on k × k meshes, compared with the paper](docs/figures/fig16_chunks4.png)

The figure reproduces Fig. 16 of the paper with four chunks per pair; [METHODOLOGY.md](METHODOLOGY.md) covers the remaining figures.

## Status

Work in progress.

## Requirements

- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- CMake, protobuf, and Boost (to build ASTRA-sim)

## Setup

```bash
git clone --recurse-submodules <repo-url>
cd pccl
uv sync
```

Build ASTRA-sim's congestion-aware analytical backend, with pccl's patches applied:

```bash
PROTOBUF_FROM_SOURCE=True scripts/build_astra_sim.sh
```

The pinned analytical backend only models Ring, FullyConnected and Switch topologies.
`patches/astra-network-analytical/0001-custom-topology.patch` adds a `Custom` topology: an
arbitrary directed graph with per-link bandwidth and latency and optional explicit routes,
in the same file format as upstream ASTRA-sim's `Custom` topology. `src/pccl/emit/network.py`
writes these files from a `pccl` topology. The script applies the patch idempotently.

### Chakra bindings

The Chakra execution-trace bindings (`src/pccl/proto/et_def_pb2.py`) are generated from the pinned submodule and committed, so no Chakra install is needed. To regenerate after updating ASTRA-sim:

```bash
protoc --proto_path=third_party/astra-sim/extern/graph_frontend/chakra/schema/protobuf \
       --python_out=src/pccl/proto et_def.proto
```

The generated code requires a protobuf runtime matching the `protoc` version used (currently 33.x, i.e. `protobuf>=6.33,<7`).

## Layout

```
src/pccl/       synthesizer: topology, collectives, routing, schedule, emitters
src/pccl/emit/  ASTRA-sim input emitters (network config, ...)
src/pccl/proto/ generated Chakra ET protobuf bindings
patches/        patches to the pinned ASTRA-sim submodules
scripts/        build helpers
config/         topology and experiment definitions
experiments/    scripts that reproduce individual figures
tests/          schedule validation tests
third_party/    ASTRA-sim (pinned submodule)
```

## Interpretation of the paper

Where the pseudocode is ambiguous, behaviour is pinned to the paper's worked examples,
which `tests/test_paper_examples.py` reproduces exactly (Figs. 6, 7 and 15):

- Algorithm 1's `NextAvailableTime` returns `time` as printed; the prose (and this code) returns the earliest available `t`.
- Algorithm 2 advances `t` once per BFS level (Fig. 6), and a node forwards only after the chunk arrives (Sec. 4.6).
- Within a level, visited nodes are scanned in ascending node id. Insertion order contradicts Fig. 15.
- Conditions of equal distance keep their input order (stable sort). Builders order conditions as in Fig. 15's table.
- The TEN has no fixed horizon: every link is available at every timestep unless occupied.

## Simulation methodology

A schedule runs as an ASTRA-sim *custom collective*: every NPU's workload is one All-to-All
node, implemented by a per-rank Chakra trace of SEND/RECV nodes (`src/pccl/emit/chakra.py`).
ASTRA-sim's workload layer allows one in-flight send per NPU, which would serialise every
algorithm; custom collectives issue all ready operations at once. A relay forwards a chunk
as soon as it has received it; synthesized timesteps are not otherwise enforced. Ready
operations are issued in schedule order (`patches/astra-sim/0001-...`), so sends that
become ready together queue on a link in the synthesized order.

Every NPU runs the collective, so NPUs outside the process groups can relay. Direct sends
each message end to end over dimension-order (XY) routes.

## Settings the paper does not state

- Links: 100 GB/s, 500 ns, homogeneous (2D Mesh, 3D grid).
- "3D Hypercube" is read as a k x k x k grid without wraparound (512 = 8^3, 1000 = 10^3).
- Direct uses dimension-order routing.
- All-to-All buffers are 128 MiB per NPU (Fig. 19's size; Fig. 16 states none), counting the
  NPU's own share as Fig. 12 does.
- One chunk per (source, destination) pair by default; `--chunks-per-pair` changes it for both
  PCCL and Direct.
- Process groups in Figs. 16/19 are whole rows, one per equal band of rows (its middle row).
  This matches Fig. 17 (rows 1 and 4 of a 6x6 Mesh); other sizes are inferred.

## Deviations from the paper

- TE-CCL is not run (it needs Gurobi); Figs. 11 and 14 omit it.

## Reproduction notes

- Figs. 16 and 19 cannot share one setting: Fig. 16's 8x8 point (3 row groups of 8) is the same
  experiment as Fig. 19's 3-group point, yet the paper reports 2.59x and 1.85x.
- Speedups depend strongly on chunk granularity under store-and-forward; see
  `results/fig16` and `results/fig19` for one and four chunks per pair.
