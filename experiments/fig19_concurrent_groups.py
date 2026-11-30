"""Fig. 19: PCCL vs Direct as more 128 MiB All-to-All groups of size 8 share an 8x8 Mesh.

Each group is one row; rows are placed as in Fig. 17 (`pccl.evaluation.banded_rows`).

Usage: uv run python experiments/fig19_concurrent_groups.py [--chunks-per-pair N]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from plotting import speedup_bars

from pccl.evaluation import MIB, compare_all_to_all, row_groups

RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results/fig19"
BUFFER_BYTES = 128 * MIB  # per NPU (Sec. 6.4)
MESH = 8

# #groups -> speedup read off the paper's Fig. 19 bars (text: 3.05x with one group).
PAPER = {1: 3.05, 2: 2.17, 3: 1.85, 4: 1.68, 5: 1.48, 6: 1.30, 7: 1.15, 8: 1.00}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chunks-per-pair", type=int, default=1, help="chunks per (source, destination) pair")
    chunks = parser.parse_args().chunks_per_pair
    results = RESULTS_ROOT / f"chunks{chunks}"
    results.mkdir(parents=True, exist_ok=True)
    rows = []
    for groups, paper in PAPER.items():
        result = compare_all_to_all(
            results / f"{groups}groups", (MESH, MESH), row_groups(MESH, MESH, groups), BUFFER_BYTES, chunks
        )
        rows.append(
            {
                "groups": groups,
                "pccl_ns": result.pccl_ns,
                "direct_ns": result.direct_ns,
                "speedup": round(result.speedup, 3),
                "paper_speedup": paper,
            }
        )
        print(rows[-1], flush=True)

    with open(results / "fig19.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    speedup_bars(
        results / "fig19.png",
        "Fig. 19 — PCCL over Direct, 8-NPU row groups on an 8×8 Mesh",
        "#Process groups",
        [str(r["groups"]) for r in rows],
        [r["speedup"] for r in rows],
        [r["paper_speedup"] for r in rows],
    )


if __name__ == "__main__":
    main()
