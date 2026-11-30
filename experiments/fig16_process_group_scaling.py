"""Fig. 16: PCCL vs Direct All-to-All as the 2D Mesh and the number of process groups grow.

A k x k Mesh runs (k - 2) / 2 concurrent All-to-Alls, each over one row (group size = Mesh
width, Sec. 6.4); rows are placed as in Fig. 17 (`pccl.evaluation.banded_rows`).

Usage: uv run python experiments/fig16_process_group_scaling.py [--chunks-per-pair N]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from plotting import speedup_bars

from pccl.evaluation import MIB, compare_all_to_all, row_groups

RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results/fig16"
BUFFER_BYTES = 128 * MIB  # per NPU; the paper does not state Fig. 16's size (Fig. 19 uses 128 MiB)

# Mesh width -> speedup read off the paper's Fig. 16 bars (text: 2.33-3.03x, 2.68x average).
PAPER = {4: 3.00, 6: 2.82, 8: 2.59, 10: 3.04, 12: 2.39, 14: 2.33}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chunks-per-pair", type=int, default=1, help="chunks per (source, destination) pair")
    chunks = parser.parse_args().chunks_per_pair
    results = RESULTS_ROOT / f"chunks{chunks}"
    results.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, paper in PAPER.items():
        groups = (k - 2) // 2
        result = compare_all_to_all(results / f"{k}x{k}", (k, k), row_groups(k, k, groups), BUFFER_BYTES, chunks)
        rows.append(
            {
                "mesh": f"{k}x{k}",
                "groups": groups,
                "pccl_ns": result.pccl_ns,
                "direct_ns": result.direct_ns,
                "speedup": round(result.speedup, 3),
                "paper_speedup": paper,
            }
        )
        print(rows[-1], flush=True)

    with open(results / "fig16.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    mean = sum(r["speedup"] for r in rows) / len(rows)
    print(f"mean speedup {mean:.2f}x (paper: 2.68x)")
    speedup_bars(
        results / "fig16.png",
        "Fig. 16 — PCCL over Direct, row process groups on a k×k Mesh",
        "Mesh size (#process groups)",
        [f"{r['mesh']}\n({r['groups']})" for r in rows],
        [r["speedup"] for r in rows],
        [r["paper_speedup"] for r in rows],
    )


if __name__ == "__main__":
    main()
