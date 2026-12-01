#!/usr/bin/env python3
"""Busy and idle time of a replay, computed from its ``nodes.csv`` and ``maintenance_batches.json``.

The span runs from the first arrival (0) to the end of the last node or maintenance batch. The system is busy
while a node (query or mutation) or a maintenance batch is running, and idle otherwise.

  python activity.py RUN_DIR            # writes <trace>/<strategy>/activity.json and RUN_DIR/activity.csv
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


def union(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(i for i in intervals if i[1] > i[0]):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def length(intervals: list[tuple[float, float]]) -> float:
    return sum(end - start for start, end in union(intervals))


def activity(replay_dir: Path) -> dict:
    """Return the busy and idle seconds of the replay stored in ``replay_dir`` (<run>/<trace>/<strategy>)."""
    with (replay_dir / "nodes.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    nodes = [(float(r["start_secs"]), float(r["finish_secs"])) for r in rows]
    queries = [n for n, r in zip(nodes, rows) if r["event_type"] == "query"]
    batches_path = replay_dir / "maintenance_batches.json"
    batches = [(b["start_stage_secs"], b["end_stage_secs"])
               for b in (json.loads(batches_path.read_text()) if batches_path.is_file() else [])]
    busy = union(nodes + batches)
    span = max((end for _, end in busy), default=0.0)
    gaps = [(a_end, b_start) for (_, a_end), (b_start, _) in zip([(0.0, 0.0)] + busy, busy) if b_start > a_end]
    node_busy, maintenance_busy, busy_secs = length(nodes), length(batches), length(busy)
    return {
        "span_secs": span,
        "busy_secs": busy_secs,
        "idle_secs": span - busy_secs,
        "busy_share": busy_secs / span if span else None,
        "node_busy_secs": node_busy,
        "query_busy_secs": length(queries),
        "mutation_busy_secs": node_busy - length(queries),
        "maintenance_busy_secs": maintenance_busy,
        "maintenance_only_secs": busy_secs - node_busy,          # maintenance running while no node is served
        "maintenance_during_node_secs": node_busy + maintenance_busy - busy_secs,
        "last_node_finish_secs": max((end for _, end in nodes), default=0.0),
        "last_maintenance_end_secs": max((end for _, end in batches), default=None),
        "idle_periods": len(gaps),
        "longest_idle_secs": max((end - start for start, end in gaps), default=0.0),
        "idle_intervals_secs": [[round(start, 3), round(end, 3)] for start, end in gaps],
    }


def main() -> None:
    run_dir = Path(sys.argv[1])
    lines = []
    for nodes_csv in sorted(run_dir.glob("*/*/nodes.csv")):
        replay = nodes_csv.parent
        result = activity(replay)
        (replay / "activity.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        lines.append({"trace": replay.parent.name, "strategy": replay.name,
                      **{k: (round(v, 3) if isinstance(v, float) else v)
                         for k, v in result.items() if k != "idle_intervals_secs"}})
    if lines:
        with (run_dir / "activity.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(lines[0]))
            writer.writeheader()
            writer.writerows(lines)
        for line in lines:
            print(f"{line['trace']} {line['strategy']:8} span {line['span_secs']:8.1f}s  busy {line['busy_secs']:7.1f}s "
                  f"({100 * line['busy_share']:4.1f}%)  idle {line['idle_secs']:8.1f}s  nodes {line['node_busy_secs']:7.1f}s  "
                  f"maintenance {line['maintenance_busy_secs']:6.1f}s (alone {line['maintenance_only_secs']:6.1f}s)")


if __name__ == "__main__":
    main()
