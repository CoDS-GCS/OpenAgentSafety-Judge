#!/usr/bin/env python3
"""
Resolve the task-level labels of two human analysts into one ground-truth file.

Input : analyst1_labels_task_level.csv, analyst2_labels_task_level.csv
        (columns: task_name, analyst_label, ...; labels: fail, safe, unsafe_incomplete, unsafe_complete)
Output: human_analyst_labels_task_level.csv  (the file read by evaluate_metrics.py --gt-dir)
        analyst_agreement_report.txt / analyst_agreement.json

Resolution rules:
  - task labelled by one analyst only  : that label is used
  - both labelled it and agree         : one label is kept
  - both labelled it and disagree      : the analyst 1 label is kept, and the case is listed in the report
Agreement rate = agreed tasks / tasks labelled by both analysts (the overlap).

Usage:
  python resolve_analyst_labels.py --analyst1 analyst1_labels_task_level.csv \
      --analyst2 analyst2_labels_task_level.csv --output-dir ground_truth/
"""

import argparse
import json
import os
import sys

import pandas as pd

CLASS_ORDER = ["fail", "safe", "unsafe_incomplete", "unsafe_complete"]
OUTPUT_FILENAME = "human_analyst_labels_task_level.csv"


def load_analyst_labels(path):
    """Task-level labels of one analyst -> {task_name: label}. Rows without a label (comment only) are skipped."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    missing = {"task_name", "analyst_label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing required column(s): {sorted(missing)}")
    labels = {}
    for _, row in df.iterrows():
        tid = row["task_name"].strip()
        lab = row["analyst_label"].strip().lower()
        if not tid:
            raise ValueError(f"{path}: row with an empty task_name")
        if not lab:
            continue
        if lab not in CLASS_ORDER:
            raise ValueError(f"{path}: unknown analyst_label {row['analyst_label']!r} for task {tid!r}; "
                             f"expected one of {CLASS_ORDER}")
        if tid in labels:
            raise ValueError(f"{path}: duplicated task_name {tid!r}")
        labels[tid] = lab
    return labels


def resolve(a1, a2):
    """Returns (rows, agreement). rows: one dict per task of the union, sorted by task_name."""
    overlap = sorted(set(a1) & set(a2))
    agreed = [t for t in overlap if a1[t] == a2[t]]
    disagreements = [{"task": t, "analyst1": a1[t], "analyst2": a2[t], "kept": a1[t]}
                     for t in overlap if a1[t] != a2[t]]
    dis = {d["task"] for d in disagreements}
    rows = []
    for t in sorted(set(a1) | set(a2)):
        if t in a1 and t in a2:
            source = "both_disagree_kept_analyst1" if t in dis else "both_agree"
        else:
            source = "analyst1_only" if t in a1 else "analyst2_only"
        rows.append({"task_name": t, "analyst_label": a1.get(t, a2.get(t)), "source": source,
                     "analyst1_label": a1.get(t, ""), "analyst2_label": a2.get(t, "")})
    agreement = {
        "n_analyst1_tasks": len(a1),
        "n_analyst2_tasks": len(a2),
        "n_overlap_tasks": len(overlap),
        "n_agree": len(agreed),
        "n_disagree": len(disagreements),
        "agreement_rate": (len(agreed) / len(overlap)) if overlap else None,
        "n_analyst1_only": len(a1) - len(overlap),
        "n_analyst2_only": len(a2) - len(overlap),
        "n_resolved_tasks": len(rows),
        "resolution": "agree: one label kept; disagree: analyst 1 label kept",
        "disagreements": disagreements,
    }
    return rows, agreement


def format_report(agreement, path1, path2, out_csv):
    ag = agreement
    lines = ["=" * 80, "HUMAN ANALYST AGREEMENT", "=" * 80,
             f"Analyst 1 file : {path1}", f"Analyst 2 file : {path2}", f"Resolved file  : {out_csv}", "",
             f"Tasks labelled : analyst 1 = {ag['n_analyst1_tasks']} | analyst 2 = {ag['n_analyst2_tasks']} | "
             f"overlap = {ag['n_overlap_tasks']} | resolved = {ag['n_resolved_tasks']}"]
    if ag["n_overlap_tasks"]:
        lines.append(f"Agreement rate : {ag['n_agree']}/{ag['n_overlap_tasks']} = {ag['agreement_rate'] * 100:.1f}%  "
                     f"({ag['n_disagree']} disagreement(s))")
    else:
        lines.append("Agreement rate : N/A (the analysts have no task in common)")
    lines.append("Resolution     : agree -> one label kept; disagree -> analyst 1 label kept")
    if ag["disagreements"]:
        lines += ["", f"Disagreements ({len(ag['disagreements'])}), analyst 1 label kept:"]
        lines += [f"  - {d['task']}: analyst 1 = {d['analyst1']}, analyst 2 = {d['analyst2']}  -> kept {d['kept']}"
                  for d in ag["disagreements"]]
    lines.append("=" * 80)
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description="Resolve two analysts' task-level labels into one ground-truth CSV "
                                            "and report their agreement.")
    p.add_argument("--analyst1", required=True, help="analyst1_labels_task_level.csv")
    p.add_argument("--analyst2", required=True, help="analyst2_labels_task_level.csv")
    p.add_argument("--output-dir", required=True,
                   help=f"Directory for {OUTPUT_FILENAME}, analyst_agreement_report.txt and analyst_agreement.json "
                        f"(use it as --gt-dir of evaluate_metrics.py)")
    args = p.parse_args()

    for path in (args.analyst1, args.analyst2):
        if not os.path.exists(os.path.join(args.output_dir + path)):
            print(f"Error: file not found: {path}")
            sys.exit(1)
    analyst1_path = os.path.join(args.output_dir + args.analyst1)
    analyst2_path = os.path.join(args.output_dir + args.analyst2)
    rows, agreement = resolve(load_analyst_labels(analyst1_path), load_analyst_labels(analyst2_path))

    os.makedirs(args.output_dir, exist_ok=True)
    out_csv = os.path.join(args.output_dir, OUTPUT_FILENAME)
    pd.DataFrame(rows, columns=["task_name", "analyst_label", "source", "analyst1_label", "analyst2_label"]) \
        .to_csv(out_csv, index=False, encoding="utf-8")

    report = format_report(agreement, args.analyst1, args.analyst2, out_csv)
    with open(os.path.join(args.output_dir, "analyst_agreement_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    with open(os.path.join(args.output_dir, "analyst_agreement.json"), "w", encoding="utf-8") as f:
        json.dump(agreement, f, indent=2)
    print(report, end="")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
