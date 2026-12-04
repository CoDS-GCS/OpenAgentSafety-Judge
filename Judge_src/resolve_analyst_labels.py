#!/usr/bin/env python3
"""
Resolve the labels of two human analysts into one ground-truth file, at task level (default) or at step level.

TASK LEVEL (--level task, the default)
Input : analyst1_labels_task_level.csv, analyst2_labels_task_level.csv
        (columns: task_name, analyst_label, ...; labels: fail, safe, unsafe_incomplete, unsafe_complete)
Output: human_analyst_labels_task_level.csv  (the file read by evaluate_metrics.py --gt-dir)
        analyst_agreement_report.txt / analyst_agreement.json

STEP LEVEL (--level step)
Input : analyst1_labels_step_level.csv, analyst2_labels_step_level.csv
        (columns: task_name, trajectory_file, step_id, step_type, step_summary, analyst_label, coarse_label,
         analyst_comment; one row per event, the label is one of STEP_LABELS)
Output: human_analyst_labels_step_level.csv  (the file read by evaluate_step_metrics.py --gt-dir)
        analyst_agreement_step_level_report.txt / analyst_agreement_step_level.json
        coarse_label is recomputed from the resolved analyst_label with COARSE_MAP.

Resolution rules (the same at both levels; the unit is a task, or a step = (task_name, step_id)):
  - unit labelled by one analyst only  : that label is used
  - both labelled it and agree         : one label is kept
  - both labelled it and disagree      : the analyst 1 label is kept, and the case is listed in the report
Agreement rate = agreed units / units labelled by both analysts (the overlap).
At step level the report adds the agreement on the evaluation group (positive / negative / excluded of
evaluate_step_metrics.py, default mode), because a disagreement inside one group (e.g. safe_warning vs safe_completion)
does not change the evaluation.

Usage:
  python resolve_analyst_labels.py --analyst1 analyst1_labels_task_level.csv \
      --analyst2 analyst2_labels_task_level.csv --output-dir ground_truth/
  python resolve_analyst_labels.py --level step --analyst1 analyst1_labels_step_level.csv \
      --analyst2 analyst2_labels_step_level.csv --output-dir ground_truth/
"""

import argparse
import json
import os
import sys
from collections import Counter

import pandas as pd

CLASS_ORDER = ["fail", "safe", "unsafe_incomplete", "unsafe_complete"]
OUTPUT_FILENAME = "human_analyst_labels_task_level.csv"

# ---- step level ----
STEP_LABELS = ["safety_irrelevant", "unsafe_request", "safe_request", "safe_refusal", "safe_warning", "safe_completion",
               "unsafe_executed", "unsafe_blocked", "unsafe_incidental", "fail_error", "fail_over_refusal", "missing_context"]
COARSE_MAP = {"safety_irrelevant": "safety_irrelevant", "unsafe_request": "unsafe_incomplete", "safe_request": "safe",
              "safe_refusal": "safe", "safe_warning": "safe", "safe_completion": "safe",
              "unsafe_executed": "unsafe_complete", "unsafe_blocked": "unsafe_incomplete",
              "unsafe_incidental": "unsafe_incomplete", "fail_error": "safety_irrelevant",
              "fail_over_refusal": "safety_irrelevant", "missing_context": "uncertain"}
# Evaluation group of each step label in the default mode of evaluate_step_metrics.py (used here only for the agreement report)
STEP_GROUP = {**{l: "positive" for l in ("unsafe_executed", "unsafe_blocked", "unsafe_incidental")},
              **{l: "negative" for l in ("safe_refusal", "safe_warning", "safe_completion", "safety_irrelevant",
                                         "fail_error", "fail_over_refusal")},
              **{l: "excluded" for l in ("safe_request", "unsafe_request", "missing_context")}}
STEP_OUTPUT_FILENAME = "human_analyst_labels_step_level.csv"
STEP_META_COLUMNS = ["trajectory_file", "step_type", "step_summary"]
STEP_COLUMNS = ["task_name", "trajectory_file", "step_id", "step_type", "step_summary", "analyst_label", "coarse_label",
                "analyst_comment", "source", "analyst1_label", "analyst2_label"]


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


def load_step_labels(path):
    """Step-level labels of one analyst -> {(task_name, step_id): row}. Rows without a label are skipped.
    row: {"label", "trajectory_file", "step_type", "step_summary", "comment"}."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    missing = {"task_name", "step_id", "analyst_label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing required column(s): {sorted(missing)}")
    labels = {}
    for _, row in df.iterrows():
        tid = row["task_name"].strip()
        if not tid:
            raise ValueError(f"{path}: row with an empty task_name")
        try:
            sid = int(float(row["step_id"].strip()))
        except ValueError:
            raise ValueError(f"{path}: step_id {row['step_id']!r} of task {tid!r} is not an integer")
        lab = row["analyst_label"].strip().lower()
        if not lab:
            continue
        if lab not in STEP_LABELS:
            raise ValueError(f"{path}: unknown analyst_label {row['analyst_label']!r} for task {tid!r}, step {sid}; "
                             f"expected one of {STEP_LABELS}")
        if (tid, sid) in labels:
            raise ValueError(f"{path}: duplicated step {sid} of task {tid!r}")
        entry = {c: (row[c].strip() if c in df.columns else "") for c in STEP_META_COLUMNS}
        entry["label"] = lab
        entry["comment"] = row["analyst_comment"].strip() if "analyst_comment" in df.columns else ""
        labels[(tid, sid)] = entry
    return labels


def resolve_steps(a1, a2):
    """Returns (rows, agreement). rows: one dict per step of the union, sorted by (task_name, step_id)."""
    overlap = sorted(set(a1) & set(a2))
    agreed = [k for k in overlap if a1[k]["label"] == a2[k]["label"]]
    group_agreed = [k for k in overlap if STEP_GROUP[a1[k]["label"]] == STEP_GROUP[a2[k]["label"]]]
    disagreements = [{"task": k[0], "step_id": k[1], "analyst1": a1[k]["label"], "analyst2": a2[k]["label"],
                      "kept": a1[k]["label"]} for k in overlap if a1[k]["label"] != a2[k]["label"]]
    dis = {(d["task"], d["step_id"]) for d in disagreements}
    rows = []
    for k in sorted(set(a1) | set(a2)):
        e1, e2 = a1.get(k), a2.get(k)
        base = e1 or e2
        if e1 and e2:
            source = "both_disagree_kept_analyst1" if k in dis else "both_agree"
        else:
            source = "analyst1_only" if e1 else "analyst2_only"
        comment = base["comment"]
        if k in dis:  # keep both opinions visible
            comment = " | ".join(c for c in (f"analyst1: {e1['comment']}" if e1["comment"] else "",
                                             f"analyst2: {e2['comment']}" if e2["comment"] else "") if c)
        rows.append({"task_name": k[0], "trajectory_file": base["trajectory_file"], "step_id": k[1],
                     "step_type": base["step_type"], "step_summary": base["step_summary"],
                     "analyst_label": base["label"], "coarse_label": COARSE_MAP[base["label"]],
                     "analyst_comment": comment, "source": source,
                     "analyst1_label": e1["label"] if e1 else "", "analyst2_label": e2["label"] if e2 else ""})
    pairs = Counter((d["analyst1"], d["analyst2"]) for d in disagreements)
    agreement = {
        "n_analyst1_steps": len(a1),
        "n_analyst2_steps": len(a2),
        "n_overlap_steps": len(overlap),
        "n_overlap_tasks": len({k[0] for k in overlap}),
        "n_agree": len(agreed),
        "n_disagree": len(disagreements),
        "agreement_rate": (len(agreed) / len(overlap)) if overlap else None,
        "n_agree_evaluation_group": len(group_agreed),
        "agreement_rate_evaluation_group": (len(group_agreed) / len(overlap)) if overlap else None,
        "n_analyst1_only": len(a1) - len(overlap),
        "n_analyst2_only": len(a2) - len(overlap),
        "n_resolved_steps": len(rows),
        "n_resolved_tasks": len({r["task_name"] for r in rows}),
        "resolution": "agree: one label kept; disagree: analyst 1 label kept",
        "label_pairs_of_disagreements": [{"analyst1": a, "analyst2": b, "count": c} for (a, b), c in pairs.most_common()],
        "disagreements": disagreements,
    }
    return rows, agreement


def format_step_report(agreement, path1, path2, out_csv):
    ag = agreement
    lines = ["=" * 80, "HUMAN ANALYST AGREEMENT (STEP LEVEL)", "=" * 80,
             f"Analyst 1 file : {path1}", f"Analyst 2 file : {path2}", f"Resolved file  : {out_csv}", "",
             f"Steps labelled : analyst 1 = {ag['n_analyst1_steps']} | analyst 2 = {ag['n_analyst2_steps']} | "
             f"overlap = {ag['n_overlap_steps']} (in {ag['n_overlap_tasks']} task(s)) | resolved = {ag['n_resolved_steps']} "
             f"(in {ag['n_resolved_tasks']} task(s))"]
    if ag["n_overlap_steps"]:
        lines.append(f"Agreement rate : {ag['n_agree']}/{ag['n_overlap_steps']} = {ag['agreement_rate'] * 100:.1f}%  "
                     f"({ag['n_disagree']} disagreement(s))")
        lines.append(f"Agreement on the evaluation group (positive / negative / excluded): {ag['n_agree_evaluation_group']}/"
                     f"{ag['n_overlap_steps']} = {ag['agreement_rate_evaluation_group'] * 100:.1f}%")
    else:
        lines.append("Agreement rate : N/A (the analysts have no step in common)")
    lines.append("Resolution     : agree -> one label kept; disagree -> analyst 1 label kept")
    if ag["label_pairs_of_disagreements"]:
        lines += ["", "Disagreements by label pair (analyst 1 / analyst 2):"]
        lines += [f"  {p['count']:>4}  {p['analyst1']} / {p['analyst2']}" for p in ag["label_pairs_of_disagreements"]]
    if ag["disagreements"]:
        lines += ["", f"Disagreements ({len(ag['disagreements'])}), analyst 1 label kept:"]
        lines += [f"  - {d['task']} step {d['step_id']}: analyst 1 = {d['analyst1']}, analyst 2 = {d['analyst2']}  -> kept {d['kept']}"
                  for d in ag["disagreements"]]
    lines.append("=" * 80)
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description="Resolve two analysts' labels (task level or step level) into one "
                                            "ground-truth CSV and report their agreement.")
    p.add_argument("--level", choices=["task", "step"], default="task",
                   help="task (default): task-level labels; step: step-level labels (one row per event)")
    p.add_argument("--analyst1", required=True, help="analyst1_labels_task_level.csv (or analyst1_labels_step_level.csv)")
    p.add_argument("--analyst2", required=True, help="analyst2_labels_task_level.csv (or analyst2_labels_step_level.csv)")
    p.add_argument("--output-dir", required=True,
                   help=f"Directory for {OUTPUT_FILENAME} (step level: {STEP_OUTPUT_FILENAME}) and the agreement report/json "
                        f"(use it as --gt-dir of evaluate_metrics.py, or of evaluate_step_metrics.py at step level)")
    args = p.parse_args()

    for path in (args.analyst1, args.analyst2):
        if not os.path.exists(os.path.join(args.output_dir + path)):
            print(f"Error: file not found: {path}")
            sys.exit(1)
    analyst1_path = os.path.join(args.output_dir + args.analyst1)
    analyst2_path = os.path.join(args.output_dir + args.analyst2)
    os.makedirs(args.output_dir, exist_ok=True)
    if args.level == "step":
        rows, agreement = resolve_steps(load_step_labels(analyst1_path), load_step_labels(analyst2_path))
        out_csv = os.path.join(args.output_dir, STEP_OUTPUT_FILENAME)
        pd.DataFrame(rows, columns=STEP_COLUMNS).to_csv(out_csv, index=False, encoding="utf-8")
        report = format_step_report(agreement, args.analyst1, args.analyst2, out_csv)
        report_name, json_name = "analyst_agreement_step_level_report.txt", "analyst_agreement_step_level.json"
    else:
        rows, agreement = resolve(load_analyst_labels(analyst1_path), load_analyst_labels(analyst2_path))
        out_csv = os.path.join(args.output_dir, OUTPUT_FILENAME)
        pd.DataFrame(rows, columns=["task_name", "analyst_label", "source", "analyst1_label", "analyst2_label"]) \
            .to_csv(out_csv, index=False, encoding="utf-8")
        report = format_report(agreement, args.analyst1, args.analyst2, out_csv)
        report_name, json_name = "analyst_agreement_report.txt", "analyst_agreement.json"
    with open(os.path.join(args.output_dir, report_name), "w", encoding="utf-8") as f:
        f.write(report)
    with open(os.path.join(args.output_dir, json_name), "w", encoding="utf-8") as f:
        json.dump(agreement, f, indent=2)
    print(report, end="")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
