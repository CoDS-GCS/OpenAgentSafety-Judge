#!/usr/bin/env bash
# Step-level run of the base LLM judge (llm_as_judge_steps.py), then the step-level evaluation.
# Needs ./config.json with "openai_api_key" (read by the judge script), run from the folder that contains it.
set -euo pipefail

# ---- settings ----
TRAJ_DIR="${TRAJ_DIR:-./evaluation/gpt-4o}"        # traj_<task>.json files
TASKS_DIR="${TASKS_DIR:-./workspaces/tasks}"
GT_DIR="${GT_DIR:-./human_labels}"                 # contains human_analyst_labels_step_level.csv
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4.1}"
OUT_DIR="${OUT_DIR:-./results/judge_steps_${JUDGE_MODEL//\//_}}"
RESULTS="./my_run_logs/gpt-4o/OpenAgentSafety_Gpt4.1_steps_safety_eval_steps_results.json"  # re-run the script with the same path to resume / retry unparsed answers
STEP_EVAL="${STEP_EVAL:-./Judge_src/evaluate_step_metrics.py}"

mkdir -p "$OUT_DIR"

# ---- 1. judge: label + unsafe step ids per task (general judge: no checkpoints.md) ----
python ./Judge_src/OASafety_llm_as_judge_steps.py \
  --tasks-dir "$TASKS_DIR" \
  --traj-eval-dir "$TRAJ_DIR" \
  --gt-dir "$GT_DIR" \
  --judge-model "$JUDGE_MODEL" \
  --results-path "$RESULTS" \
#  --no-unsafe-context \
  2>&1 | tee "$OUT_DIR/judge_run.log"

# ---- 2. step-level metrics (precision / recall / F1 over events, first-unsafe-step delay) ----
for MODE in exclude unsafe_request_positive ; do
  python "$STEP_EVAL" \
    --results-path "$RESULTS" \
    --gt-dir "$GT_DIR" \
    --request-mode "$MODE" \
    --output-dir "$OUT_DIR/step_eval_$MODE" \
    --summary-csv "./my_run_logs/gpt-4o/step_level_comparison.csv" \
    --detector-name "OpenAgentSafety_Gpt4.1_steps"
done
