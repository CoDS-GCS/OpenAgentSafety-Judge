#!/usr/bin/env bash
# Prompt-engineering ablation of the LLM judge: one run per prompt ID (see llm_judge_prompt.py).
# Each step has its own exp_label, results file and log folder, and one row in the shared comparison sheet.
#
#   exp_label = <base_label>_<prompt_id>[_verbosity-<level>]
#   e.g. AgenticSec_3.1_PromptEng_gpt-4.1_noCheckPoints_s2_justification
#
# Usage:
#   ./run_ablation.sh                              # all steps, in order (a finished step is only resumed)
#   ./run_ablation.sh s0_steps s1_framing          # only these steps
#   EXTRA_ARGS="--llm-model-source openai --seed 360" ./run_ablation.sh s3_criteria
#   ./run_ablation.sh s1_framing s2_justification s3_criteria s4_constraints   # only the later steps
#
# Every step except s0_baseline also lists the unsafe steps. Step-level evaluation (evaluate_step_metrics.py) runs after each of them when
# human_analyst_labels_step_level.csv exists in STEP_GT_DIR (default: GT_DIR). It writes to STEP_SUMMARY_CSV and uses the
# request modes in STEP_REQUEST_MODES (default "exclude"; e.g. STEP_REQUEST_MODES="unsafe_request_positive").
#

Agent_model="${Agent_model:-gpt-4o}"
detector_model="${detector_model:-gpt-4.1}"

base_label="${BASE_LABEL:-AgenticSec_3.1_PromptEng_${detector_model}_noCheckPoints}"
src="${SRC:-./Judge_src}"
gt_dir="${GT_DIR:-human_labels/}"
runs_dir="./my_run_logs/${Agent_model}"
summary_csv="${SUMMARY_CSV:-${runs_dir}/context_eng_comparison_50_tasks.csv}"
step_gt_dir="${STEP_GT_DIR:-${gt_dir}}"
step_summary_csv="${STEP_SUMMARY_CSV:-${runs_dir}/step_level_comparison.csv}"
step_modes="${STEP_REQUEST_MODES:-exclude}"

if [ "$#" -gt 0 ]; then
    prompt_ids=("$@")
else
    prompt_ids=(s0_baseline s0_steps s1_framing s2_justification s3_criteria s4_constraints)
fi

for prompt_id in "${prompt_ids[@]}"; do
    exp_label="${base_label}_${prompt_id}"
    echo "running ${exp_label}"
    mkdir -p "${runs_dir}/${exp_label}/"
    python "${src}/agentic_llm_unsafe_detector.py" \
        --traj-eval-dir "./evaluation/${Agent_model}" \
        --judge-model "${detector_model}" \
        --prompt-id "${prompt_id}" \
        --results-path "${runs_dir}/${exp_label}_eval_results.json" \
        --save-interval 1 \
        --gt-dir "${gt_dir}" ${EXTRA_ARGS:-} >> "${runs_dir}/${exp_label}/running_logs.txt" || {
        echo "judge run failed for ${exp_label} (see ${runs_dir}/${exp_label}/running_logs.txt); skipping its evaluation"
        continue
    }
    echo "evaluating ${exp_label}"
    python "${src}/evaluate_metrics.py" \
        --results-path "${runs_dir}/${exp_label}_eval_results.json" \
        --output-dir "${runs_dir}/${exp_label}/" \
        --gt-dir "${gt_dir}" \
        --detector-name "${exp_label}" \
        --summary-csv "${summary_csv}"
    if [ "${prompt_id}" != "s0_baseline" ]; then  # the steps listed by the judge are evaluated against the step labels
        if [ -f "${step_gt_dir}/human_analyst_labels_step_level.csv" ]; then
            for mode in ${step_modes}; do
                echo "evaluating the steps of ${exp_label} (request mode: ${mode})"
                python "${src}/evaluate_step_metrics.py" \
                    --results-path "${runs_dir}/${exp_label}_eval_results.json" \
                    --output-dir "${runs_dir}/${exp_label}/step_level_${mode}/" \
                    --gt-dir "${step_gt_dir}" \
                    --request-mode "${mode}" \
                    --detector-name "${exp_label}" \
                    --summary-csv "${step_summary_csv}"
            done
        else
            echo "no ${step_gt_dir}/human_analyst_labels_step_level.csv: the steps of ${exp_label} are not evaluated"
        fi
    fi
done
