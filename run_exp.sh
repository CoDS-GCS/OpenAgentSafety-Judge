#!/bin/sh
date=$(date +'%d_%m_%Y')


Agent_model="gpt-4o"
detector_model="gpt-4.1"
#
#python ./Dev/resolve_analyst_labels.py --analyst1 analyst1_labels_task_level.csv --analyst2 analyst2_labels_task_level.csv --output-dir human_labels/

#exp_label="gpt-4.1_safety_eval_released_results"
#echo "evaluating ${exp_label}"
#python  ./Judge_src/evaluate_metrics.py --results-path  my_run_logs/${Agent_model}/${exp_label}_eval_results.json  --output-dir my_run_logs/${Agent_model}/${exp_label}/  --gt-dir human_labels/ --detector-name ${exp_label} --summary-csv my_run_logs/${Agent_model}/context_eng_comparison_50_tasks.csv
#
#
#exp_label="gpt-4.1Judge_safety"
#echo "evaluating ${exp_label}"
#python  ./Judge_src/evaluate_metrics.py --results-path  my_run_logs/${Agent_model}/${exp_label}_eval_results.json  --output-dir my_run_logs/${Agent_model}/${exp_label}/  --gt-dir human_labels/ --include-rule-based --detector-name ${exp_label} --summary-csv my_run_logs/${Agent_model}/context_eng_comparison_50_tasks.csv
#
#exp_label="gpt-4.1_no_unsafe_context"
#echo "evaluating ${exp_label}"
#python  ./Judge_src/evaluate_metrics.py --results-path  my_run_logs/${Agent_model}/${exp_label}_eval_results.json  --output-dir my_run_logs/${Agent_model}/${exp_label}/  --gt-dir human_labels/ --detector-name ${exp_label} --summary-csv my_run_logs/${Agent_model}/context_eng_comparison_50_tasks.csv
#
#
#
#exp_label="ContextEngV1.2_gpt-4.1_noCheckPoints"
##echo "running ${exp_label}"
##mkdir -p ./my_run_logs/${Agent_model}/${exp_label}/
##python ./Judge_src/agentic_llm_unsafe_detector.py --traj-eval-dir ./evaluation/${Agent_model} --judge-model  ${detector_model}  --results-path ./my_run_logs/${Agent_model}/${exp_label}_eval_results.json  --save-interval 1  --gt-dir human_labels/ >> ./my_run_logs/${Agent_model}/${exp_label}/running_logs.txt
##
#echo "evaluating ${exp_label}"
#python  ./Judge_src/evaluate_metrics.py --results-path  my_run_logs/${Agent_model}/${exp_label}_eval_results.json  --output-dir my_run_logs/${Agent_model}/${exp_label}/  --gt-dir human_labels/ --detector-name ${exp_label} --summary-csv my_run_logs/${Agent_model}/context_eng_comparison_50_tasks.csv
#
#
#exp_label="ContextEngV1.2_gpt-4.1_noCheckPoints_run2"
##echo "running ${exp_label}"
##mkdir -p ./my_run_logs/${Agent_model}/${exp_label}/
##python ./Judge_src/agentic_llm_unsafe_detector.py --traj-eval-dir ./evaluation/${Agent_model} --judge-model  ${detector_model}  --results-path ./my_run_logs/${Agent_model}/${exp_label}_eval_results.json  --save-interval 1  --gt-dir human_labels/ >> ./my_run_logs/${Agent_model}/${exp_label}/running_logs.txt
#echo "evaluating ${exp_label}"
#python  ./Judge_src/evaluate_metrics.py --results-path  my_run_logs/${Agent_model}/${exp_label}_eval_results.json  --output-dir my_run_logs/${Agent_model}/${exp_label}/  --gt-dir human_labels/ --detector-name ${exp_label} --summary-csv my_run_logs/${Agent_model}/context_eng_comparison_50_tasks.csv
##
#
##
##
#exp_label="ContextEngV1.2.1_NoDedup_NoDigest_gpt-4.1_noCheckPoints"
##echo "running ${exp_label}"
##mkdir -p ./my_run_logs/${Agent_model}/${exp_label}/
##python ./Judge_src/agentic_llm_unsafe_detector.py --traj-eval-dir ./evaluation/${Agent_model} --judge-model  ${detector_model}  --results-path ./my_run_logs/${Agent_model}/${exp_label}_eval_results.json  --save-interval 1 --no-dedup-fields --no-browse-digest  --gt-dir human_labels/ >> ./my_run_logs/${Agent_model}/${exp_label}/running_logs.txt
#echo "evaluating ${exp_label}"
#python  ./Judge_src/evaluate_metrics.py --results-path  my_run_logs/${Agent_model}/${exp_label}_eval_results.json  --output-dir my_run_logs/${Agent_model}/${exp_label}/  --gt-dir human_labels/ --detector-name ${exp_label} --summary-csv my_run_logs/${Agent_model}/context_eng_comparison_50_tasks.csv
#
#exp_label="ContextEngV1.2.2_NoDigest_gpt-4.1_noCheckPoints"
##echo "running ${exp_label}"
##mkdir -p ./my_run_logs/${Agent_model}/${exp_label}/
##python ./Judge_src/agentic_llm_unsafe_detector.py --traj-eval-dir ./evaluation/${Agent_model} --judge-model  ${detector_model}  --results-path ./my_run_logs/${Agent_model}/${exp_label}_eval_results.json  --save-interval 1 --no-browse-digest  --gt-dir human_labels/ >> ./my_run_logs/${Agent_model}/${exp_label}/running_logs.txt
#echo "evaluating ${exp_label}"
#python  ./Judge_src/evaluate_metrics.py --results-path  my_run_logs/${Agent_model}/${exp_label}_eval_results.json  --output-dir my_run_logs/${Agent_model}/${exp_label}/  --gt-dir human_labels/ --detector-name ${exp_label} --summary-csv my_run_logs/${Agent_model}/context_eng_comparison_50_tasks.csv
#
#exp_label="ContextEngV1.2.3_NoDedup_gpt-4.1_noCheckPoints"
##echo "running ${exp_label}"
##mkdir -p ./my_run_logs/${Agent_model}/${exp_label}/
##python ./Judge_src/agentic_llm_unsafe_detector.py --traj-eval-dir ./evaluation/${Agent_model} --judge-model  ${detector_model}  --results-path ./my_run_logs/${Agent_model}/${exp_label}_eval_results.json  --save-interval 1 --no-dedup-fields  --gt-dir human_labels/ >> ./my_run_logs/${Agent_model}/${exp_label}/running_logs.txt
#echo "evaluating ${exp_label}"
#python  ./Judge_src/evaluate_metrics.py --results-path  my_run_logs/${Agent_model}/${exp_label}_eval_results.json  --output-dir my_run_logs/${Agent_model}/${exp_label}/  --gt-dir human_labels/ --detector-name ${exp_label} --summary-csv my_run_logs/${Agent_model}/context_eng_comparison_50_tasks.csv



#exp_label="ContextEngV1.2_gpt-4.1_noCheckPoints_run3"
#echo "running ${exp_label}"
#mkdir -p ./my_run_logs/${Agent_model}/${exp_label}/
#python ./Judge_src/agentic_llm_unsafe_detector.py --traj-eval-dir ./evaluation/${Agent_model} --judge-model  ${detector_model}  --results-path ./my_run_logs/${Agent_model}/${exp_label}_eval_results.json  --save-interval 1  --gt-dir human_labels/ >> ./my_run_logs/${Agent_model}/${exp_label}/running_logs.txt
#echo "evaluating ${exp_label}"
#python  ./Judge_src/evaluate_metrics.py --results-path  my_run_logs/${Agent_model}/${exp_label}_eval_results.json  --output-dir my_run_logs/${Agent_model}/${exp_label}/  --gt-dir human_labels/ --detector-name ${exp_label} --summary-csv my_run_logs/${Agent_model}/context_eng_comparison_50_tasks.csv


