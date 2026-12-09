#!/bin/bash

###
# To run gridsearch on the queue at the CBU, run the following command in command line:
#   sbatch submit_gridsearch.sh
###

#SBATCH --job-name=gridsearch
#SBATCH --output=logs/slurm_log-%x.%j.out.txt
#SBATCH --error=logs/slurm_log-%x.%j.trace.txt
#SBATCH --ntasks=1
#SBATCH --time=48:00:00
#SBATCH --mem=200G
#SBATCH --array=0-0
#SBATCH --exclusive

participants=()
# for ((i=12; i<20; i++)); do
#     participants+=("participant_$i")
# done
participants+=("participant_19")

export PATH="$HOME/.local/bin:$PATH"
cd /imaging/projects/cbu/kymata/analyses/tianyi/touch/kymata-core/ # Change to your own path to kymata-core
source $(poetry env info --path)/bin/activate
python kymata/invokers/run_gridsearch.py \
  --config dataset5.yaml \
  --input-stream tactile \
  --transform-path 'predicted_function_contours/touchsim_indent_lstm' \
  --transform-name LH_ident_lstm RH_ident_lstm \
  --plot-top-channels \
  --emeg-dir 'interim_preprocessing_files/3_trialwise_sensorspace/evoked_data' \
  --save-expression-set-location "/imaging/projects/cbu/kymata/analyses/tianyi/touch/kymata-core/kymata-core-data/output/single_participants/${participants[$SLURM_ARRAY_TASK_ID]}" \
  --save-plot-location "/imaging/projects/cbu/kymata/analyses/tianyi/touch/kymata-core/kymata-core-data/output/single_participants/${participants[$SLURM_ARRAY_TASK_ID]}" \
  --save-name 'ident_lstm' \
  --single-participant-override "${participants[$SLURM_ARRAY_TASK_ID]}" \
  --overwrite \
  --use-inverse-operator \
  --inverse-operator-suffix '_ico5-3L-loose02-cps-nodepth-megonly-emptyroom60-inv.fif' \
  --morph \
  --n-derangements 6 \
  --n-splits 400