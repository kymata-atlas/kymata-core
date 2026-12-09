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
#SBATCH --mem=240G
#SBATCH --array=0-1
#SBATCH --exclusive

args=(5) # 2 3 4 5 6 7 8 9 10)
ARG=${args[$SLURM_ARRAY_TASK_ID - 1]}

# For batch array
paths=('predicted_function_contours/touchsim_indent_lstm' 'predicted_function_contours/touchsim_indent')
lh_transforms=(LH_ident_lstm LH_ident_full)
rh_transforms=(RH_ident_lstm RH_ident_full)

# For loop
channels=(L6768 R8874)
latencies=(165.0 160.0)

export PATH="$HOME/.local/bin:$PATH"
# Change this to your own path to where kymata is installed.
# If running from kymata-core, this is the path to kymata-core.
# If running with kymata as a dependency, it is the root directory of your project.
cd /imaging/projects/cbu/kymata/analyses/tianyi/touch/kymata-core/
source $(poetry env info --path)/bin/activate
for ((i=0; i<${#channels[@]}; i++)); do
  python kymata/invokers/run_gridsearch.py \
    --config dataset5.yaml \
    --input-stream tactile \
    --transform-path ${paths[$SLURM_ARRAY_TASK_ID]} \
    --transform-name ${lh_transforms[$SLURM_ARRAY_TASK_ID]} ${rh_transforms[$SLURM_ARRAY_TASK_ID]} \
    --emeg-dir 'interim_preprocessing_files/3_trialwise_sensorspace/evoked_data' \
    --save-expression-set-location '/imaging/projects/cbu/kymata/analyses/cai/kymata-core/kymata-core-data/output/tactile/new_fwd/indentation_lstm' \
    --save-plot-location '/imaging/projects/cbu/kymata/analyses/cai/kymata-core/kymata-core-data/output/tactile/new_fwd/indentation_lstm' \
    --overwrite \
    --use-inverse-operator \
    --inverse-operator-suffix '_ico5-3L-loose02-cps-nodepth-megonly-emptyroom60-inv.fif' \
    --morph \
    --n-derangements 6 \
    --n-splits 400 \
    --selected-chan "${channels[i]}" \
    --selected-lat-ms "${latencies[i]}"
done
