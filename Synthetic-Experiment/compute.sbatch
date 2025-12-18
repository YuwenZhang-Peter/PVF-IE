#!/bin/bash
#SBATCH --job-name=ie_parallel
#SBATCH --array=0-89%30
#SBATCH --cpus-per-task=11
#SBATCH --mem=40G
#SBATCH --time=90:00:00
#SBATCH --output=logs/ie_%A_%a.log
#SBATCH --partition=common

source ~/final_test/fs-env/bin/activate

python ~/final_test/compute_ie_parallel_updated.py \
    --task_id $SLURM_ARRAY_TASK_ID \
    --input_file all_tests.csv \
    --output_file final_results.csv
