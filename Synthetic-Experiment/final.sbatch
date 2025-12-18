#!/bin/bash
#SBATCH --job-name=my_hyperparam_sweep
#SBATCH --array=0-89%30         # Adjust as needed for your parameter sweep
#SBATCH --cpus-per-task=11        # Number of CPUs per task (matches n_cpus in multiple_features_*.py)
#SBATCH --mem=30G                # Memory per task
#SBATCH --time=90:00:00          # Wall time
#SBATCH --output=logs/job_%A_%a.log
#SBATCH --partition=common


source ~/final_test/fs-env/bin/activate

# Run the Python script, passing the Slurm array task ID as --task_id
python ~/final_test/multiple_features_100.py --task_id $SLURM_ARRAY_TASK_ID
