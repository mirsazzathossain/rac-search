#!/bin/bash
# Slurm, two jobs with one H100 each:   sbatch cluster/job.sbatch
# Add the lines your cluster requires, for example --partition, --account or --constraint.
# A job saves and stops 20 minutes before its time limit. Submit it again and it continues the unfinished runs.
#SBATCH --job-name=rac
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=rac_%A_%a.log
cd "$SLURM_SUBMIT_DIR"
sleep $((SLURM_ARRAY_TASK_ID * 40))      # so that the two jobs do not claim the same run at the same moment
[ "$SLURM_ARRAY_TASK_ID" = 0 ] || export RAC_ANALYSES=0      # only the first job runs the analyses
bash cluster/train.sh
