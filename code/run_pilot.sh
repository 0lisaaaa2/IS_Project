#!/bin/bash
#SBATCH --job-name=hbn_pilot
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/data/nas/st179006/pipeline/logs/pilot_%A_%a.out
#SBATCH --error=/data/nas/st179006/pipeline/logs/pilot_%A_%a.err

# Each array task processes ONE line ("RELEASE SUBJECT") of the job list:
# full preprocessing incl. one combined ICA over all tasks of that child.
set -u
umask 007    # new files readable/writable for grp0002

module load python/3.12.1
source /data/work/st179293/mne-bids-eyetracking-pipeline/.venv/bin/activate

# match BLAS threads to the requested CPUs
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS

JOBS=${JOBS:-/data/work/st179293/pilot_run/jobs_pilot.txt}
CFG=/data/work/st179293/IS_Project/code/cluster_pilot_config.py
export HBN_ROOT=/data/nas/st179006/HBN_BIDS/outputs
export PIPELINE_OUT=/data/nas/st179006/pipeline/outputs/pilot

read -r R S < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$JOBS")
export HBN_RELEASE=$R

# all tasks this child has EEG for (runs collapse into one task name)
EEG_DIR=$HBN_ROOT/HBN_AUGMENTED/EEG/$R/sub-$S/eeg
export HBN_TASKS=$(ls "$EEG_DIR" | grep -E '_eeg\.(set|fif|edf|bdf)$' \
  | sed -E 's/.*_task-([^_]+)_.*/\1/' | sort -u | paste -sd, -)

echo "=== $R $S tasks: $HBN_TASKS ==="
if [ -z "$HBN_TASKS" ]; then
  echo "FAILED: $R $S (no EEG files found in $EEG_DIR)"
  exit 1
fi

mne_bids_pipeline --config "$CFG" --steps preprocessing \
  --subject "$S" < /dev/null \
  || echo "FAILED: $R $S"