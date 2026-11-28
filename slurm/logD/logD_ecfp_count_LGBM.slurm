#!/bin/bash
#SBATCH --job-name=logD_ecfp_count_LGBM           # Job name
#SBATCH --output=logD_ecfp_count_LGBM.out          # Standard output file
#SBATCH --partition=dgx_regular       # Partition or queue name
#SBATCH --nodes=1                     # Number of nodes
#SBATCH --ntasks-per-node=4           # Number of tasks per node
#SBATCH --cpus-per-task=16             # Number of CPU cores per task

source /raid/homes/hrybka/.bashrc
conda activate admet

cd /raid/homes/hrybka/admet-xspec
uv run process.py -c configs/FIRST_TEAM/logD/logD_ecfp_count_LGBM.gin
