#!/bin/bash
#SBATCH --job-name=cadre_yolo
#SBATCH --partition=gpu          # partition GPU de Hedy (confirmée via sinfo)
#SBATCH --gres=gpu:1             # 1 GPU
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=05:00:00          # 150 epochs sur ~55 images : large
#SBATCH --output=cadre_yolo_%j.log   # log (stdout+stderr) horodaté par job id

set -e

# --- Activation de l'environnement conda (miniconda déjà installé) ---
source ~/miniconda3/etc/profile.d/conda.sh
conda activate cadres

# --- Où se trouvent les données et le script (adapte si besoin) ---
export CADRE_BASE=$HOME/memoire
cd $HOME/memoire

# --- Infos GPU dans le log ---
nvidia-smi || echo "pas de nvidia-smi"

export YOLO_OFFLINE=True

# --- Entraînement ---
python train_cadres_seg.py
