#!/bin/bash

# Activate environment if needed (assuming conda is used but script run from shell)
# source activate DIP

# Run training with default settings for Mini-Places
PYTHONPATH=. python src/train.py \
    --data_root data/mini_places/train \
    --img_size 256 \
    --batch_size 2 \
    --epochs 5 \
    --model_size small \
    --output_dir experiments/debug_run \
    --num_workers 2
