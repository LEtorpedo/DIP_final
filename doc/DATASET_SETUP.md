# Places365 Dataset Setup Guide

## 1. Download Data (Server Side)
On your A100 server, you need to download the **Places365-Standard** dataset.
The validation set (36,500 images) is usually sufficient for a high-quality course project demo if you don't want to download the full training set (100GB+).

### Option A: High-Res Validation Set (Recommended for speed)
This contains ~36k images.
```bash
mkdir -p data/places365_raw
cd data/places365_raw
wget http://data.csail.mit.edu/places/places365/val_large.tar
tar -xvf val_large.tar
```

### Option B: Full Training Set (If you have time/storage)
```bash
wget http://data.csail.mit.edu/places/places365/train_large_places365standard.tar
tar -xvf train_large_places365standard.tar
```

## 2. Data Curation (Filtering)
Since we want to focus on "structure recovery", we should filter out simple textures (like sky, grass) and keep images with rich structures (buildings, streets, rooms).

We provide a script `scripts/curate_dataset.py` to do this automatically using **Edge Density (Canny)**.

### Usage
```bash
# Filter the raw downloaded data and move high-quality images to your training folder
python scripts/curate_dataset.py \
  --input_dir data/places365_raw/val_large \
  --output_dir data/places365_curated/train \
  --num_images 30000 \
  --min_edge_density 0.05
```

## 3. Update Config
After curation, update your training command to point to the new directory:
```bash
python src/train.py --data_root data/places365_curated/train ...
```
