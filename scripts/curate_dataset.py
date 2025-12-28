import os
import cv2
import shutil
import argparse
import numpy as np
from tqdm import tqdm
import glob
import random

def calculate_edge_density(image_path):
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return 0.0
        
        # Resize for faster processing if image is huge
        h, w = img.shape
        if h > 512 or w > 512:
            img = cv2.resize(img, (512, 512))
            
        edges = cv2.Canny(img, 100, 200)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        return edge_density
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return 0.0

def curate_dataset(args):
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Find all images
    print(f"Scanning {args.input_dir}...")
    extensions = ['*.jpg', '*.jpeg', '*.png']
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(args.input_dir, '**', ext), recursive=True))
    
    print(f"Found {len(image_paths)} images.")
    random.shuffle(image_paths)
    
    count = 0
    print("Filtering images based on edge density...")
    
    for img_path in tqdm(image_paths):
        if count >= args.num_images:
            break
            
        density = calculate_edge_density(img_path)
        
        if density >= args.min_edge_density:
            # Copy to output directory
            filename = os.path.basename(img_path)
            # Handle duplicates
            if os.path.exists(os.path.join(args.output_dir, filename)):
                base, ext = os.path.splitext(filename)
                filename = f"{base}_{count}{ext}"
                
            shutil.copy2(img_path, os.path.join(args.output_dir, filename))
            count += 1
            
    print(f"Curation complete. {count} images saved to {args.output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True, help="Path to raw dataset")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to save curated images")
    parser.add_argument("--num_images", type=int, default=30000, help="Target number of images")
    parser.add_argument("--min_edge_density", type=float, default=0.02, help="Minimum edge density (0.0-1.0)")
    
    args = parser.parse_args()
    curate_dataset(args)
