import os
import urllib.request
import argparse
from tqdm import tqdm

def download_image(url, save_path):
    try:
        urllib.request.urlretrieve(url, save_path)
        return True
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        return False

def setup_mini_places(root_dir, num_train=20, num_val=5):
    train_dir = os.path.join(root_dir, 'train')
    val_dir = os.path.join(root_dir, 'val')
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    
    print(f"Downloading {num_train} training images...")
    for i in tqdm(range(num_train)):
        # Use picsum.photos for random high-res images
        url = f"https://picsum.photos/512/512?random={i}"
        save_path = os.path.join(train_dir, f"train_{i:04d}.jpg")
        if not os.path.exists(save_path):
            download_image(url, save_path)
            
    print(f"Downloading {num_val} validation images...")
    for i in tqdm(range(num_val)):
        url = f"https://picsum.photos/512/512?random={i+1000}"
        save_path = os.path.join(val_dir, f"val_{i:04d}.jpg")
        if not os.path.exists(save_path):
            download_image(url, save_path)
            
    print("Mini-Places setup complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, default='data/mini_places')
    parser.add_argument('--num_train', type=int, default=20)
    parser.add_argument('--num_val', type=int, default=5)
    args = parser.parse_args()
    
    setup_mini_places(args.root, args.num_train, args.num_val)
