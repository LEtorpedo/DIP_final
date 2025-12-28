import os
import glob
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from src.data.mask_gen import get_mask
import numpy as np

class Places2Dataset(Dataset):
    def __init__(self, root_dir, img_size=256, split='train'):
        """
        Args:
            root_dir (str): Path to the dataset directory.
            img_size (int): Target image size.
            split (str): 'train' or 'val'.
        """
        self.root_dir = root_dir
        self.img_size = img_size
        self.split = split
        
        # Find all images
        self.image_paths = sorted(glob.glob(os.path.join(root_dir, '**', '*.jpg'), recursive=True))
        if len(self.image_paths) == 0:
             self.image_paths = sorted(glob.glob(os.path.join(root_dir, '**', '*.png'), recursive=True))
        
        print(f"Found {len(self.image_paths)} images in {root_dir}")

        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a black image or skip (simplified here)
            image = Image.new('RGB', (self.img_size, self.img_size))

        # 1. Transform Image [-1, 1]
        image = self.transform(image)
        
        # 2. Generate Mask (1 for hole, 0 for valid)
        # get_mask returns (H, W), we need (1, H, W)
        mask = get_mask(self.img_size, self.img_size)
        mask = torch.from_numpy(mask).unsqueeze(0)
        
        # 3. Create Masked Image
        # Masked region should be 0 (or noise, or grey). 
        # Standard practice: masked_image = image * (1 - mask)
        masked_image = image * (1 - mask)
        
        return {
            "image": image,             # Ground Truth [-1, 1]
            "mask": mask,               # Binary Mask [0, 1] (1 is hole)
            "masked_image": masked_image, # Input Image [-1, 1] with holes as 0
            "path": img_path
        }
