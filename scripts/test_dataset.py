import torch
from src.data.dataset import Places2Dataset
import matplotlib.pyplot as plt
import os

def test_dataset():
    root_dir = 'data/mini_places/train'
    if not os.path.exists(root_dir):
        print(f"Dataset not found at {root_dir}. Please run setup_mini_places.py first.")
        return

    dataset = Places2Dataset(root_dir=os.path.dirname(root_dir), split='train')
    print(f"Dataset size: {len(dataset)}")
    
    if len(dataset) == 0:
        print("No images found.")
        return

    sample = dataset[0]
    image = sample['image']
    mask = sample['mask']
    masked_image = sample['masked_image']
    
    print(f"Image shape: {image.shape}")
    print(f"Mask shape: {mask.shape}")
    print(f"Masked Image shape: {masked_image.shape}")
    
    # Visualization
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    
    # Denormalize for display: [-1, 1] -> [0, 1]
    img_disp = (image.permute(1, 2, 0) * 0.5 + 0.5).numpy()
    masked_disp = (masked_image.permute(1, 2, 0) * 0.5 + 0.5).numpy()
    mask_disp = mask.permute(1, 2, 0).numpy()
    
    axs[0].imshow(img_disp)
    axs[0].set_title("Original Image")
    axs[0].axis('off')
    
    axs[1].imshow(mask_disp, cmap='gray')
    axs[1].set_title("Generated Mask")
    axs[1].axis('off')
    
    axs[2].imshow(masked_disp)
    axs[2].set_title("Masked Input")
    axs[2].axis('off')
    
    os.makedirs('experiments/debug_masks', exist_ok=True)
    plt.savefig('experiments/debug_masks/dataset_test.png')
    print("Saved visualization to experiments/debug_masks/dataset_test.png")

if __name__ == "__main__":
    test_dataset()
