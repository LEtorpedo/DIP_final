import torch
import os
import cv2
import numpy as np
from src.models.vae import VAE
from src.models.dit import DiT_Small
from src.utils.losses import FocalFrequencyLoss
from src.data.mask_gen import get_mask
from PIL import Image
import torchvision.transforms as transforms

def test_integration():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # 1. Initialize Models
    print("Initializing VAE...")
    vae = VAE(device=device)
    
    print("Initializing DiT...")
    # Input channels: 4 (Latent) + 1 (Mask) + 4 (Masked Latent) = 9
    model = DiT_Small(in_channels=9, input_size=32).to(device) # 256/8 = 32
    
    print("Initializing Loss...")
    criterion = FocalFrequencyLoss()
    
    # 2. Prepare Data
    img_size = 256
    # Create a dummy image or load one
    img = Image.new('RGB', (img_size, img_size), color='red')
    # Draw some patterns
    draw = Image.fromarray(np.array(img))
    img_np = np.array(img)
    cv2.circle(img_np, (128, 128), 50, (0, 255, 0), -1)
    img = Image.fromarray(img_np)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    x = transform(img).unsqueeze(0).to(device) # (1, 3, 256, 256)
    
    # Generate Mask
    mask_np = get_mask(img_size, img_size, mode='mixed')
    mask = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).to(device) # (1, 1, 256, 256)
    
    # Create Masked Image
    x_masked = x * (1 - mask)
    
    # 3. Forward Pass
    print("Encoding...")
    # VAE Encode
    with torch.no_grad():
        x_latent = vae.encode(x) # (1, 4, 32, 32)
        x_masked_latent = vae.encode(x_masked) # (1, 4, 32, 32)
    
    # Resize mask to latent size
    mask_latent = torch.nn.functional.interpolate(mask, size=(32, 32), mode='nearest')
    
    # Concatenate inputs for DiT
    # (B, 4+1+4, 32, 32)
    dit_input = torch.cat([x_latent, mask_latent, x_masked_latent], dim=1)
    
    # Timestep (t=0 for now, or random)
    t = torch.tensor([0], device=device)
    
    print("DiT Forward...")
    pred_latent = model(dit_input, t) # (1, 4, 32, 32)
    
    # 4. Compute Loss
    loss = criterion(pred_latent, x_latent)
    print(f"Loss: {loss.item()}")
    
    # 5. Decode and Save
    print("Decoding...")
    pred_img = vae.decode(pred_latent)
    
    # Denormalize
    def denorm(tensor):
        return (tensor.detach().cpu().permute(0, 2, 3, 1).numpy() * 0.5 + 0.5).clip(0, 1)
        
    x_disp = denorm(x)[0]
    x_masked_disp = denorm(x_masked)[0]
    pred_disp = denorm(pred_img)[0]
    mask_disp = mask.cpu().permute(0, 2, 3, 1).numpy()[0]
    
    # Save visualization
    os.makedirs('experiments/integration_test', exist_ok=True)
    
    # Concatenate images
    # Resize mask to image size for display
    mask_disp_rgb = np.repeat(mask_disp, 3, axis=2)
    
    combined = np.concatenate([x_disp, mask_disp_rgb, x_masked_disp, pred_disp], axis=1)
    combined = (combined * 255).astype(np.uint8)
    
    cv2.imwrite('experiments/integration_test/result.png', cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
    print("Saved result to experiments/integration_test/result.png")
    
    # Save different mask types for verification
    print("Generating mask samples...")
    for mode in ['random_walk', 'slits', 'grid']:
        m = get_mask(512, 512, mode=mode)
        cv2.imwrite(f'experiments/integration_test/mask_{mode}.png', (m * 255).astype(np.uint8))

if __name__ == "__main__":
    test_integration()
