import torch
import torch.nn as nn

class VAE(nn.Module):
    """
    Wrapper for Stable Diffusion VAE.
    """
    def __init__(self, model_id="stabilityai/sd-vae-ft-mse", device="cuda"):
        super().__init__()
        try:
            from diffusers import AutoencoderKL
            self.vae = AutoencoderKL.from_pretrained(model_id).to(device)
        except ImportError:
            print("Error: diffusers library not found. Please install it.")
            self.vae = None
        except Exception as e:
            print(f"Error loading VAE: {e}")
            self.vae = None
            
        if self.vae:
            self.vae.eval()
            for param in self.vae.parameters():
                param.requires_grad = False

    def encode(self, x):
        """
        Encode image to latent.
        x: (B, 3, H, W) -> (B, 4, H/8, W/8)
        """
        if self.vae is None:
            return torch.zeros(x.shape[0], 4, x.shape[2]//8, x.shape[3]//8).to(x.device)
            
        with torch.no_grad():
            # VAE expects input in [-1, 1]
            posterior = self.vae.encode(x).latent_dist
            latents = posterior.sample() * 0.18215
        return latents

    def decode(self, latents):
        """
        Decode latent to image.
        latents: (B, 4, H, W) -> (B, 3, H*8, W*8)
        """
        if self.vae is None:
            return torch.zeros(latents.shape[0], 3, latents.shape[2]*8, latents.shape[3]*8).to(latents.device)

        with torch.no_grad():
            latents = latents / 0.18215
            image = self.vae.decode(latents).sample
        return image
