import torch
import torch.nn as nn
import math

class S3Block(nn.Module):
    """
    Spectrum-Spatial Synergistic Attention Block (S3-Block).
    
    Integrates spatial attention (Window/Global) with frequency domain gating
    to capture both local details and global structural information.
    """
    def __init__(self, hidden_size, num_heads=8, mlp_ratio=4.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        
        # 1. Spatial Branch (Standard Self-Attention)
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        
        # 2. Frequency Branch (Global Structure)
        # Input: (B, C, H, W) in freq domain -> Complex
        # We process Real and Imag parts separately but synergistically.
        # Hidden dim in freq MLP: We keep it lightweight.
        freq_dim = hidden_size
        self.freq_mlp = nn.Sequential(
            nn.Conv2d(freq_dim * 2, freq_dim, kernel_size=1), # *2 for Real+Imag
            nn.GELU(),
            nn.Conv2d(freq_dim, freq_dim * 2, kernel_size=1)
        )
        
        # Zero-Initialization for Warm-Start
        # Initialize the last layer of freq_mlp to 0 so it starts as identity/zero contribution
        nn.init.constant_(self.freq_mlp[-1].weight, 0)
        nn.init.constant_(self.freq_mlp[-1].bias, 0)
        
        # 3. Gating Mechanism
        # Learnable gate initialized to 0 (start with pure spatial) or small value
        self.gate = nn.Parameter(torch.zeros(1)) 

        # 4. Feed Forward Network (Standard DiT MLP)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, int(hidden_size * mlp_ratio)),
            approx_gelu(),
            nn.Linear(int(hidden_size * mlp_ratio), hidden_size)
        )
        
        # AdaLN Modulation (Conditioning) - Simplified for this block
        # In full DiT, shift/scale comes from global condition. 
        # Here we assume standard residual block structure for simplicity first.
        # If we need full DiT compliance, we need to accept shift/scale as args.

    def forward(self, x, H, W):
        """
        Args:
            x: (B, L, C) - Flattened tokens
            H, W: Height and Width of the image (in patches)
        """
        B, L, C = x.shape
        assert L == H * W, "Input sequence length must match image dimensions."
        
        # --- Spatial Branch ---
        shortcut = x
        x_norm = self.norm1(x)
        x_spatial, _ = self.attn(x_norm, x_norm, x_norm)
        
        # --- Frequency Branch ---
        # 1. Reshape to 2D Image: (B, H, W, C) -> (B, C, H, W)
        x_img = x_norm.view(B, H, W, C).permute(0, 3, 1, 2)
        
        # 2. FFT (Real -> Complex)
        # Output shape: (B, C, H, W/2 + 1)
        x_fft = torch.fft.rfft2(x_img, norm='ortho')
        
        # 3. View as Real (Stack Real and Imaginary parts)
        # (B, C, H, W/2+1, 2) -> (B, C*2, H, W/2+1)
        x_fft_real = torch.view_as_real(x_fft)
        B, C, H_freq, W_freq, _ = x_fft_real.shape
        x_fft_in = x_fft_real.permute(0, 1, 4, 2, 3).reshape(B, C * 2, H_freq, W_freq)
        
        # 4. MLP Processing in Frequency Domain
        x_freq_processed = self.freq_mlp(x_fft_in)
        
        # 5. Restore Complex
        x_freq_processed = x_freq_processed.view(B, C, 2, H_freq, W_freq).permute(0, 1, 3, 4, 2)
        x_fft_out = torch.view_as_complex(x_freq_processed.contiguous())
        
        # 6. IFFT (Complex -> Real)
        x_freq_img = torch.fft.irfft2(x_fft_out, s=(H, W), norm='ortho')
        
        # 7. Flatten back to tokens
        x_freq = x_freq_img.permute(0, 2, 3, 1).reshape(B, L, C)
        
        # --- Synergistic Fusion ---
        # x = x + Spatial + Gate * Frequency
        # Note: We apply gate to frequency branch to control its influence
        x = shortcut + x_spatial + self.gate * x_freq
        
        # --- FFN ---
        x = x + self.mlp(self.norm2(x))
        
        return x
