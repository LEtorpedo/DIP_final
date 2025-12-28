import torch
import torch.nn as nn
import torch.fft

class FocalFrequencyLoss(nn.Module):
    """
    Focal Frequency Loss.
    
    Computes the distance between the frequency representations of the prediction and target.
    Applies a focal weight to emphasize hard frequencies.
    """
    def __init__(self, loss_weight=1.0, alpha=1.0, patch_factor=1, ave_spectrum=False, log_matrix=False, batch_matrix=False):
        super().__init__()
        self.loss_weight = loss_weight
        self.alpha = alpha
        self.patch_factor = patch_factor
        self.ave_spectrum = ave_spectrum
        self.log_matrix = log_matrix
        self.batch_matrix = batch_matrix

    def forward(self, pred, target):
        """
        Forward pass.
        
        Args:
            pred (torch.Tensor): Predicted image (B, C, H, W).
            target (torch.Tensor): Ground truth image (B, C, H, W).
            
        Returns:
            torch.Tensor: Scalar loss value.
        """
        # 1. Compute 2D FFT
        pred_fft = torch.fft.rfft2(pred, norm='ortho')
        target_fft = torch.fft.rfft2(target, norm='ortho')
        
        # 2. Compute Spectrum (Amplitude)
        # We use stacked real/imag representation for distance or just magnitude?
        # FFL paper usually uses Euclidean distance on complex numbers or magnitude.
        # Let's use Euclidean distance on the complex tensor (equivalent to distance on real/imag parts).
        
        # Calculate diff
        diff = pred_fft - target_fft
        
        # Loss = |P - T|^2
        # But we need the focal weight.
        # Weight = |P - T|^alpha (normalized)
        
        # Spectrum magnitude for weighting
        # We want to emphasize frequencies where the error is large?
        # Or emphasize high frequencies?
        # Original FFL: w(u,v) = |F_p(u,v) - F_t(u,v)|^alpha
        
        # Compute magnitude of the difference
        diff_abs = torch.abs(diff) # (B, C, H, W)
        
        # Focal Weight
        # Normalize weight to be in a reasonable range?
        # The paper suggests just using the diff_abs raised to alpha.
        weight = diff_abs ** self.alpha
        
        # Weighted Loss
        # Loss = Weight * |Diff|^2
        # Since Weight = |Diff|^alpha, Loss = |Diff|^(2+alpha)
        # Wait, if alpha > 0, we emphasize hard examples (large diff).
        
        loss = weight * (diff_abs ** 2)
        
        return loss.mean() * self.loss_weight
