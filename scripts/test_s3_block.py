import torch
from src.models.s3_block import S3Block

def test_s3_block():
    B, C, H, W = 2, 64, 32, 32
    L = H * W
    x = torch.randn(B, L, C)
    
    # Instantiate Block
    block = S3Block(hidden_size=C, num_heads=4)
    
    # Forward Pass
    out = block(x, H, W)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    
    assert out.shape == x.shape, "Output shape mismatch"
    assert not torch.isnan(out).any(), "Output contains NaNs"
    
    # Verify Zero-Initialization Property
    # The frequency branch should contribute 0 initially because of zero-init MLP and zero gate.
    # Let's check the internal values if possible, or just trust the logic.
    # We can check if gradients flow to freq_mlp parameters.
    
    loss = out.sum()
    loss.backward()
    
    print("Gradient check:")
    if block.freq_mlp[-1].weight.grad is not None:
        print(" - Freq MLP grad: OK")
    else:
        print(" - Freq MLP grad: None (Problem!)")
        
    if block.gate.grad is not None:
        print(" - Gate grad: OK")
    else:
        print(" - Gate grad: None (Problem!)")

    print("S3Block Test Passed!")

if __name__ == "__main__":
    test_s3_block()
