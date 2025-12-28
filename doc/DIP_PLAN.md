# 实验名称：基于**谱-空协同注意力 (Spectrum-Spatial Synergistic Attention)** 的 DiT 图像修复系统

#### 系统总体架构图（PPT 核心页）
将系统划分为 4 个层次，层层递进，体现“综合设计”的深度。

```mermaid
graph TD
    subgraph Layer1 [Layer 1: DIP驱动的数据引擎]
    A[原始图像 HQ Images] --> B[形态学掩膜生成器]
    B --> C{掩膜增强}
    C -->|膨胀/随机游走| D[复杂破损Mask]
    A & D --> E[Masked Image]
    end

    subgraph Layer2 [Layer 2: 谱-空双流 DiT 核心网络]
    E --> F["VAE Encoder (Latent Space)"]
    F --> G[DiT Patchify]
    G --> H[核心创新: S3-Block]
    H -->|Stream 1: Spatial| I["Window Attention (局部细节)"]
    H -->|Stream 2: Frequency| J["FFT -> Gating -> IFFT (全局结构)"]
    I & J --> K["Adaptive Fusion (自适应融合)"]
    K --> L[VAE Decoder]
    end

    subgraph Layer3 [Layer 3: 频域约束的优化目标]
    L --> M[预测图像]
    M & A --> N[Loss 计算]
    N --> O["L2 Loss (空域)"]
    N --> P["Focal Frequency Loss (频域约束)"]
    end

    subgraph Layer4 [Layer 4: 物理一致性后处理]
    L --> Q["Poisson Blending (梯度一致性)"]
    Q --> R[最终结果]
    end
```

#### Layer 1: 数据层 - DIP 传统的极致应用
**目标：** 利用传统数字图像处理技术，生成高难度的训练数据，体现“综合”二字。
*   **输入：** CelebA-HQ (人脸) 或 Places2 (风景)。建议选 **Places2**，因为建筑物的重复纹理最能体现你频域算法的优势。
*   **关键 DIP 技术（Mask 生成）：**
    *   **随机游走算法 (Random Walk)：** 生成像墨水泼洒一样的自然不规则孔洞，而不是死板的矩形。
    *   **形态学操作 (Morphology)：** 对生成的 Mask 进行 `cv2.dilate` (膨胀)，确保没有细小的孤立噪点，模拟真实的破损。
*   **代码策略：** 写一个 `data_loader.py`，在线（On-the-fly）生成 Mask，不要存硬盘，效率更高。

#### Layer 2: 模型层 - 核心创新 (The Novelty)
**目标：** 参考 AlphaFold 3 和 LaMa，实现频空双流。
**基座代码：** 强烈建议基于 `facebookresearch/DiT` (PyTorch)。它结构清晰，修改容易。

**核心修改点：替换 DiT Block**
你需要重写 `models.py` 中的 `DiTBlock`。
*   **原版：** `Self-Attention -> LayerNorm -> MLP`
*   **新版 (S3-Block)：**
    ```python
    class S3Block(nn.Module):
        def __init__(self, hidden_size):
            # 1. 空域分支 (保留原版强大的局部能力)
            self.spatial_attn = MultiHeadAttention(hidden_size)
            
            # 2. 频域分支 (你的创新)
            # 逻辑：FFT -> 频域滤波(MLP) -> IFFT
            # 这里不需要很复杂，重点是让网络看到全图的频率信息
            self.freq_mlp = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2, dtype=torch.complex64),
                nn.GELU(),
                nn.Linear(hidden_size // 2, hidden_size, dtype=torch.complex64)
            )
            
            # 3. 融合门控 (参考 AlphaFold 的 Pairformer 更新机制)
            self.gate = nn.Parameter(torch.tensor([0.5])) # 可学习的权重
    
        def forward(self, x): # x shape: (Batch, Seq_Len, Dim)
            # A. 空域流
            x_spatial = self.spatial_attn(x)
            
            # B. 频域流 (关键实现)
            # 需要先还原成 2D 图片形状进行 FFT
            H = W = int(math.sqrt(x.shape[1])) 
            x_img = x.view(B, H, W, C).permute(0, 3, 1, 2)
            
            # FFT 变换 (利用 PyTorch 的 fft 库)
            x_fft = torch.fft.rfft2(x_img, norm='ortho')
            
            # 在频域做操作 (全局上下文混合)
            # 注意：这里需要处理复数。简单做法是把实部虚部 concat 或者用 complex layer
            x_fft_feat = self.freq_mlp(x_fft) 
            
            # IFFT 逆变换
            x_freq = torch.fft.irfft2(x_fft_feat, s=(H, W), norm='ortho')
            x_freq = x_freq.permute(0, 2, 3, 1).flatten(1, 2)
            
            # C. 融合
            return x + self.gate * x_spatial + (1 - self.gate) * x_freq
    ```

#### Layer 3: 优化层 - 训练策略
**目标：**引入频域 Loss 提升锐度。

*   **Loss 函数创新：**
    *   不要只用 `MSE Loss`。
    *   引入 **Focal Frequency Loss (FFL)**。
    *   *原理：* `FFL = || FFT(Pred) - FFT(Target) ||^2`。
    *   *作用：* 强迫网络去拟合高频信息，让生成的纹理不模糊。
*   **训练配置：**
    *   Resolution: 256x256 (一周时间跑 512 可能有点赶，256 足够展示原理)。
    *   Batch Size: A100 80G 可以开到 64 或 128，极大加速收敛。
    *   Precision: 开启 `fp16` 或 `bf16`。

#### Layer 4: 后处理层 - 工程落地的闭环
**目标：** 解决生成图片与原图接缝处的微小色差（这是 Inpainting 的通病）。
*   **泊松融合 (Poisson Blending)：**
    *   不要只调用 `cv2.seamlessClone`。
    *   在报告中写出泊松方程的公式：$\Delta f = \text{div}(\mathbf{v})$。
    *   解释：我们利用生成图的**梯度场**，但在边界处强制通过 Dirichlet 边界条件约束，使其颜色自然过渡。

