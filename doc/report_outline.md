# 数字图像处理综合设计报告大纲

## 1. 摘要 (Abstract)
- 简述图像修复（Inpainting）的任务背景。
- 介绍本项目提出的基于 **谱-空协同注意力 (Spectrum-Spatial Synergistic Attention)** 的 DiT 模型。
- 总结核心创新点（S3-Block, 频域损失, 形态学掩膜）及实验效果。

## 2. 引言 (Introduction)
### 2.1 研究背景
- 数字图像修复的应用场景（老照片修复、去水印、物体移除）。
- 现有方法（CNN, GAN, Transformer）的局限性（如纹理模糊、结构扭曲）。
### 2.2 本文工作与贡献
- 提出 S3-Block：结合空域细节与频域全局结构。
- 提出基于形态学的动态掩膜生成策略：模拟真实破损。
- 引入 Focal Frequency Loss：提升高频纹理生成质量。

## 3. 相关工作 (Related Work)
### 3.1 图像修复技术
- 传统方法（PatchMatch, 扩散方程）。
- 深度学习方法（Context Encoder, LaMa, CoModGAN）。
### 3.2 扩散模型与 Transformer
- Diffusion Models (DDPM, LDM)。
- Vision Transformer (ViT) 与 DiT (Diffusion Transformer)。
### 3.3 频域深度学习
- 傅里叶变换在深度学习中的应用（FNet, GFNet）。

## 4. 系统设计与实现 (Methodology)
### 4.1 系统总体架构
- 展示端到端的修复流程（输入 -> 编码 -> DiT处理 -> 解码 -> 后处理）。
### 4.2 数据层：DIP 驱动的掩膜生成
- 随机游走算法 (Random Walk) 原理。
- 形态学膨胀 (Morphological Dilation) 的应用。
### 4.3 模型层：谱-空协同注意力 (S3-Block)
- 空域分支：Window Attention / Global Attention。
- 频域分支：FFT -> Gating -> IFFT 流程与数学原理。
- 自适应融合机制。
### 4.4 优化层：频域约束
- Focal Frequency Loss (FFL) 定义与公式。
- 联合损失函数 ($L_{total} = L_{pixel} + \lambda L_{freq}$).
### 4.5 后处理层：泊松融合
- 泊松方程与梯度域融合原理。

## 5. 实验结果与分析 (Experiments)
### 5.1 实验设置
- 数据集：Places2 / CelebA-HQ。
- 评价指标：PSNR, SSIM, LPIPS, FID。
- 训练参数配置。
### 5.2 对比实验
- 与基线模型（如标准 DiT, UNet-based LDM）的定性与定量对比。
### 5.3 消融实验 (Ablation Study)
- 验证 S3-Block 的有效性（去掉频域分支）。
- 验证 FFL 的有效性（仅用 MSE）。
- 验证形态学掩膜的鲁棒性。
### 5.4 结果展示
- 展示不同破损程度下的修复效果。
- 频域频谱图对比分析。

## 6. 结论与展望 (Conclusion)
- 总结项目成果。
- 分析不足之处（如推理速度、极端大面积缺失的处理）。
- 未来改进方向。

## 7. 参考文献 (References)
