# 基于谱-空协同注意力的图像修复系统
## 数字图像处理 (DIP) - 期末综合设计

### 📖 项目概述
本项目提出了一种集成在扩散 Transformer (DiT) 框架中的 **谱-空协同注意力 (Spectrum-Spatial Synergistic Attention, S3-Attention)** 机制。通过协同空域窗口注意力与频域全局门控，该模型能够有效恢复受损图像的高频纹理和低频全局结构。

本项目旨在满足 **数字图像处理 (DIP)** 课程的综合设计要求，综合运用了以下技术：
-   **形态学处理**: 动态掩膜生成（随机游走、膨胀）。
-   **频域分析**: 基于 FFT 的注意力门控与 Focal Frequency Loss。
-   **生成式建模**: 基于 DiT 骨干的潜在扩散模型 (LDM)。
-   **梯度域处理**: 泊松融合 (Poisson Blending) 用于后处理。

### ✨ 核心特性
1.  **S3-Block (谱-空协同模块)**:
    -   **空域分支**: 使用窗口多头自注意力捕捉局部细节。
    -   **频域分支**: 通过 FFT -> MLP -> IFFT 捕捉全局结构，显式保留相位信息。
    -   **自适应门控**: 可学习的空域与频域特征融合。
2.  **高级掩膜生成**:
    -   **贝塞尔裂缝 (Bezier Slits)**: 模拟划痕和细微裂纹。
    -   **栅栏遮挡 (Grid/Fence)**: 测试模型恢复周期性结构的能力（频域方法的优势）。
    -   **LaMa 风格不规则掩膜**: 随机游走叠加形态学膨胀。
3.  **Focal Frequency Loss (FFL)**:
    -   在频谱域优化模型，减少模糊，提升纹理保真度。

### 🛠️ 安装指南

1.  **克隆仓库**:
    ```bash
    git clone https://github.com/yourusername/DIP_final.git
    cd DIP_final
    ```

2.  **安装依赖**:
    ```bash
    pip install -r requirements.txt
    ```

### 🚀 使用说明

#### 1. 数据准备
用于本地调试，我们提供了一个脚本下载 "Mini-Places" 数据集：
```bash
python scripts/setup_mini_places.py --num_train 100 --num_val 20
```
如需完整训练，请下载 **Places365-Standard** 数据集并在 `src/data/config.py` 中配置路径。

#### 2. 集成测试
验证全链路 (Data -> VAE -> DiT -> Loss)：
```bash
python scripts/test_integration.py
```
结果将保存至 `experiments/integration_test/`。

#### 3. 训练 (即将推出)
```bash
python src/train.py --config configs/dit_small.yaml
```

### 📂 项目结构
```
DIP_final/
├── src/
│   ├── models/
│   │   ├── s3_block.py     # 核心创新: S3-Attention
│   │   ├── dit.py          # Diffusion Transformer 骨干
│   │   └── vae.py          # VAE 封装
│   ├── data/
│   │   ├── mask_gen.py     # 高级掩膜生成
│   │   └── dataset.py      # 数据加载
│   └── utils/
│       └── losses.py       # Focal Frequency Loss
├── scripts/                # 工具脚本 (Setup, Test)
├── doc/                    # 文档与报告
└── experiments/            # 输出与日志
```

### 💻 算力要求
-   **本地调试**: 推荐 RTX 3060 / 4060 (8GB+ VRAM)。
-   **完整训练**: 推荐 A100 (80GB) 或多卡 V100，以支持 512x512 分辨率。

### 👥 团队成员
-   **成员 1**: [姓名] - 模型设计与实现
-   **成员 2**: [姓名] - 数据流水线与实验
