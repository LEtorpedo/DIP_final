# Spectrum-Spatial Synergistic Attention for Image Inpainting
## Digital Image Processing - Final Project

### 📖 Overview
This project presents a novel **Spectrum-Spatial Synergistic Attention (S3-Attention)** mechanism integrated into a Diffusion Transformer (DiT) framework. By synergizing spatial window attention with global frequency-domain gating, our model effectively restores both high-frequency textures and low-frequency global structures in damaged images.

This work is designed for the **Digital Image Processing (DIP)** course, demonstrating a comprehensive application of:
-   **Morphological Processing**: Dynamic mask generation (Random Walk, Dilation).
-   **Frequency Domain Analysis**: FFT-based attention gating and Focal Frequency Loss.
-   **Generative Modeling**: Latent Diffusion Models (LDM) with DiT backbone.
-   **Gradient Domain Processing**: Poisson blending for seamless post-processing.

### ✨ Key Features
1.  **S3-Block (Spectrum-Spatial Synergistic Block)**:
    -   **Spatial Branch**: Captures local details using Windowed Multi-Head Self-Attention.
    -   **Frequency Branch**: Captures global structure via FFT -> MLP -> IFFT, explicitly preserving phase information.
    -   **Adaptive Gating**: Learnable fusion of spatial and frequency features.
2.  **Advanced Mask Generation**:
    -   **Bezier Slits**: Simulates scratches and thin cracks.
    -   **Grid/Fence Masks**: Tests the model's ability to recover periodic structures (Frequency domain advantage).
    -   **LaMa-style Irregular Masks**: Random walks with morphological dilation.
3.  **Focal Frequency Loss (FFL)**:
    -   Optimizes the model in the spectral domain to reduce blurriness and improve texture fidelity.

### 🛠️ Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/yourusername/DIP_final.git
    cd DIP_final
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

### 🚀 Usage

#### 1. Data Preparation
For local debugging, we provide a script to download a "Mini-Places" dataset:
```bash
python scripts/setup_mini_places.py --num_train 100 --num_val 20
```
For full training, please download the **Places365-Standard** dataset and configure the path in `src/data/config.py`.

#### 2. Integration Test
Verify the entire pipeline (Data -> VAE -> DiT -> Loss):
```bash
python scripts/test_integration.py
```
Results will be saved to `experiments/integration_test/`.

#### 3. Training (Coming Soon)
```bash
python src/train.py --config configs/dit_small.yaml
```

### 📂 Project Structure
```
DIP_final/
├── src/
│   ├── models/
│   │   ├── s3_block.py     # Core Innovation: S3-Attention
│   │   ├── dit.py          # Diffusion Transformer Backbone
│   │   └── vae.py          # VAE Wrapper
│   ├── data/
│   │   ├── mask_gen.py     # Advanced Mask Generation
│   │   └── dataset.py      # Data Loading
│   └── utils/
│       └── losses.py       # Focal Frequency Loss
├── scripts/                # Utility scripts (Setup, Test)
├── doc/                    # Documentation & Reports
└── experiments/            # Outputs & Logs
```

### 💻 Compute Requirements
-   **Local Debugging**: RTX 3060 / 4060 (8GB+ VRAM) recommended.
-   **Full Training**: A100 (80GB) or multiple V100s recommended for 512x512 resolution.

### 👥 Team
-   **Member 1**: [Name] - Model Design & Implementation
-   **Member 2**: [Name] - Data Pipeline & Experiments
