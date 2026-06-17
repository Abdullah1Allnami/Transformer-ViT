# 👁️ ViT-MNIST: Vision Transformer from Scratch with Attention Explorer

A raw PyTorch implementation of the **Vision Transformer (ViT)** architecture built from the ground up (without using `timm` or pre-built transformer libraries), trained to classify MNIST handwritten digits, and paired with interactive visualization dashboards.

This project includes a **Flask Web API & UI** and a **Streamlit Explorer Application** that visualizes the model's inner workings in real time: patch embedding decompositions, multi-head self-attention maps, and **Attention Rollout** overlays.

---

## 🎥 Project Demo Video

Below is a demonstration showing the interactive dashboards, digit selector, patch decompositions, and real-time self-attention heatmaps:

https://github.com/user-attachments/assets/cd471206-e531-493d-baf6-2fb5d986b70c

*(If the video does not play automatically in your browser, you can access it directly [here](https://github.com/user-attachments/assets/cd471206-e531-493d-baf6-2fb5d986b70c).)*

---

## 📈 Model Performance & Accuracy

The custom Vision Transformer model was trained on the MNIST dataset for **10 epochs** using Kaggle's GPU accelerator. It achieved an outstanding **97.91% Validation Accuracy** with a highly compact architecture.

### Training Progression Log

| Epoch | Training Loss | Training Accuracy | Validation Loss | Validation Accuracy | Status / Checkpoint |
| :---: | :-----------: | :---------------: | :-------------: | :-----------------: | :------------------ |
|   1   |    0.9834     |      65.11%       |     0.2989      |       90.67%        | Saved Best Checkpoint |
|   2   |    0.3098     |      89.94%       |     0.1620      |       94.92%        | Saved Best Checkpoint |
|   3   |    0.2055     |      93.59%       |     0.1199      |       96.32%        | Saved Best Checkpoint |
|   4   |    0.1690     |      94.69%       |     0.1045      |       96.80%        | Saved Best Checkpoint |
|   5   |    0.1377     |      95.69%       |     0.0934      |       97.28%        | Saved Best Checkpoint |
|   6   |    0.1216     |      96.07%       |     0.0948      |       97.24%        | -                   |
|   7   |    0.1114     |      96.45%       |     0.0767      |       97.64%        | Saved Best Checkpoint |
|   8   |    0.1010     |      96.80%       |     0.0780      |       97.59%        | -                   |
|   9   |    0.0951     |      96.89%       |     0.0755      |       97.72%        | Saved Best Checkpoint |
|  **10** |  **0.0869**   |    **97.26%**     |   **0.0634**    |     **97.91%**      | **Saved Best Checkpoint** |

### Hyperparameter Configurations

To classify $28 \times 28$ grayscale images efficiently, the model utilizes the following hyperparameter settings defined in `train.py` and `trainingWorkflow.ipynb`:

* **Image Size**: $28 \times 28$ pixels
* **Patch Size ($P$)**: $4 \times 4$ pixels (resulting in a grid of $7 \times 7 = 49$ patches)
* **Input Channels ($C$)**: 1 (Grayscale)
* **Embedding Dimension ($D$)**: $64$ (size of the projected patch vector space)
* **Number of Transformer Layers (Depth)**: $4$ encoder blocks
* **Number of Attention Heads ($H$)**: $4$ heads per layer
* **MLP Hidden Dimension**: $128$ (Feed-forward network expansion factor)
* **Dropout Rate**: $0.1$
* **Optimizer**: `AdamW` (Learning Rate = $1 \times 10^{-3}$, Weight Decay = $1 \times 10^{-4}$)
* **Loss Function**: Cross-Entropy Loss

---

## 🧠 Core AI & Architecture Details

Unlike traditional Convolutional Neural Networks (CNNs) that process images through local receptive fields (local pixels), the **Vision Transformer (ViT)** handles images as sequential token streams. Below is the mathematical and architectural pipeline implemented in [model.py](file:///Users/abdullahsaeed/Documents/Done%20Projects/Transformer-ViT/model.py):

```
       Input Image (28x28) 
              │
              ▼ [Patch Embedding Projection: Conv2D stride=4, kernel=4]
       49 Flattened Patches (Shape: 49 x 16)
              │
              ▼ [Linear Projection to Dimension D (64) + Prepend Learnable CLS Token]
       Token Embeddings (Shape: 50 x D)
              │
              ▼ [Add 1D Learnable Positional Embeddings]
       Transformer Inputs (Shape: 50 x D)
              │
              ├─────────────────────────────────────────┐
              ▼                                         │
       [Transformer Encoder Block x 4]                  │ (Sequential Loop)
         ├── LayerNorm & Multi-Head Self-Attention       │
         ├── Residual Additions & Dropout               │
         └── LayerNorm & Feed-Forward MLP (GELU)        │
              ▲─────────────────────────────────────────┘
              │
              ▼ [Extract CLS token at index 0]
       CLS Token Output Vector (Shape: 1 x D)
              │
              ▼ [Linear Classification Head]
       Class Probabilities (10 classes: digits 0-9)
```

### 1. Patch Embedding & Linear Projection
The 2D image $x \in \mathbb{R}^{H \times W \times C}$ is split into non-overlapping patches $x_p \in \mathbb{R}^{N \times (P^2 \cdot C)}$, where $N = \frac{HW}{P^2}$ is the number of patches. 
In our implementation, this is mathematically accomplished via a 2D Convolutional layer:
$$\text{Projection} = \text{Conv2D}(\text{in\_channels}=1, \text{out\_channels}=64, \text{kernel\_size}=4, \text{stride}=4)$$
A learnable classification token $x_{class}$ (CLS token) is prepended to the patches. To preserve spatial positions, learnable 1D positional embeddings $E_{pos}$ are added to the sequence:
$$z_0 = [x_{class}; x_p^1 E; x_p^2 E; \dots; x_p^N E] + E_{pos}$$

### 2. Multi-Head Self-Attention (MHSA)
Inside the Transformer blocks, the input representation is projected into Queries ($Q$), Keys ($K$), and Values ($V$) vectors using learnable weight matrices:
$$Q = XW_Q, \quad K = XW_K, \quad V = XW_V$$
Self-attention calculates similarity scores between queries and keys. The scores are scaled by the square root of the head dimension ($d_k = \frac{D}{H}$) and normalized using a Softmax function:
$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
This allows every patch to dynamically "attend" to every other patch in the image, capturing global relationships instantly.

### 3. Transformer Encoder Block
Each of the 4 layers in our model implements:
$$z'_l = \text{MHSA}(\text{LN}(z_{l-1})) + z_{l-1}$$
$$z_l = \text{MLP}(\text{LN}(z'_l)) + z'_l$$
where $\text{LN}$ represents Layer Normalization and $\text{MLP}$ is a multi-layer feedforward network with a **GELU** non-linear activation.

---

## 🔍 Attention Rollout Visualization

To visualize what the Vision Transformer is focusing on during classification, we implement the **Attention Rollout** algorithm (introduced by Abnar & Zuidema, 2020) in [utils.py](file:///Users/abdullahsaeed/Documents/Done%20Projects/Transformer-ViT/utils.py). 

### How Attention Rollout works:
1. **Head Fusion**: Attention matrices from multiple heads in a layer are averaged (or combined using `max`/`min`) to form a single layer-wise attention matrix $A_{layer}$.
2. **Residual Connection Adjustment**: To account for residual connections in the encoder blocks, we add an identity matrix $I$ to the attention weights:
   $$A_{adj} = 0.5 \cdot A_{layer} + 0.5 \cdot I$$
3. **Weight Normalization**: Normalizes rows of the adjusted attention map so they sum to 1.
4. **Layer Multiplication**: Attention matrices are multiplied recursively across all layers to track the flow of information:
   $$R^{(l)} = A_{adj}^{(l)} \times R^{(l-1)}, \quad \text{where } R^{(0)} = I$$
5. **Mapping Class Token**: We extract the class token's attention weights relative to all other patch tokens (row index 0, columns 1 to $N$), reshape them into a $7 \times 7$ grid, apply bilinear interpolation to upscale it to $28 \times 28$, and overlay it as a heatmap onto the input image.

---

## 📁 Repository Structure

```
├── checkpoints/
│   ├── vit_model.pth          # Saved PyTorch model weights (97.91% validation accuracy)
│   └── README.md              # Checkpoint specification file
├── data/                      # Auto-created directory containing downloaded MNIST dataset
├── templates/
│   └── index.html             # HTML frontend for Flask App (ViT Visualizer dashboard)
├── static/                    # CSS, JS, and asset files for the Flask frontend
├── app.py                     # Flask Server & Web API endpoints
├── streamlit_app.py           # Streamlit Dashboard & Educational Playground
├── model.py                   # PyTorch implementation of the Vision Transformer
├── train.py                   # Python training pipeline for MNIST
├── utils.py                   # Help utilities (patch splitter, rollout calculator, overlay plotters)
├── trainingWorkflow.ipynb     # Jupyter Notebook documenting the Kaggle training workflow
├── run.sh                     # Bash script to start the applications
├── environment.yml            # Conda environment configuration file
└── README.md                  # This file
```

---

## 🚀 Getting Started

### 1. Environment Setup
Create and activate the virtual environment using the provided `environment.yml` configuration:

```bash
# Create the conda environment
conda env create -f environment.yml

# Activate the environment
conda activate vit_env
```

### 2. Run the Interactive Dashboards
You can launch either the **Flask Web App** or the **Streamlit Explorer** using the provided `run.sh` script or directly with python.

#### Using `run.sh`:
```bash
# Make the run script executable
chmod +x run.sh

# Run the Flask App (starts on http://127.0.0.1:5003)
./run.sh flask

# Run the Streamlit Dashboard (starts on http://127.0.0.1:8501)
./run.sh streamlit
```

#### Running Directly:
```bash
# Direct Flask run
python app.py

# Direct Streamlit run
streamlit run streamlit_app.py
```

### 3. Model Training
If you want to train the model yourself or experiment with different hyperparameters:

```bash
# Run training with default configurations (5 epochs)
python train.py --epochs 10 --batch-size 128 --lr 0.001

# Run a pipeline validation dry-run
python train.py --dry-run
```

---

## 💡 Acknowledgments & References
* **ViT Paper**: Dosovitskiy et al., *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"*, [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
* **Attention Rollout Paper**: Samira Abnar, Willem Zuidema, *"Quantifying Attention Flow in Transformers"*, [arXiv:2005.00928](https://arxiv.org/abs/2005.00928)
* **Dataset**: MNIST handwritten digits dataset.