import streamlit as st
import torch
import torchvision
from torchvision import datasets, transforms
import numpy as np
from matplotlib.figure import Figure
from PIL import Image
import os

from model import VisionTransformer
from utils import get_patches, plot_patches, compute_rollout, get_attention_map, overlay_attention_map

# 1. Page Configuration & Custom CSS Styles
st.set_page_config(
    page_title="ViT Explorer | Vision Transformer from Scratch",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styles for glassmorphism look
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #1f2937;
        border-radius: 4px 4px 0px 0px;
        color: #9ca3af;
        padding-left: 16px;
        padding-right: 16px;
        border-bottom: none;
    }
    .stTabs [aria-selected="true"] {
        background-color: #3b82f6;
        color: #ffffff;
        font-weight: bold;
    }
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 20px;
        backdrop-filter: blur(10px);
        margin-bottom: 20px;
    }
    .highlight {
        color: #3b82f6;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# 2. Cached Helper functions
@st.cache_resource
def load_mnist_test_dataset():
    """
    Downloads and caches the MNIST test set.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    os.makedirs("./data", exist_ok=True)
    dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    return dataset

# Setup Device
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

def get_trained_model(checkpoint_path, patch_size=4, embed_dim=64, depth=4, num_heads=4, mlp_dim=128):
    """
    Loads a model from checkpoint or returns a randomly initialized model.
    """
    model = VisionTransformer(
        img_size=28,
        patch_size=patch_size,
        in_channels=1,
        num_classes=10,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_dim=mlp_dim,
        dropout=0.0
    )
    
    loaded = False
    acc = 0.0
    epoch = 0
    
    if os.path.exists(checkpoint_path):
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            # Recreate model with checkpoint hyperparams if present
            hp = checkpoint.get('hyperparameters', {})
            if hp:
                model = VisionTransformer(
                    img_size=28,
                    patch_size=hp.get('patch_size', patch_size),
                    in_channels=1,
                    num_classes=10,
                    embed_dim=hp.get('embed_dim', embed_dim),
                    depth=hp.get('depth', depth),
                    num_heads=hp.get('num_heads', num_heads),
                    mlp_dim=hp.get('mlp_dim', mlp_dim),
                    dropout=0.0
                )
            model.load_state_dict(checkpoint['model_state_dict'])
            acc = checkpoint.get('val_acc', 0.0)
            epoch = checkpoint.get('epoch', 0)
            loaded = True
        except Exception as e:
            st.error(f"Error loading checkpoint: {e}")
            
    model = model.to(device)
    model.eval()
    return model, loaded, acc, epoch

# Title Banner
st.title("👁️ Vision Transformer (ViT) Visual Explorer")
st.markdown("Discover how Self-Attention, Patch Embeddings, and Transformer Encoders process visual data from scratch in PyTorch.")

# Tabs
tab1, tab2 = st.tabs([
    "💡 How ViT Works",
    "🎨 Interactive Visualization Playground"
])

# Define default paths
CHECKPOINT_PATH = "checkpoints/vit_model.pth" if os.path.exists("checkpoints/vit_model.pth") else "vit_model.pth"

# ================= TAB 1: HOW IT WORKS =================
with tab1:
    st.header("Understanding the Vision Transformer (ViT) Architecture")
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.markdown(r"""
        In 2020, Google introduced the Vision Transformer (ViT) in the paper *"An Image is Worth 16x16 Words"*. 
        Instead of using traditional Convolutional Neural Networks (CNNs), ViT applies the standard Transformer architecture 
        (originally designed for natural language processing) directly to sequences of image patches.
        
        ### Key Concepts Learned in this Project:
        
        1. <span class="highlight">Patch Embeddings</span>:
           Transformers take 1D sequences of tokens (words). To do this with an image:
           - The 2D image of shape $(H, W, C)$ is divided into a grid of patches of shape $(P, P, C)$.
           - Each patch is flattened into a vector of size $P^2 \cdot C$ and projected linearly to dimension $D$.
           - A learnable **Class Token (CLS)** is prepended to the sequence, and **1D Positional Embeddings** are added.
        
        2. <span class="highlight">Multi-Head Self-Attention (MHSA)</span>:
           Unlike CNNs, which have a local receptive field (looking at neighboring pixels), Self-Attention allows every patch to communicate with every other patch in the image regardless of distance.
           - We project embeddings into **Queries (Q)**, **Keys (K)**, and **Values (V)**.
           - Attention scores: $\text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$.
        
        3. <span class="highlight">Transformer Encoders & Classifier</span>:
           Blocks of Layer Normalization, MHSA, and Multi-Layer Perceptrons (MLP) process the sequence. 
           The final classifier head reads the representation of the CLS token to predict the digit class.
        """, unsafe_allow_html=True)
        
    with col_b:
        st.subheader("Interactive Architecture Overview")
        st.info("Here is the visual pipeline of how data flows through the Vision Transformer:")
        
        # Simple text representation of the pipeline
        st.code("""
Input Image (28x28) 
       │
       ▼ [Split into patches, e.g., 7x7 grid of 4x4 patches]
Flattened Patches (Shape: 49 x 16)
       │
       ▼ [Linear Projection + Positional Embeddings + CLS Token]
Token Embeddings (Shape: 50 x D)
       │
       ▼
[Transformer Encoder Block x Depth] ────┐
  ├── LayerNorm                          │ (Loop for L layers)
  ├── Multi-Head Self-Attention          │
  ├── Residual Connections               │
  └── MLP (Feed-Forward Neural Net) ◄───┘
       │
       ▼ [Extract CLS token at index 0]
CLS Token Output Representation (Shape: 1 x D)
       │
       ▼ [Linear Classification Head]
Class Probabilities (0-9 digits)
        """, language="text")

# ================= TAB 2: INTERACTIVE PLAYGROUND =================
with tab2:
    # Check model loading status
    model, loaded, acc, epoch = get_trained_model(CHECKPOINT_PATH)
    
    st.subheader("Model Status")
    if loaded:
        st.success(f"Loaded trained ViT checkpoint from `vit_model.pth` (Epoch: {epoch}, Val Accuracy: {acc:.2f}%)")
    else:
        st.warning("No trained checkpoint found (`vit_model.pth` not found). Running inference with a randomly initialized model. You can train the model from your terminal using: python train.py")

    st.markdown("---")
    
    # 2-column playground layout
    col_play1, col_play2 = st.columns([1, 2])
    
    # Column 1: Image Selection / Custom Upload
    with col_play1:
        st.subheader("1. Input Selector")
        input_mode = st.radio("Choose Input Method:", ["Select Random MNIST Digit", "Upload Custom Image"])
        
        img_tensor = None
        label = None
        
        if input_mode == "Select Random MNIST Digit":
            try:
                mnist_dataset = load_mnist_test_dataset()
                
                # Interactive button to pick a random index
                if 'rand_idx' not in st.session_state:
                    st.session_state.rand_idx = 0
                    
                if st.button("🔄 Pick Another Random Digit"):
                    st.session_state.rand_idx = np.random.randint(0, len(mnist_dataset))
                    
                img_tensor, label = mnist_dataset[st.session_state.rand_idx]
                st.write(f"Selected index: **{st.session_state.rand_idx}** | True Digit: **{label}**")
                
            except Exception as e:
                st.error(f"Failed to load MNIST dataset: {e}")
                
        else:
            uploaded_file = st.file_uploader("Upload an image file (PNG/JPG/JPEG):", type=["png", "jpg", "jpeg"])
            if uploaded_file is not None:
                try:
                    # Convert to grayscale, resize to 28x28, and normalize
                    pil_img = Image.open(uploaded_file).convert('L').resize((28, 28))
                    # Convert to tensor and normalize to MNIST standard range
                    img_np = np.array(pil_img) / 255.0
                    img_tensor = torch.tensor(img_np, dtype=torch.float32).unsqueeze(0)
                    # Normalize using standard MNIST values
                    img_tensor = (img_tensor - 0.1307) / 0.3081
                    st.image(pil_img, caption="Resized Uploaded Image (28x28)", width=150)
                except Exception as e:
                    st.error(f"Error processing uploaded image: {e}")
            else:
                st.info("Upload an image to test!")

        if img_tensor is not None:
            # Display Original Image nicely
            fig_orig = Figure(figsize=(3, 3))
            ax_orig = fig_orig.subplots()
            # Denormalize image for correct display
            img_disp = img_tensor.squeeze().cpu().numpy()
            img_disp = (img_disp * 0.3081) + 0.1307
            
            ax_orig.imshow(img_disp, cmap='gray', vmin=0, vmax=1)
            ax_orig.axis('off')
            st.pyplot(fig_orig)
            
            # Setup visualization parameters
            st.markdown("### Visualization Options")
            patch_size = model.patch_embed.patch_size
            st.write(f"Model Patch Size: **{patch_size}x{patch_size}** (Total {(28//patch_size)**2} Patches)")
            
            head_fusion = st.selectbox("Head Fusion Method:", ["mean", "max", "min"], index=0, 
                                     help="How attention maps from multiple heads are fused.")
            
            discard_ratio = st.slider("Attention Pruning Ratio:", min_value=0.0, max_value=0.9, value=0.1, step=0.05,
                                    help="Discard the lowest percentage of attention weights to isolate focus points.")
            
            overlay_alpha = st.slider("Heatmap Overlay Alpha (Transparency):", min_value=0.0, max_value=1.0, value=0.6, step=0.1)

    # Column 2: Visualizations and Inference Predictions
    with col_play2:
        if img_tensor is not None:
            st.subheader("2. Model Predictions & Self-Attention Output")
            
            # Run Model Inference
            # Input needs to be (B, C, H, W)
            input_batch = img_tensor.unsqueeze(0).to(device)
            
            with torch.no_grad():
                outputs, attentions = model(input_batch, return_attn=True)
                probabilities = torch.softmax(outputs, dim=1).squeeze().cpu().numpy()
                predicted_class = probabilities.argmax()
                
            # Render predictions
            col_pred, col_label = st.columns(2)
            with col_pred:
                pred_color = "green" if (label is None or predicted_class == label) else "red"
                st.markdown(f"Predicted Digit: <span style='font-size: 24px; color: {pred_color}; font-weight: bold;'>{predicted_class}</span>", unsafe_allow_html=True)
            with col_label:
                if label is not None:
                    st.markdown(f"True Digit: <span style='font-size: 24px; color: #3b82f6; font-weight: bold;'>{label}</span>", unsafe_allow_html=True)
                    
            # Bar Chart for Class Probabilities
            fig_bar = Figure(figsize=(6, 2))
            fig_bar.patch.set_facecolor('#0e1117')
            ax_bar = fig_bar.subplots()
            ax_bar.set_facecolor('#1f2937')
            
            classes = list(range(10))
            bars = ax_bar.bar(classes, probabilities, color='#3b82f6')
            
            # Highlight the prediction
            bars[predicted_class].set_color('#10b981' if (label is None or predicted_class == label) else '#ef4444')
            
            ax_bar.set_xticks(classes)
            ax_bar.set_xticklabels(classes, color='white')
            ax_bar.set_yticklabels([]) # Hide probability numbers for simple layout
            ax_bar.tick_params(colors='white')
            ax_bar.spines['bottom'].set_color('white')
            ax_bar.spines['left'].set_color('none')
            ax_bar.spines['top'].set_color('none')
            ax_bar.spines['right'].set_color('none')
            ax_bar.grid(axis='y', linestyle='--', alpha=0.1)
            
            # Add value labels on top of bars
            for bar in bars:
                height = bar.get_height()
                if height > 0.05:
                    ax_bar.annotate(f'{height:.2f}',
                                xy=(bar.get_x() + bar.get_width() / 2, height),
                                xytext=(0, 3),  # 3 points vertical offset
                                textcoords="offset points",
                                ha='center', va='bottom', color='white', fontsize=8)
            
            st.pyplot(fig_bar)
            
            # Render Patches & Attention maps
            st.markdown("---")
            col_patch_vis, col_attn_vis = st.columns(2)
            
            with col_patch_vis:
                st.subheader("3. Patch Embedding Decomposition")
                st.write("Below is how the ViT Conv2D projector breaks down the continuous 2D digit image into 1D sequences of patches:")
                patches, grid_shape = get_patches(img_tensor, patch_size)
                fig_patches = plot_patches(patches, grid_shape, patch_size)
                st.pyplot(fig_patches)
                
            with col_attn_vis:
                st.subheader("4. Attention Rollout Overlay")
                st.write("This heatmap shows the Attention Rollout computed from the CLS token to all patches, overlaid on the input image:")
                
                # Compute rollout
                rollout = compute_rollout(attentions, discard_ratio=discard_ratio, head_fusion=head_fusion)
                attn_map = get_attention_map(rollout)
                
                # Overlay
                overlay, raw_resized_map = overlay_attention_map(img_tensor, attn_map, alpha=overlay_alpha)
                
                fig_attn = Figure(figsize=(4, 4))
                ax_attn = fig_attn.subplots()
                ax_attn.imshow(overlay)
                ax_attn.axis('off')
                st.pyplot(fig_attn)
                
            st.markdown("---")
            st.subheader("5. Multi-Layer & Multi-Head Self-Attention Details")
            
            # Interactive layer selector
            num_layers = len(attentions)
            selected_layer = st.slider("Select Transformer Encoder Layer to view:", min_value=1, max_value=num_layers, value=num_layers)
            
            # Visualize the 4 attention heads for the selected layer
            st.markdown(f"Attention matrices for Layer **{selected_layer}** across all heads:")
            
            # Shape of attention is (B, num_heads, N, N)
            layer_attn = attentions[selected_layer - 1][0].cpu().detach().numpy() # shape: (num_heads, N, N)
            num_heads = layer_attn.shape[0]
            
            fig_heads = Figure(figsize=(num_heads * 2.5, 2.5))
            fig_heads.patch.set_facecolor('#0e1117')
            axes_heads = fig_heads.subplots(1, num_heads)
            
            # Extract grid size
            grid_size = int(np.sqrt(layer_attn.shape[-1] - 1))
            
            for h in range(num_heads):
                # Class token attention to all other patches in head h
                head_attn = layer_attn[h, 0, 1:]
                head_grid = head_attn.reshape(grid_size, grid_size)
                # Normalize
                head_grid = (head_grid - head_grid.min()) / (head_grid.max() - head_grid.min() + 1e-8)
                
                ax = axes_heads[h] if num_heads > 1 else axes_heads
                ax.imshow(head_grid, cmap='viridis')
                ax.set_title(f"Head {h+1}", color='white', fontsize=10)
                ax.axis('off')
                
            st.pyplot(fig_heads)
            
            st.write("Notice how different heads focus on different geometric aspects (such as strokes, boundaries, or hollow spaces) of the digit.")


