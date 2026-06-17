import torch
import numpy as np
from matplotlib.figure import Figure
from matplotlib import colormaps
from PIL import Image

def get_patches(image_tensor, patch_size):
    """
    Splits a PyTorch image tensor of shape (C, H, W) into individual patches.
    Returns:
        patches: list of numpy arrays, each patch is of shape (patch_size, patch_size, C)
        grid_shape: tuple of (num_patches_y, num_patches_x)
    """
    # Convert image tensor to numpy array of shape (H, W, C)
    img = image_tensor.permute(1, 2, 0).cpu().numpy()
    
    # If image is normalized, denormalize for visualization (assume [0, 1] range)
    if img.min() < 0:
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        
    H, W, C = img.shape
    
    patches = []
    num_patches_y = H // patch_size
    num_patches_x = W // patch_size
    
    for y in range(0, H, patch_size):
        for x in range(0, W, patch_size):
            patch = img[y:y+patch_size, x:x+patch_size, :]
            patches.append(patch)
            
    return patches, (num_patches_y, num_patches_x)

def plot_patches(patches, grid_shape, patch_size):
    """
    Creates a matplotlib figure containing the patches arranged in their grid.
    """
    ny, nx = grid_shape
    fig = Figure(figsize=(nx * 0.8, ny * 0.8))
    axes = fig.subplots(ny, nx)
    
    # Adjust spacing to be tight so it looks like a clean grid
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    
    if hasattr(axes, 'flat'):
        axes_list = axes.flat
    elif isinstance(axes, np.ndarray):
        axes_list = axes
    else:
        axes_list = [axes]
        
    for i, ax in enumerate(axes_list):
        if i >= len(patches):
            ax.axis('off')
            continue
        patch = patches[i]
        # If grayscale, squeeze channel dimension
        if patch.shape[-1] == 1:
            ax.imshow(patch.squeeze(), cmap='gray', vmin=0, vmax=1)
        else:
            ax.imshow(patch, vmin=0, vmax=1)
        ax.axis('off')
        
    return fig

def compute_rollout(attentions, discard_ratio=0.1, head_fusion="mean"):
    """
    Computes attention rollout from a list of layer attention matrices.
    attentions: List of PyTorch tensors, each of shape (1, num_heads, N, N) where N = n_patches + 1
    discard_ratio: Prunes lowest attention values to isolate key features
    head_fusion: How to merge attention across heads ('mean', 'max', 'min')
    """
    # Extract the batch=0 tensors and convert to numpy
    attn_list = [attn[0].cpu().detach().numpy() for attn in attentions]
    
    N = attn_list[0].shape[-1]
    result = np.eye(N)
    
    for attn in attn_list:
        # Fuse heads
        if head_fusion == "mean":
            attn_fused = attn.mean(axis=0)
        elif head_fusion == "max":
            attn_fused = attn.max(axis=0)
        elif head_fusion == "min":
            attn_fused = attn.min(axis=0)
        else:
            raise ValueError(f"Unknown head fusion method: {head_fusion}")
            
        # Pruning lowest attention weights
        if discard_ratio > 0:
            flat = attn_fused.flatten()
            indices = np.argsort(flat)
            limit = int(len(flat) * discard_ratio)
            flat[indices[:limit]] = 0
            attn_fused = flat.reshape(attn_fused.shape)
            
        # Add Identity for residual connections
        I = np.eye(N)
        a = 0.5 * attn_fused + 0.5 * I
        # Normalize weights per node
        a = a / (a.sum(axis=-1, keepdims=True) + 1e-8)
        
        # Multiply layers sequentially
        result = np.matmul(a, result)
        
    return result

def get_attention_map(rollout_matrix):
    """
    Extracts the attention map corresponding to the CLS token (index 0).
    """
    # CLS token's attention to all patch tokens
    cls_attention = rollout_matrix[0, 1:]
    
    # Reshape to a square 2D grid
    grid_size = int(np.sqrt(len(cls_attention)))
    cls_attention = cls_attention.reshape(grid_size, grid_size)
    
    # Min-max normalize
    cls_attention = (cls_attention - cls_attention.min()) / (cls_attention.max() - cls_attention.min() + 1e-8)
    return cls_attention

def overlay_attention_map(img_tensor, attn_map, alpha=0.6, colormap='jet'):
    """
    Overlays the attention map on the input image tensor.
    img_tensor: shape (C, H, W)
    attn_map: shape (grid_size, grid_size)
    """
    # Convert image tensor to numpy array (H, W, C)
    img = img_tensor.permute(1, 2, 0).cpu().numpy()
    if img.min() < 0:
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        
    H, W, C = img.shape
    
    # Resize the attention map to original image dimensions
    # Using simple PIL image resizing for simplicity and speed
    attn_pil = Image.fromarray((attn_map * 255).astype(np.uint8))
    attn_resized = attn_pil.resize((W, H), resample=Image.Resampling.BILINEAR)
    attn_resized = np.array(attn_resized) / 255.0
    
    # Get colormap
    cm = colormaps[colormap]
    attn_colored = cm(attn_resized)[:, :, :3] # Keep RGB, drop alpha
    
    # If image is grayscale, convert to RGB for overlay
    if C == 1:
        img_rgb = np.repeat(img, 3, axis=-1)
    else:
        img_rgb = img
        
    # Apply overlay formula: blend original image and colormapped attention map
    overlay = (alpha * attn_colored) + ((1 - alpha) * img_rgb)
    overlay = np.clip(overlay, 0, 1)
    
    return overlay, attn_resized
