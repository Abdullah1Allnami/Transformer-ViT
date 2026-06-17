import os
import io
import base64
import torch
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template, send_from_directory
import matplotlib
matplotlib.use('Agg') # Non-interactive backend for server plotting
from matplotlib.figure import Figure
import torch.nn as nn
from torchvision import datasets, transforms

from model import VisionTransformer
from utils import get_patches, plot_patches, compute_rollout, get_attention_map, overlay_attention_map

app = Flask(__name__, template_folder='templates', static_folder='static')

CHECKPOINT_PATH = "checkpoints/vit_model.pth" if os.path.exists("checkpoints/vit_model.pth") else "vit_model.pth"
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

# Global variables for model state
model = None
model_loaded = False
model_acc = 0.0
model_epoch = 0

def load_or_init_model():
    global model, model_loaded, model_acc, model_epoch
    patch_size = 4
    embed_dim = 64
    depth = 4
    num_heads = 4
    mlp_dim = 128
    
    # Initialize basic architecture locally
    local_model = VisionTransformer(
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
    
    local_loaded = False
    local_acc = 0.0
    local_epoch = 0
    
    if os.path.exists(CHECKPOINT_PATH):
        try:
            checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
            hp = checkpoint.get('hyperparameters', {})
            if hp:
                local_model = VisionTransformer(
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
            local_model.load_state_dict(checkpoint['model_state_dict'])
            local_acc = checkpoint.get('val_acc', 0.0)
            local_epoch = checkpoint.get('epoch', 0)
            local_loaded = True
            print(f"Loaded checkpoint from {CHECKPOINT_PATH} (Epoch: {local_epoch}, Acc: {local_acc:.2f}%)")
        except Exception as e:
            print(f"Failed to load checkpoint: {e}")
            local_loaded = False
    else:
        print("No checkpoint found. Initializing random model weights.")
        local_loaded = False
        
    local_model = local_model.to(device)
    local_model.eval()
    
    # Atomically reassign global variables to prevent race conditions during reloading
    model = local_model
    model_loaded = local_loaded
    model_acc = local_acc
    model_epoch = local_epoch

# Load model initially
load_or_init_model()

# Cache MNIST test dataset for random samples
mnist_test = None
def load_mnist_test():
    global mnist_test
    if mnist_test is None:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        os.makedirs("./data", exist_ok=True)
        mnist_test = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    return mnist_test

# Helpers to convert matplotlib figures to base64 images
def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=120)
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    return f"data:image/png;base64,{img_str}"

def tensor_to_base64_disp(img_tensor):
    # Convert back to regular displayable scale (denormalize)
    img = img_tensor.squeeze().cpu().numpy()
    img = (img * 0.3081) + 0.1307
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    
    pil_img = Image.fromarray(img)
    buf = io.BytesIO()
    pil_img.save(buf, format='PNG')
    buf.seek(0)
    return f"data:image/png;base64,{base64.b64encode(buf.read()).decode('utf-8')}"


# HTTP Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/status')
def get_model_status():
    global model_loaded, model_acc, model_epoch
    return jsonify({
        "loaded": model_loaded,
        "epoch": model_epoch,
        "accuracy": round(model_acc, 2),
        "patch_size": model.patch_embed.patch_size if model else 4,
        "embed_dim": model.patch_embed.cls_token.shape[-1] if model else 64,
        "device": str(device)
    })

@app.route('/api/random-digit')
def get_random_digit():
    try:
        dataset = load_mnist_test()
        idx = np.random.randint(0, len(dataset))
        tensor, label = dataset[idx]
        
        # Convert to displayable base64 image
        img_b64 = tensor_to_base64_disp(tensor)
        
        # Flatten tensor to list for simple transport
        tensor_data = tensor.tolist()
        
        return jsonify({
            "index": idx,
            "label": label,
            "image": img_b64,
            "raw_tensor": tensor_data
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Missing JSON request body"}), 400
            
        # Parse visual parameters
        discard_ratio = float(data.get("discard_ratio", 0.1))
        head_fusion = data.get("head_fusion", "mean")
        overlay_alpha = float(data.get("alpha", 0.6))
        
        # Reconstruct image tensor
        # Input can be custom uploaded base64 image or raw tensor from MNIST
        if "raw_tensor" in data:
            # Reconstruct from raw MNIST list
            img_tensor = torch.tensor(data["raw_tensor"], dtype=torch.float32)
        elif "image" in data:
            # Custom base64 image
            base64_str = data["image"]
            if ',' in base64_str:
                base64_str = base64_str.split(',')[1]
            img_bytes = base64.b64decode(base64_str)
            pil_img = Image.open(io.BytesIO(img_bytes)).convert('L').resize((28, 28))
            
            # Normalize to MNIST range
            img_np = np.array(pil_img) / 255.0
            img_tensor = torch.tensor(img_np, dtype=torch.float32).unsqueeze(0)
            img_tensor = (img_tensor - 0.1307) / 0.3081
        else:
            return jsonify({"error": "No image or tensor provided"}), 400
            
        # Add batch dimension and send to device
        input_batch = img_tensor.unsqueeze(0).to(device)
        
        # 1. Forward Pass
        with torch.no_grad():
            outputs, attentions = model(input_batch, return_attn=True)
            probs = torch.softmax(outputs, dim=1).squeeze().cpu().numpy()
            prediction = int(probs.argmax())
            
        # Format probabilities for simple array response
        probs_list = [float(p) for p in probs]
        
        # 2. Get Patches Visualization
        patch_size = model.patch_embed.patch_size
        patches, grid_shape = get_patches(img_tensor, patch_size)
        fig_patches = plot_patches(patches, grid_shape, patch_size)
        patches_b64 = fig_to_base64(fig_patches)
        
        # 3. Attention Rollout Overlay Heatmap
        rollout = compute_rollout(attentions, discard_ratio=discard_ratio, head_fusion=head_fusion)
        attn_map = get_attention_map(rollout)
        overlay, _ = overlay_attention_map(img_tensor, attn_map, alpha=overlay_alpha)
        
        # Convert overlay numpy (H, W, 3) to base64
        overlay_img = Image.fromarray((overlay * 255).astype(np.uint8))
        buf = io.BytesIO()
        overlay_img.save(buf, format='PNG')
        buf.seek(0)
        overlay_b64 = f"data:image/png;base64,{base64.b64encode(buf.read()).decode('utf-8')}"
        
        # 4. Multi-Head Attention Maps for Last Layer
        last_layer_attn = attentions[-1][0].cpu().numpy() # shape: (num_heads, N, N)
        num_heads = last_layer_attn.shape[0]
        grid_size = int(np.sqrt(last_layer_attn.shape[-1] - 1))
        
        fig_heads = Figure(figsize=(num_heads * 2.2, 2.2))
        fig_heads.patch.set_facecolor('#0e1117')
        axes_heads = fig_heads.subplots(1, num_heads)
        
        for h in range(num_heads):
            # Attention from CLS (0) to other patches (1:)
            h_attn = last_layer_attn[h, 0, 1:].reshape(grid_size, grid_size)
            h_attn = (h_attn - h_attn.min()) / (h_attn.max() - h_attn.min() + 1e-8)
            
            ax = axes_heads[h] if num_heads > 1 else axes_heads
            ax.imshow(h_attn, cmap='viridis')
            ax.set_title(f"Head {h+1}", color='white', fontsize=10)
            ax.axis('off')
            
        heads_b64 = fig_to_base64(fig_heads)
        
        return jsonify({
            "prediction": prediction,
            "probabilities": probs_list,
            "patches_img": patches_b64,
            "rollout_img": overlay_b64,
            "heads_img": heads_b64
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    print("==================================================", flush=True)
    print("  Vision Transformer Server is starting up...     ", flush=True)
    print("  Active Environment: vit_env                     ", flush=True)
    print("  Running on: http://127.0.0.1:5002               ", flush=True)
    print("==================================================", flush=True)
    # Run on port 5002 to avoid conflicting with the Photoshop clone (5001) or other systems
    app.run(host='0.0.0.0', port=5003, debug=False)
