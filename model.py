import torch
import torch.nn as nn
import math

class PatchEmbedding(nn.Module):
    """
    Splits an image into patches, projects them into a vector space,
    and prepends the CLS token and positional embeddings.
    """
    def __init__(self, img_size=28, patch_size=4, in_channels=1, embed_dim=128, dropout=0.1):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        
        # Projection layer: projects patch pixels to embed_dim
        self.projection = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
        
        # CLS token (learnable parameter representing class representation)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Positional embeddings (learnable, length is n_patches + 1 for CLS token)
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.n_patches + 1, embed_dim))
        
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        # Truncated normal distribution or normal distribution init for learnable parameters
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embedding, std=0.02)

    def forward(self, x):
        # x shape: (B, C, H, W)
        B = x.shape[0]
        
        # Project and flatten
        # projection(x) -> (B, embed_dim, H/patch_size, W/patch_size)
        # flatten(2) -> (B, embed_dim, n_patches)
        # transpose(1, 2) -> (B, n_patches, embed_dim)
        x = self.projection(x).flatten(2).transpose(1, 2)
        
        # Expand CLS token to match batch size
        cls_tokens = self.cls_token.expand(B, -1, -1) # (B, 1, embed_dim)
        
        # Concatenate CLS token to patch embeddings
        x = torch.cat((cls_tokens, x), dim=1) # (B, n_patches + 1, embed_dim)
        
        # Add positional embeddings
        x = x + self.pos_embedding
        
        return self.dropout(x)


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-head self-attention module.
    """
    def __init__(self, embed_dim=128, num_heads=8, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        # Why Multiple Heads?
        # Each head focuses on different relationships.
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        
        assert embed_dim % num_heads == 0, "Embedding dimension must be divisible by number of heads"
        
        # Q, K, V combined linear projection
        self.qkv_projection = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        
        # Output projection
        self.out_projection = nn.Linear(embed_dim, embed_dim)
        
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)
        
    def forward(self, x, return_attn=False):
        # x shape: (B, N, embed_dim) where N is n_patches + 1
        B, N, C = x.shape
        
        # Project input to Q, K, V
        qkv = self.qkv_projection(x) # (B, N, 3 * embed_dim)
        
        # Reshape to (B, N, 3, num_heads, head_dim) and permute to split Q, K, V
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2] # each of shape: (B, num_heads, N, head_dim)
        
        # Compute raw attention scores (Q @ K.T) scaled
        attn_scores = (q @ k.transpose(-2, -1)) * self.scale # (B, num_heads, N, N)
        
        # Apply Softmax to get attention weights (probabilities)
        attn_weights = attn_scores.softmax(dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        
        # Compute weighted values (attn_weights @ V)
        attn_out = attn_weights @ v # (B, num_heads, N, head_dim)
        
        # Concatenate heads back to embed_dim and project
        # transpose(1, 2) -> (B, N, num_heads, head_dim)
        # reshape -> (B, N, embed_dim)
        attn_out = attn_out.transpose(1, 2).reshape(B, N, C)
        
        out = self.out_projection(attn_out)
        out = self.proj_dropout(out)
        
        if return_attn:
            return out, attn_weights
        return out


class TransformerEncoderBlock(nn.Module):
    """
    A single Transformer Encoder block consisting of layer norm, Multi-Head
    Self-Attention, residual connections, and a multi-layer perceptron (MLP).
    """
    def __init__(self, embed_dim=128, num_heads=8, mlp_dim=256, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x, return_attn=False):
        # Attention block with residual connection
        normed_x = self.norm1(x)
        if return_attn:
            attn_out, attn_weights = self.attention(normed_x, return_attn=True)
            x = x + attn_out
        else:
            x = x + self.attention(normed_x, return_attn=False)
            
        # MLP block with residual connection
        x = x + self.mlp(self.norm2(x))
        
        if return_attn:
            return x, attn_weights
        return x


class VisionTransformer(nn.Module):
    """
    Full Vision Transformer classifier.
    """
    def __init__(self, img_size=28, patch_size=4, in_channels=1, num_classes=10, 
                 embed_dim=128, depth=6, num_heads=8, mlp_dim=256, dropout=0.1):
        super().__init__()
        
        self.patch_embed = PatchEmbedding(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            dropout=dropout
        )
        
        # Stack of Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim,
                dropout=dropout
            )
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        
        # Classifier Head (projects CLS token embedding to number of classes)
        self.head = nn.Linear(embed_dim, num_classes)
        
    def forward(self, x, return_attn=False):
        # x shape: (B, C, H, W)
        x = self.patch_embed(x)
        
        attn_weights_list = []
        for block in self.blocks:
            if return_attn:
                x, attn_weights = block(x, return_attn=True)
                attn_weights_list.append(attn_weights)
            else:
                x = block(x, return_attn=False)
                
        x = self.norm(x)
        
        # Extract classification token (first token)
        cls_token_out = x[:, 0] # (B, embed_dim)
        
        out = self.head(cls_token_out)
        
        if return_attn:
            return out, attn_weights_list
        return out

if __name__ == '__main__':
    # Dry run model shape verification
    model = VisionTransformer(img_size=28, patch_size=4, in_channels=1, num_classes=10, embed_dim=64, depth=2, num_heads=4, mlp_dim=128)
    dummy_input = torch.randn(2, 1, 28, 28)
    output, attns = model(dummy_input, return_attn=True)
    print("Dummy input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Number of attention weight tensors:", len(attns))
    print("Shape of attention weight tensor from Layer 1:", attns[0].shape)
