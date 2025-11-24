import torch
import torch.nn as nn
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from utils.attention import MultiHeadAttention
from utils.normalization import LayerNorm
from utils.activation import GELU
from models.base import BaseModel

class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=3, patch_size=16, emb_size=768, img_size=224):
        super().__init__()
        self.patch_size = patch_size
        self.projection = nn.Sequential(
            nn.Conv2d(in_channels, emb_size, kernel_size=patch_size, stride=patch_size),
            nn.Flatten(2)
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, emb_size))
        self.positions = nn.Parameter(torch.randn((img_size // patch_size) ** 2 + 1, emb_size))

    def forward(self, x):
        b, _, _, _ = x.shape
        x = self.projection(x)
        x = x.transpose(1, 2) # (b, n, e)
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.positions
        return x

class TransformerEncoderBlock(nn.Module):
    def __init__(self, emb_size=768, drop_p=0., forward_expansion=4, forward_drop_p=0., **kwargs):
        super().__init__()
        self.norm1 = LayerNorm(emb_size)
        self.attention = MultiHeadAttention(emb_size, kwargs.get('num_heads', 8))
        self.dropout = nn.Dropout(drop_p)
        self.norm2 = LayerNorm(emb_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(emb_size, forward_expansion * emb_size),
            GELU(),
            nn.Dropout(forward_drop_p),
            nn.Linear(forward_expansion * emb_size, emb_size),
            nn.Dropout(forward_drop_p)
        )

    def forward(self, x):
        # Attention
        norm_x = self.norm1(x)
        # MultiHeadAttention expects (batch, seq, feature)
        # My MultiHeadAttention implementation might expect (batch, heads, seq, feature) or similar?
        # Let's check utils/attention.py.
        # It takes (q, k, v, mask).
        # And it expects q, k, v to be (batch, seq_len, d_model).
        # So this is correct.
        attn_out = self.attention(norm_x, norm_x, norm_x)
        x = x + self.dropout(attn_out)
        
        # Feed Forward
        x = x + self.feed_forward(self.norm2(x))
        return x

class ViT(BaseModel):
    def __init__(self, in_channels=3, patch_size=16, emb_size=768, img_size=224, depth=12, n_classes=1000, **kwargs):
        super().__init__()
        self.patch_embedding = PatchEmbedding(in_channels, patch_size, emb_size, img_size)
        self.transformer_blocks = nn.Sequential(
            *[TransformerEncoderBlock(emb_size, **kwargs) for _ in range(depth)]
        )
        self.norm = LayerNorm(emb_size)
        self.head = nn.Linear(emb_size, n_classes)

    def forward(self, x):
        x = self.patch_embedding(x)
        x = self.transformer_blocks(x)
        x = self.norm(x)
        return self.head(x[:, 0])
