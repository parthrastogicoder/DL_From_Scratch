import torch
import torch.nn as nn
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.attention import MultiHeadAttention
from utils.layer import Layer
from utils.normalization import LayerNorm
from utils.activation import ReLU, Softmax
from utils.linear import Linear
from models.base import BaseModel

class FeedForward(Layer):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = Linear(d_ff, d_model)
        self.relu = ReLU()

    def forward(self, x):
        return self.linear2(self.dropout(self.relu(self.linear1(x))))

class EncoderLayer(Layer):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Self Attention
        attn_output = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed Forward
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x

class BERT(BaseModel):
    def __init__(self, vocab_size, d_model=768, num_heads=12, num_layers=12, d_ff=3072, max_len=512, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.fc = Linear(d_model, vocab_size)
        self.softmax = Softmax()

    def forward(self, x, mask=None):
        # x: (batch, seq_len)
        seq_len = x.size(1)
        pos = torch.arange(seq_len, device=x.device).unsqueeze(0).expand_as(x)
        
        x = self.embedding(x) + self.position_embedding(pos)
        
        for layer in self.layers:
            x = layer(x, mask)
            
        # MLM prediction head (simplified)
        return self.fc(x)
