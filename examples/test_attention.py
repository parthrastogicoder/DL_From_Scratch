import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.attention import MultiHeadAttention

def test_mha():
    print("Testing MultiHeadAttention...")
    d_model = 64
    num_heads = 8
    seq_len = 10
    batch_size = 2
    
    mha = MultiHeadAttention(d_model, num_heads)
    
    x = torch.randn(batch_size, seq_len, d_model)
    
    # Self-attention
    output = mha(x, x, x)
    
    assert output.shape == (batch_size, seq_len, d_model)
    print("MultiHeadAttention Passed!")

if __name__ == "__main__":
    test_mha()
