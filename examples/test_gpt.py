import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.gpt import GPT

def test_gpt():
    print("Testing GPT...")
    vocab_size = 1000
    d_model = 64
    num_heads = 4
    num_layers = 2
    d_ff = 128
    max_len = 20
    batch_size = 2
    
    model = GPT(vocab_size, d_model, num_heads, num_layers, d_ff, max_len)
    
    # Input: (Batch, Seq_Len)
    x = torch.randint(0, vocab_size, (batch_size, 10))
    
    # Forward
    output = model(x)
    
    # Output: (Batch, Seq_Len, Vocab_Size)
    assert output.shape == (batch_size, 10, vocab_size)
    
    # Generate
    generated = model.generate(x, max_new_tokens=5)
    assert generated.shape == (batch_size, 15)
    
    print("GPT Passed!")

if __name__ == "__main__":
    test_gpt()
