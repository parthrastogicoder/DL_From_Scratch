import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.bert import BERT

def test_bert():
    print("Testing BERT...")
    vocab_size = 1000
    d_model = 64
    num_heads = 4
    num_layers = 2
    d_ff = 128
    max_len = 20
    batch_size = 2
    
    model = BERT(vocab_size, d_model, num_heads, num_layers, d_ff, max_len)
    
    # Input: (Batch, Seq_Len)
    x = torch.randint(0, vocab_size, (batch_size, max_len))
    
    # Forward
    output = model(x)
    
    # Output: (Batch, Seq_Len, Vocab_Size)
    assert output.shape == (batch_size, max_len, vocab_size)
    print("BERT Passed!")

if __name__ == "__main__":
    test_bert()
