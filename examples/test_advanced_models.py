import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.vision.vit import ViT
from models.nlp.seq2seq import Transformer

def test_vit():
    print("Testing ViT...")
    x = torch.randn(2, 3, 224, 224)
    model = ViT(in_channels=3, patch_size=16, emb_size=768, img_size=224, depth=2, n_classes=10)
    preds = model(x)
    assert preds.shape == (2, 10)
    print("ViT Passed!")

def test_seq2seq():
    print("Testing Seq2Seq Transformer...")
    device = torch.device("cpu")
    x = torch.tensor([[1, 5, 6, 4, 3, 9, 5, 2, 0], [1, 8, 7, 3, 4, 5, 6, 7, 2]]).to(device)
    trg = torch.tensor([[1, 7, 4, 3, 5, 9, 2, 0], [1, 5, 6, 2, 4, 7, 6, 2]]).to(device)
    
    src_pad_idx = 0
    trg_pad_idx = 0
    src_vocab_size = 10
    trg_vocab_size = 10
    
    model = Transformer(src_vocab_size, trg_vocab_size, src_pad_idx, trg_pad_idx, device=device).to(device)
    out = model(x, trg[:, :-1])
    assert out.shape == (2, 7, trg_vocab_size) # trg len is 8, so input is 7
    print("Seq2Seq Passed!")

if __name__ == "__main__":
    test_vit()
    test_seq2seq()
