import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.rnn import RNN, LSTM, GRU
from utils.conv import Conv1d, Conv3d
from utils.pooling import MaxPool1d, AvgPool1d, MaxPool2d, AvgPool2d
from utils.activation import LeakyReLU, GELU
from utils.loss import L1Loss, NLLLoss

def test_rnn_layers():
    print("Testing RNN layers...")
    batch_size = 2
    seq_len = 5
    input_size = 10
    hidden_size = 20
    
    x = torch.randn(batch_size, seq_len, input_size)
    
    rnn = RNN(input_size, hidden_size)
    out, h = rnn(x)
    assert out.shape == (batch_size, seq_len, hidden_size)
    
    lstm = LSTM(input_size, hidden_size)
    out, (h, c) = lstm(x)
    assert out.shape == (batch_size, seq_len, hidden_size)
    
    gru = GRU(input_size, hidden_size)
    out, h = gru(x)
    assert out.shape == (batch_size, seq_len, hidden_size)
    print("RNN layers Passed!")

def test_conv_layers():
    print("Testing Conv layers...")
    # Conv1d
    x = torch.randn(2, 10, 50) # (N, C, L)
    conv1d = Conv1d(10, 20, kernel_size=3)
    out = conv1d(x)
    assert out.shape == (2, 20, 48)
    
    # Conv3d
    x = torch.randn(2, 3, 10, 10, 10) # (N, C, D, H, W)
    conv3d = Conv3d(3, 6, kernel_size=3)
    out = conv3d(x)
    assert out.shape == (2, 6, 8, 8, 8)
    print("Conv layers Passed!")

def test_pooling_layers():
    print("Testing Pooling layers...")
    x = torch.randn(2, 3, 10)
    pool1d = MaxPool1d(2)
    out = pool1d(x)
    assert out.shape == (2, 3, 5)
    
    x = torch.randn(2, 3, 10, 10)
    pool2d = AvgPool2d(2)
    out = pool2d(x)
    assert out.shape == (2, 3, 5, 5)
    print("Pooling layers Passed!")

def test_activations():
    print("Testing Activations...")
    x = torch.randn(2, 5)
    leaky = LeakyReLU()
    gelu = GELU()
    
    out1 = leaky(x)
    out2 = gelu(x)
    assert out1.shape == x.shape
    assert out2.shape == x.shape
    print("Activations Passed!")

def test_losses():
    print("Testing Losses...")
    pred = torch.randn(2, 5, requires_grad=True)
    target = torch.randn(2, 5)
    
    l1 = L1Loss()
    loss = l1(pred, target)
    loss.backward()
    assert loss.item() >= 0
    
    # NLLLoss
    pred = torch.randn(2, 5)
    target = torch.tensor([0, 1])
    nll = NLLLoss()
    # NLL expects log-probs
    log_probs = torch.nn.functional.log_softmax(pred, dim=1)
    loss = nll(log_probs, target)
    assert loss.item() >= 0
    print("Losses Passed!")

if __name__ == "__main__":
    test_rnn_layers()
    test_conv_layers()
    test_pooling_layers()
    test_activations()
    test_losses()
