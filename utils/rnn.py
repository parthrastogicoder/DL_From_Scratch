import torch
import torch.nn as nn
from .layer import Layer

class RNN(Layer):
    def __init__(self, input_size, hidden_size, num_layers=1, nonlinearity='tanh', batch_first=True):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, nonlinearity=nonlinearity, batch_first=batch_first)

    def forward(self, x, h0=None):
        return self.rnn(x, h0)

class LSTM(Layer):
    def __init__(self, input_size, hidden_size, num_layers=1, batch_first=True):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=batch_first)

    def forward(self, x, h0=None, c0=None):
        return self.lstm(x, (h0, c0) if h0 is not None else None)

class GRU(Layer):
    def __init__(self, input_size, hidden_size, num_layers=1, batch_first=True):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=batch_first)

    def forward(self, x, h0=None):
        return self.gru(x, h0)
