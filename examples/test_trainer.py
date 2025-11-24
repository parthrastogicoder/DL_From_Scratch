import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import BasicNet

def test_trainer():
    print("Testing Trainer...")
    input_dim = 10
    hidden_dims = [32]
    output_dim = 2
    batch_size = 16
    
    # Create dummy data
    x_train = torch.randn(100, input_dim)
    y_train = torch.randint(0, output_dim, (100,))
    train_dataset = TensorDataset(x_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    x_val = torch.randn(20, input_dim)
    y_val = torch.randint(0, output_dim, (20,))
    val_dataset = TensorDataset(x_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # Create model
    model = BasicNet(input_dim, hidden_dims, output_dim, activation='relu', output_activation='softmax')
    
    # Define optimizer and criterion
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    
    # Train using .fit()
    history = model.fit(train_loader, val_loader, epochs=2, optimizer=optimizer, criterion=criterion)
    
    assert 'train_loss' in history
    assert len(history['train_loss']) == 2
    print("Trainer Passed!")

if __name__ == "__main__":
    test_trainer()
