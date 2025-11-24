import torch
import torch.nn as nn
from tqdm import tqdm
import time

class Trainer:
    def __init__(self, model, optimizer=None, criterion=None, device=None):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    def fit(self, train_loader, val_loader=None, epochs=10, callbacks=None):
        print(f"Starting training on {self.device}...")
        
        for epoch in range(epochs):
            start_time = time.time()
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            for batch_idx, (data, target) in enumerate(pbar):
                data, target = data.to(self.device), target.to(self.device)
                
                if self.optimizer:
                    self.optimizer.zero_grad()
                
                # Forward pass
                # Handle models that return multiple outputs (like VAE, BERT)
                output = self.model(data)
                
                # Calculate loss
                if isinstance(output, tuple):
                    # For VAE: output is (recon_x, mu, logvar)
                    # We assume the model has a custom loss function or we handle it here
                    # But for generic trainer, we expect criterion to handle it or model to return loss
                    # This is tricky for generic trainer.
                    # Let's assume standard output for now, or tuple if specific model
                    loss = self.criterion(output, target)
                else:
                    loss = self.criterion(output, target)
                
                # Backward pass
                loss.backward()
                if self.optimizer:
                    self.optimizer.step()
                
                train_loss += loss.item()
                
                # Accuracy (if applicable)
                if not isinstance(output, tuple) and output.shape[-1] > 1:
                    pred = output.argmax(dim=1, keepdim=True)
                    train_correct += pred.eq(target.view_as(pred)).sum().item()
                    train_total += target.size(0)
                
                pbar.set_postfix({'loss': loss.item()})
            
            avg_train_loss = train_loss / len(train_loader)
            train_acc = 100. * train_correct / train_total if train_total > 0 else 0
            self.history['train_loss'].append(avg_train_loss)
            self.history['train_acc'].append(train_acc)
            
            # Validation
            val_loss = 0.0
            val_acc = 0.0
            if val_loader:
                val_loss, val_acc = self.evaluate(val_loader)
                self.history['val_loss'].append(val_loss)
                self.history['val_acc'].append(val_acc)
            
            end_time = time.time()
            epoch_time = end_time - start_time
            
            print(f"Epoch {epoch+1}/{epochs} - Time: {epoch_time:.2f}s - "
                  f"Train Loss: {avg_train_loss:.4f} - Train Acc: {train_acc:.2f}% - "
                  f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.2f}%")
            
        return self.history

    def evaluate(self, val_loader):
        self.model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                
                loss = self.criterion(output, target)
                val_loss += loss.item()
                
                if not isinstance(output, tuple) and output.shape[-1] > 1:
                    pred = output.argmax(dim=1, keepdim=True)
                    correct += pred.eq(target.view_as(pred)).sum().item()
                    total += target.size(0)
        
        avg_val_loss = val_loss / len(val_loader)
        acc = 100. * correct / total if total > 0 else 0
        return avg_val_loss, acc
