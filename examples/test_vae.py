import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.vae import VAE, vae_loss

def test_vae():
    print("Testing VAE...")
    input_dim = 784 # MNIST
    hidden_dim = 400
    latent_dim = 20
    batch_size = 32
    
    model = VAE(input_dim, hidden_dim, latent_dim)
    
    x = torch.rand(batch_size, input_dim) # Random data in [0, 1]
    
    recon_x, mu, logvar = model(x)
    
    assert recon_x.shape == x.shape
    assert mu.shape == (batch_size, latent_dim)
    assert logvar.shape == (batch_size, latent_dim)
    
    loss = vae_loss(recon_x, x, mu, logvar)
    print(f"VAE Loss: {loss.item()}")
    
    print("VAE Passed!")

if __name__ == "__main__":
    test_vae()
