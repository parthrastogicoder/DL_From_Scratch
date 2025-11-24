import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.gan import GAN

def test_gan():
    print("Testing GAN...")
    latent_dim = 100
    img_shape = (1, 28, 28)
    batch_size = 4
    
    gan = GAN(latent_dim, img_shape)
    
    # Test Generator
    z = torch.randn(batch_size, latent_dim)
    gen_imgs = gan.generator(z)
    assert gen_imgs.shape == (batch_size, *img_shape)
    
    # Test Discriminator
    validity = gan.discriminator(gen_imgs)
    assert validity.shape == (batch_size, 1)
    assert torch.all(validity >= 0) and torch.all(validity <= 1)
    
    print("GAN Passed!")

if __name__ == "__main__":
    test_gan()
