import torch
import random

class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img):
        for t in self.transforms:
            img = t(img)
        return img

class RandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            return torch.flip(img, dims=[-1]) # Assumes (C, H, W)
        return img

class RandomCrop:
    def __init__(self, size, padding=None):
        self.size = size
        self.padding = padding

    def __call__(self, img):
        if self.padding is not None:
            # Pad (C, H, W) -> (C, H+2p, W+2p)
            # torch.nn.functional.pad expects (W_left, W_right, H_top, H_bottom, ...)
            img = torch.nn.functional.pad(img, (self.padding, self.padding, self.padding, self.padding), mode='constant', value=0)
        
        _, h, w = img.shape
        th, tw = self.size, self.size
        if w == tw and h == th:
            return img
        
        if h < th or w < tw:
             raise ValueError(f"Image size {(h, w)} is smaller than crop size {(th, tw)}")

        i = random.randint(0, h - th)
        j = random.randint(0, w - tw)
        return img[:, i:i+th, j:j+tw]

class ToTensor:
    def __call__(self, pic):
        # Assumes pic is numpy array or PIL image, but for simplicity let's assume tensor input or handle basic conversion
        # In a real library we'd handle PIL/numpy. Here we assume user gives us tensors or we wrap torchvision's ToTensor if needed.
        # For "from scratch" spirit, let's assume inputs are already tensors or we just pass through.
        # But usually ToTensor scales to [0, 1].
        if isinstance(pic, torch.Tensor):
            return pic.float() / 255.0 if pic.dtype == torch.uint8 else pic
        return torch.tensor(pic).float() / 255.0

class Normalize:
    def __init__(self, mean, std):
        self.mean = torch.tensor(mean).view(-1, 1, 1)
        self.std = torch.tensor(std).view(-1, 1, 1)

    def __call__(self, tensor):
        return (tensor - self.mean) / self.std
