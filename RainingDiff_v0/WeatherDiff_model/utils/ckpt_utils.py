import os
import torch
import torchvision


def save_checkpoint(state, filename='checkpoint'):
    os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else '.', exist_ok=True)
    torch.save(state, filename + '.pth.tar')


def load_checkpoint(path, device):
    if device is None:
        return torch.load(path, map_location='cpu')
    return torch.load(path, map_location=device)


def save_image(img_tensor, path):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    torchvision.utils.save_image(img_tensor, path)