'''
import argparse
import os
import sys
from pathlib import Path

# Ensure WeatherDiff_model/ is on the path so datasetgen/, model/, utils/ are all findable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import yaml
import torch
import numpy as np
from pathlib import Path

# FIX: correct package names matching the directory structure
from datasetgen import OutdoorRain
from model import DenoisingDiffusion

# Resolve the WeatherDiff_model/ directory so --config path works from anywhere
HERE = Path(__file__).resolve().parent   # utils/
MODEL_ROOT = HERE.parent                  # WeatherDiff_model/


def parse_args_and_config():
    parser = argparse.ArgumentParser(description='Training Patch-Based Denoising Diffusion Models')
    parser.add_argument("--config", type=str, default="outdoorrain.yaml",
                        help="Config filename inside WeatherDiff_model/configs/")
    parser.add_argument('--resume', default='', type=str,
                        help='Path for checkpoint to load and resume')
    parser.add_argument("--sampling_timesteps", type=int, default=25,
                        help="Number of implicit sampling steps for validation patches")
    parser.add_argument("--image_folder", default='results/images/', type=str,
                        help="Location to save restored validation image patches")
    parser.add_argument('--seed', default=61, type=int,
                        help='Seed for initializing training (default: 61)')
    args = parser.parse_args()

    config_path = MODEL_ROOT / "configs" / args.config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    new_config = dict2namespace(config)
    return args, new_config


def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace


def main():
    args, config = parse_args_and_config()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Using device: {device}")
    config.device = device

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"=> using dataset '{config.data.dataset}'")
    # FIX: directly instantiate OutdoorRain (no dict lookup needed)
    DATASET = OutdoorRain(config)
    
    # 1. Extract both loaders from your dataset setup
    train_loader, val_loader = DATASET.get_loaders(parse_patches=True)

    print("=> creating denoising-diffusion model...")
    diffusion = DenoisingDiffusion(args, config)
    
    # 2. Pass both required arguments to the train function
    diffusion.train(train_loader, val_loader)

    print("=> creating denoising-diffusion model...")
    diffusion = DenoisingDiffusion(args, config)
    diffusion.train(DATASET)


if __name__ == "__main__":
    main()
'''

import argparse
import os
import sys
from pathlib import Path

# Ensure WeatherDiff_model/ is on the path so datasetgen/, model/, utils/ are findable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
import torch
import numpy as np

from datasetgen.outdoorrain import OutdoorRain
from model.ddm import DenoisingDiffusion


HERE = Path(__file__).resolve().parent      # utils/
MODEL_ROOT = HERE.parent                    # WeatherDiff_model/


def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace


def parse_args_and_config():
    parser = argparse.ArgumentParser(
        description="Training Patch-Based Denoising Diffusion Models"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="outdoorrain.yaml",
        help="Config filename inside WeatherDiff_model/configs/",
    )
    parser.add_argument(
        "--resume", default="", type=str, help="Path for checkpoint to load and resume"
    )
    parser.add_argument(
        "--sampling_timesteps",
        type=int,
        default=25,
        help="Number of implicit sampling steps for validation patches",
    )
    parser.add_argument(
        "--image_folder",
        default="results/images/",
        type=str,
        help="Location to save restored validation image patches",
    )
    parser.add_argument(
        "--seed", default=61, type=int, help="Seed for initializing training"
    )
    args = parser.parse_args()

    config_path = MODEL_ROOT / "configs" / args.config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    new_config = dict2namespace(config)
    return args, new_config


def main():
    args, config = parse_args_and_config()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Using device: {device}")
    config.device = device

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"=> using dataset '{config.data.dataset}'")
    dataset = OutdoorRain(config)
    train_loader, val_loader = dataset.get_loaders(parse_patches=True)

    print("=> creating denoising-diffusion model...")
    diffusion = DenoisingDiffusion(args, config)
    diffusion.train(train_loader, val_loader)


if __name__ == "__main__":
    main()