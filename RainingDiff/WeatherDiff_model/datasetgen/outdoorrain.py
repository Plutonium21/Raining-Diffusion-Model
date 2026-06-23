import os
from os import listdir
from os.path import isfile
import torch
import numpy as np
import torchvision
import torch.utils.data
import PIL
import random
from pathlib import Path

# Resolves to project root regardless of where the project is placed
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class OutdoorRain:
    def __init__(self, config):
        self.config = config
        self.transforms = torchvision.transforms.Compose(
            [torchvision.transforms.ToTensor()]
        )
        # Override data_dir so checkpoints/outputs always write inside PROJECT_ROOT
        self.config.data.data_dir = str(PROJECT_ROOT)

    def get_loaders(self, parse_patches: bool = True, validation: str = "rainfog"):
        """
        Build train/val loaders from:
        PROJECT_ROOT/Datasets/train/clear
        PROJECT_ROOT/Datasets/train/rainy
        """
        train_dir = PROJECT_ROOT / "Datasets" / "train"

        # Train dataset
        train_dataset = OutdoorRainDataset(
            dir=str(train_dir),
            n=self.config.training.patch_n,
            patch_size=self.config.data.image_size,
            transforms=self.transforms,
            filelist=None,
            parse_patches=parse_patches,
        )

        # For now, val = same dir as train (1‑epoch smoke test)
        val_dataset = OutdoorRainDataset(
            dir=str(train_dir),
            n=self.config.training.patch_n,
            patch_size=self.config.data.image_size,
            transforms=self.transforms,
            filelist=None,
            parse_patches=parse_patches,
        )

        if not parse_patches:
            # Full‑image mode → batch size 1 for memory safety
            self.config.training.batch_size = 1
            self.config.sampling.batch_size = 1

        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.config.training.batch_size,
            shuffle=True,
            num_workers=self.config.data.num_workers,
            pin_memory=True,
        )

        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=self.config.sampling.batch_size,
            shuffle=False,
            num_workers=self.config.data.num_workers,
            pin_memory=True,
        )

        return train_loader, val_loader


class OutdoorRainDataset(torch.utils.data.Dataset):
    """
    Paired clear/rainy dataset.

    Assumes:
      dir/clear/*.png        → clear (condition)
      dir/rainy/*_s*.png     → rainy (target)

    Each sample is returned as 6‑channel tensor [clear(3), rainy(3)].
    """

    def __init__(
        self,
        dir,
        patch_size,
        n,
        transforms,
        filelist=None,
        parse_patches: bool = True,
    ):
        super().__init__()

        if filelist is None:
            clear_dir = os.path.join(dir, "clear")
            rainy_dir = os.path.join(dir, "rainy")

            input_names = []  # clear
            gt_names = []     # rainy

            print("PROJECT_ROOT resolved to:", PROJECT_ROOT)
            print("Looking for rainy dir at:", rainy_dir)

            rainy_images = sorted(
                [
                    f
                    for f in listdir(rainy_dir)
                    if isfile(os.path.join(rainy_dir, f))
                    and f.lower().endswith((".png", ".jpg", ".jpeg"))
                ]
            )

            # Pair rainy with corresponding clear by stripping `_sXX...`
            for rain_file in rainy_images:
                base = rain_file.split("_s")[0]
                clear_file = base + ".png"
                clear_path = os.path.join(clear_dir, clear_file)
                rain_path = os.path.join(rainy_dir, rain_file)

                if os.path.exists(clear_path):
                    # IMPORTANT: channel order is [clear, rainy]
                    input_names.append(clear_path)
                    gt_names.append(rain_path)

            if len(input_names) == 0:
                raise RuntimeError(
                    f"No paired images found.\n"
                    f" clear dir : {clear_dir}\n"
                    f" rainy dir : {rainy_dir}\n"
                    "Filenames must follow: .png (clear) / _s*.png (rainy)"
                )

            print(f"[Dataset] Found {len(input_names)} paired images.")
            print(f" condition (clear) : {input_names[0]}")
            print(f" target (rainy)    : {gt_names[0]}")

            # Safe shuffle, keeping pairs aligned
            indices = list(range(len(input_names)))
            random.shuffle(indices)
            input_names = [input_names[i] for i in indices]
            gt_names = [gt_names[i] for i in indices]

            # Absolute paths already stored
            self.dir = None
        else:
            # Alternate path if you use a text file listing
            self.dir = dir
            train_list = os.path.join(dir, filelist)
            with open(train_list) as f:
                contents = f.readlines()
            input_names = [i.strip() for i in contents]
            gt_names = [i.strip().replace("input", "gt") for i in input_names]

        self.input_names = input_names
        self.gt_names = gt_names
        self.patch_size = patch_size
        self.transforms = transforms
        self.n = n
        self.parse_patches = parse_patches

    @staticmethod
    def get_params(img, output_size, n):
        w, h = img.size
        th, tw = output_size
        if w == tw and h == th:
            return [0] * n, [0] * n, th, tw
        i_list = [random.randint(0, h - th) for _ in range(n)]
        j_list = [random.randint(0, w - tw) for _ in range(n)]
        return i_list, j_list, th, tw

    @staticmethod
    def n_random_crops(img, x, y, h, w):
        crops = []
        for i in range(len(x)):
            new_crop = img.crop((y[i], x[i], y[i] + w, x[i] + h))
            crops.append(new_crop)
        return tuple(crops)

    def get_images(self, index):
        input_name = self.input_names[index]
        gt_name = self.gt_names[index]
        img_id = os.path.splitext(os.path.basename(input_name))[0]

        input_img = PIL.Image.open(
            os.path.join(self.dir, input_name) if self.dir else input_name
        ).convert("RGB")
        gt_img = PIL.Image.open(
            os.path.join(self.dir, gt_name) if self.dir else gt_name
        ).convert("RGB")

        if self.parse_patches:
            i, j, h, w = self.get_params(
                input_img, (self.patch_size, self.patch_size), self.n
            )
            input_crops = self.n_random_crops(input_img, i, j, h, w)
            gt_crops = self.n_random_crops(gt_img, i, j, h, w)

            outputs = [
                torch.cat(
                    [self.transforms(input_crops[k]), self.transforms(gt_crops[k])],
                    dim=0,
                )
                for k in range(self.n)
            ]

            # Shape: (n, 6, H, W)
            return torch.stack(outputs, dim=0), img_id
        else:
            wd_new, ht_new = input_img.size
            if ht_new > wd_new and ht_new > 1024:
                wd_new = int(np.ceil(wd_new * 1024 / ht_new))
                ht_new = 1024
            elif ht_new <= wd_new and wd_new > 1024:
                ht_new = int(np.ceil(ht_new * 1024 / wd_new))
                wd_new = 1024

            wd_new = int(16 * np.ceil(wd_new / 16.0))
            ht_new = int(16 * np.ceil(ht_new / 16.0))

            # Pillow 10+ uses LANCZOS instead of ANTIALIAS
            input_img = input_img.resize((wd_new, ht_new), PIL.Image.LANCZOS)
            gt_img = gt_img.resize((wd_new, ht_new), PIL.Image.LANCZOS)

            # [clear, rainy]
            return (
                torch.cat(
                    [self.transforms(input_img), self.transforms(gt_img)], dim=0
                ),
                img_id,
            )

    def __getitem__(self, index):
        return self.get_images(index)

    def __len__(self):
        return len(self.input_names)