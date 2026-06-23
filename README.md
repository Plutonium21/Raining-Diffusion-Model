# Raining Diffusion Model

This project trains a conditional denoising diffusion model to generate rainy images from clear images.

## Dataset

Download the dataset from: https://www.dropbox.com/sh/zpadllquvmaztib/AACmzqQmGrRMp7qqXjbb7Gfza?dl=0

Note: the clear images may be inside a folder named `gt` while the rainy images may be inside a different folder (most probably 'in'). Rename them to `clear` and `rainy` before using them.

Do not place the dataset inside the GitHub repository. After downloading it, arrange the folders like this locally:

```text
RainingDiff/
├── Datasets/
│   └── train/
│       ├── clear/
│       └── rainy/
└── WeatherDiff_model/
    ├── configs/
    ├── datasetgen/
    ├── model/
    ├── utils/
    ├── train.sh
    ├── inference.sh
    └── requirements.txt
```

## Filename convention used

Example pair:
- clear: `im_0001.png`
- rainy: `im_0001_s100_a04.png`

The loader matches rainy images to clear images by splitting the rainy filename at `_s`.

## Setup

From inside `RainingDiff/WeatherDiff_model`:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

If CUDA is available, PyTorch will use it automatically. Otherwise, the code falls back to CPU.

## Training

You can either run training directly:

```bash
python utils/train_diffusion.py --config outdoorrain.yaml
```

or use the helper bash script:

```bash
bash train.sh
```

### What `train.sh` does

- changes into the correct `WeatherDiff_model` directory automatically
- checks that Python is available
- checks that the dataset folders exist at `../Datasets/train/clear` and `../Datasets/train/rainy`
- checks that `configs/outdoorrain.yaml` exists
- creates `../ckpts/` if it is missing
- starts training with the correct config file

### Resume training from a checkpoint

```bash
bash train.sh --resume ../ckpts/OutdoorRain_ddpm.pth.tar
```

## Inference / Evaluation

Run inference with a trained checkpoint using:

```bash
bash inference.sh --resume ../ckpts/OutdoorRain_ddpm.pth.tar
```

### What `inference.sh` does

- changes into the correct `WeatherDiff_model` directory automatically
- checks that Python is available
- checks that the dataset folders exist
- checks that `configs/outdoorrain.yaml` exists
- checks that the checkpoint passed with `--resume` exists
- creates the output image folder if needed
- runs `utils/eval_diffusion.py` with the correct arguments

### Inference options

Basic usage:

```bash
bash inference.sh --resume ../ckpts/OutdoorRain_ddpm.pth.tar
```

Using a different checkpoint:

```bash
bash inference.sh --resume ../ckpts/OutdoorRain_ddpm_best.pth.tar
```

Using custom options:

```bash
bash inference.sh \
  --resume ../ckpts/OutdoorRain_ddpm_best.pth.tar \
  --config outdoorrain.yaml \
  --test_set rainfog \
  --sampling_timesteps 25 \
  --grid_r 16 \
  --image_folder results/images/
```

## Notes on bash scripts

- The bash scripts are intended for Linux, macOS, Git Bash, or WSL.
- If running on native Windows Command Prompt or PowerShell, use the Python commands directly unless `.bat` files are added.
- The scripts are designed to work as long as the directory structure shown above is followed exactly.

## Checkpoints

Model checkpoints are saved during training, so earlier saved versions can still be used if later epochs overfit.

## Notes

- The repository does not include the dataset.
- The code uses CUDA if available, otherwise CPU.
