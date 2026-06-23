python3 - << 'EOF'
import torch
#from configs import outdoorrain.yaml  # if you don't have this Python module, you can manually build a config, or skip this
from model.ddm import DenoisingDiffusion
from utils.train_diffusion import dict2namespace
import yaml, pathlib

# Load YAML like train_diffusion does
config_path = pathlib.Path("configs/outdoorrain.yaml")
config = yaml.safe_load(open(config_path, "r"))
config = dict2namespace(config)
config.device = torch.device("cpu")

class DummyArgs:
    sampling_timesteps = 25
    image_folder = "results/images/"
    resume = ""

args = DummyArgs()
ddm = DenoisingDiffusion(args, config)

x = torch.randn(2, 6, config.data.image_size, config.data.image_size)  # [B, 6, H, W]
t = torch.randint(0, ddm.num_timesteps, (2,))
with torch.no_grad():
    out = ddm.model(x, t)
print("Output shape:", out.shape)
EOF