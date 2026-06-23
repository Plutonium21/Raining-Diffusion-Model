'''
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from pathlib import Path

import utils
from model.unet import DiffusionUNet

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def data_transform(X):
    return 2 * X - 1.0


def inverse_data_transform(X):
    return torch.clamp((X + 1.0) / 2.0, 0.0, 1.0)


class EMAHelper(object):
    def __init__(self, mu=0.9999):
        self.mu = mu
        self.shadow = {}

    def register(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name].data = (
                    (1.0 - self.mu) * param.data + self.mu * self.shadow[name].data
                )

    def ema(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name].data)

    def ema_copy(self, module):
        if isinstance(module, nn.DataParallel):
            inner_module = module.module
        else:
            inner_module = module
        loc_shadow = {}
        for name, param in inner_module.named_parameters():
            if param.requires_grad:
                loc_shadow[name] = param.data.clone()
        self.ema(module)
        return loc_shadow

    def restore(self, module, loc_shadow):
        if isinstance(module, nn.DataParallel):
            inner_module = module.module
        else:
            inner_module = module
        for name, param in inner_module.named_parameters():
            if param.requires_grad:
                param.data.copy_(loc_shadow[name])


class DenoisingDiffusion(object):
    def __init__(self, args, config):
        super().__init__()
        self.args = args
        self.config = config
        self.device = config.device

        self.model = DiffusionUNet(config)
        self.model.to(self.device)
        self.model = torch.nn.DataParallel(self.model)

        self.ema_helper = EMAHelper(mu=self.config.model.ema_rate)
        self.ema_helper.register(self.model)

        self.optimizer = utils.optimize.get_optimizer(
            self.config, self.model.parameters()
        )
        self.start_epoch, self.step = 0, 0

        betas = utils.logging.get_beta_schedule(
            beta_schedule=self.config.diffusion.beta_schedule,
            beta_start=self.config.diffusion.beta_start,
            beta_end=self.config.diffusion.beta_end,
            num_diffusion_timesteps=self.config.diffusion.num_diffusion_timesteps,
        )

        self.betas = torch.from_numpy(betas).float().to(self.device)
        self.num_timesteps = self.betas.shape[0]

        alphas = 1.0 - self.betas
        alphas_cumprod = alphas.cumprod(dim=0)
        self.alphas_cumprod_prev = torch.cat(
            [torch.ones(1).to(self.device), alphas_cumprod[:-1]], dim=0
        )
        self.sqrt_alphas_cumprod = alphas_cumprod.sqrt()
        self.sqrt_one_minus_alphas_cumprod = (1.0 - alphas_cumprod).sqrt()

        self.loss_fn = nn.MSELoss(reduction="mean")

    def load_ddm_ckpt(self, load_path, ema=False):
        checkpoint = utils.ckpt_utils.load_checkpoint(load_path, self.device)
        self.start_epoch = checkpoint["epoch"]
        self.step = checkpoint["step"]
        self.model.load_state_dict(checkpoint["state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.ema_helper.shadow = checkpoint["ema_shadow"]
        if ema:
            self.ema_helper.ema(self.model)
        print(
            f"=> Loaded checkpoint '{load_path}' "
            f"(epoch {self.start_epoch}, step {self.step})"
        )

    def train(self, train_loader, val_loader):
        cudnn.benchmark = True

        for epoch in range(self.start_epoch, self.config.training.n_epochs):
            print(f"--- Epoch {epoch} Training Cycle ---")
            for i, (x, y) in enumerate(train_loader):
                self.model.train()
                self.step += 1

                # x shape: [B, 6, H, W] = [clear(3), rainy(3)]
                x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
                x = x.to(self.device)
                b_sz, _, h_sz, w_sz = x.shape

                # Sample timestep and noise
                t = torch.randint(
                    0, self.num_timesteps, (b_sz,), device=self.device
                ).long()
                e = torch.randn(b_sz, 3, h_sz, w_sz, device=self.device)

                sqrt_alpha_t = self.sqrt_alphas_cumprod.index_select(0, t).view(
                    -1, 1, 1, 1
                )
                sqrt_one_minus_alpha_t = (
                    self.sqrt_one_minus_alphas_cumprod.index_select(0, t)
                    .view(-1, 1, 1, 1)
                )

                # CORRECT CHANNEL SEMANTICS:
                #  - condition = clear (first 3 channels), kept clean
                #  - target distribution = rainy (last 3 channels), diffused
                x_clear = data_transform(x[:, :3, :, :])    # clear condition
                x_rainy = data_transform(x[:, 3:6, :, :])   # rainy ground truth

                x_noisy_rainy = sqrt_alpha_t * x_rainy + sqrt_one_minus_alpha_t * e

                # UNet expects [clear, noisy_rainy]
                x_input_6ch = torch.cat([x_clear, x_noisy_rainy], dim=1)

                output_noise = self.model(x_input_6ch, t)
                loss = self.loss_fn(output_noise, e)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.ema_helper.update(self.model)

    def sample_image(self, x_cond, x, patch_locs=None, patch_size=None):
        """
        x_cond: [B, 3, H, W] clear condition (data‑transformed)
        x:      [B, 3, H, W] initial noisy rainy sample
        """
        skip = self.num_timesteps // self.args.sampling_timesteps
        seq = range(0, self.num_timesteps, skip)

        if patch_locs is not None:
            xs = utils.sampling.generalized_steps_overlapping(
                x,
                x_cond,
                seq,
                self.model,
                self.betas,
                eta=0.0,
                corners=patch_locs,
                p_size=patch_size,
            )
        else:
            xs = utils.sampling.generalized_steps(
                x, x_cond, seq, self.model, self.betas, eta=0.0
            )

        # xs[0][-1]: final denoised rainy image
        return xs[0][-1]

    def sample_validation_patches(self, val_loader, step):
        image_folder = os.path.join(
            self.args.image_folder,
            self.config.data.dataset + str(self.config.data.image_size),
        )

        with torch.no_grad():
            for i, (x, y) in enumerate(val_loader):
                x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
                break

            n = x.size(0)
            # clear condition
            x_cond = data_transform(x[:, :3, :, :].to(self.device))
            # random rainy initial sample
            x = torch.randn(
                n,
                3,
                self.config.data.image_size,
                self.config.data.image_size,
                device=self.device,
            )
            x = self.sample_image(x_cond, x)

            x = inverse_data_transform(x)
            x_cond = inverse_data_transform(x_cond)

            os.makedirs(image_folder, exist_ok=True)
            utils.ckpt_utils.save_image(
                x, os.path.join(image_folder, f"pixels_step_{step}.png")
            )
            utils.ckpt_utils.save_image(
                x_cond, os.path.join(image_folder, f"cond_step_{step}.png")
            )
'''


'''
Loss printing: every 50 steps you’ll see [Epoch X | Step Y] loss = ... in the console.

Checkpoint saving: every snapshot_freq steps (from your YAML) it saves PROJECT_ROOT/ckpts/{dataset}_ddpm.pth.tar, e.g. OutdoorRain_ddpm.pth.tar.

Resumable: load_ddm_ckpt restores epoch, step, model, optimizer, and EMA shadow, and we’ll hook --resume into this next.
'''
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from pathlib import Path

import utils
from model.unet import DiffusionUNet

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def data_transform(X):
    return 2 * X - 1.0


def inverse_data_transform(X):
    return torch.clamp((X + 1.0) / 2.0, 0.0, 1.0)


class EMAHelper(object):
    def __init__(self, mu=0.9999):
        self.mu = mu
        self.shadow = {}

    def register(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name].data = (
                    (1.0 - self.mu) * param.data + self.mu * self.shadow[name].data
                )

    def ema(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name].data)

    def ema_copy(self, module):
        if isinstance(module, nn.DataParallel):
            inner_module = module.module
        else:
            inner_module = module
        loc_shadow = {}
        for name, param in inner_module.named_parameters():
            if param.requires_grad:
                loc_shadow[name] = param.data.clone()
        self.ema(module)
        return loc_shadow

    def restore(self, module, loc_shadow):
        if isinstance(module, nn.DataParallel):
            inner_module = module.module
        else:
            inner_module = module
        for name, param in inner_module.named_parameters():
            if param.requires_grad:
                param.data.copy_(loc_shadow[name])


class DenoisingDiffusion(object):
    def __init__(self, args, config):
        super().__init__()
        self.args = args
        self.config = config
        self.device = config.device

        self.model = DiffusionUNet(config)
        self.model.to(self.device)
        self.model = torch.nn.DataParallel(self.model)

        self.ema_helper = EMAHelper(mu=self.config.model.ema_rate)
        self.ema_helper.register(self.model)

        self.optimizer = utils.optimize.get_optimizer(
            self.config, self.model.parameters()
        )
        self.start_epoch, self.step = 0, 0

        betas = utils.ckpt_utils.get_beta_schedule(
            beta_schedule=self.config.diffusion.beta_schedule,
            beta_start=self.config.diffusion.beta_start,
            beta_end=self.config.diffusion.beta_end,
            num_diffusion_timesteps=self.config.diffusion.num_diffusion_timesteps,
        )

        self.betas = torch.from_numpy(betas).float().to(self.device)
        self.num_timesteps = self.betas.shape[0]

        alphas = 1.0 - self.betas
        alphas_cumprod = alphas.cumprod(dim=0)
        self.alphas_cumprod_prev = torch.cat(
            [torch.ones(1).to(self.device), alphas_cumprod[:-1]], dim=0
        )
        self.sqrt_alphas_cumprod = alphas_cumprod.sqrt()
        self.sqrt_one_minus_alphas_cumprod = (1.0 - alphas_cumprod).sqrt()

        self.loss_fn = nn.MSELoss(reduction="mean")

    def load_ddm_ckpt(self, load_path, ema=False):
        checkpoint = utils.ckpt_utils.load_checkpoint(load_path, self.device)
        self.start_epoch = checkpoint["epoch"]
        self.step = checkpoint["step"]
        self.model.load_state_dict(checkpoint["state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.ema_helper.shadow = checkpoint["ema_shadow"]
        if ema:
            self.ema_helper.ema(self.model)
        print(
            f"=> Loaded checkpoint '{load_path}' "
            f"(epoch {self.start_epoch}, step {self.step})"
        )

    def _save_checkpoint(self, epoch):
        ckpt_dir = PROJECT_ROOT / "ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        # Name like OutdoorRain_ddpm.pth.tar
        base = f"{self.config.data.dataset}_ddpm"
        filename = ckpt_dir / base

        state = {
            "epoch": epoch,
            "step": self.step,
            "state_dict": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "ema_shadow": self.ema_helper.shadow,
        }
        utils.ckpt_utils.save_checkpoint(state, filename=str(filename))
        print(f"=> Saved checkpoint: {filename}.pth.tar")

    def train(self, train_loader, val_loader):
        cudnn.benchmark = True

        print_freq = 50
        snapshot_freq = self.config.training.snapshot_freq

        for epoch in range(self.start_epoch, self.config.training.n_epochs):
            print(f"--- Epoch {epoch} Training Cycle ---")
            for i, (x, y) in enumerate(train_loader):
                self.model.train()
                self.step += 1

                x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
                x = x.to(self.device)
                b_sz, _, h_sz, w_sz = x.shape

                t = torch.randint(
                    0, self.num_timesteps, (b_sz,), device=self.device
                ).long()
                e = torch.randn(b_sz, 3, h_sz, w_sz, device=self.device)

                sqrt_alpha_t = self.sqrt_alphas_cumprod.index_select(0, t).view(
                    -1, 1, 1, 1
                )
                sqrt_one_minus_alpha_t = (
                    self.sqrt_one_minus_alphas_cumprod.index_select(0, t)
                    .view(-1, 1, 1, 1)
                )

                # condition = clear (first 3 channels, undiffused)
                x_clear = data_transform(x[:, :3, :, :])
                # target distribution = rainy (last 3 channels, diffused)
                x_rainy = data_transform(x[:, 3:6, :, :])

                x_noisy_rainy = sqrt_alpha_t * x_rainy + sqrt_one_minus_alpha_t * e

                # [clear, noisy_rainy] to match UNet forward()
                x_input_6ch = torch.cat([x_clear, x_noisy_rainy], dim=1)

                output_noise = self.model(x_input_6ch, t)
                loss = self.loss_fn(output_noise, e)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.ema_helper.update(self.model)

                if self.step % print_freq == 0:
                    print(
                        f"[Epoch {epoch} | Step {self.step}] "
                        f"loss = {loss.item():.6f}"
                    )

                if self.step % snapshot_freq == 0:
                    self._save_checkpoint(epoch)

            # Optional: save at end of each epoch
            # self._save_checkpoint(epoch)

    def sample_image(self, x_cond, x, patch_locs=None, patch_size=None):
        skip = self.num_timesteps // self.args.sampling_timesteps
        seq = range(0, self.num_timesteps, skip)

        if patch_locs is not None:
            xs = utils.sampling.generalized_steps_overlapping(
                x,
                x_cond,
                seq,
                self.model,
                self.betas,
                eta=0.0,
                corners=patch_locs,
                p_size=patch_size,
            )
        else:
            xs = utils.sampling.generalized_steps(
                x, x_cond, seq, self.model, self.betas, eta=0.0
            )

        return xs[0][-1]

    def sample_validation_patches(self, val_loader, step):
        image_folder = os.path.join(
            self.args.image_folder,
            self.config.data.dataset + str(self.config.data.image_size),
        )

        with torch.no_grad():
            for i, (x, y) in enumerate(val_loader):
                x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
                break
            n = x.size(0)
            x_cond = data_transform(x[:, :3, :, :].to(self.device))
            x = torch.randn(
                n,
                3,
                self.config.data.image_size,
                self.config.data.image_size,
                device=self.device,
            )
            x = self.sample_image(x_cond, x)

            x = inverse_data_transform(x)
            x_cond = inverse_data_transform(x_cond)

            os.makedirs(image_folder, exist_ok=True)
            utils.ckpt_utils.save_image(
                x, os.path.join(image_folder, f"pixels_step_{step}.png")
            )
            utils.ckpt_utils.save_image(
                x_cond, os.path.join(image_folder, f"cond_step_{step}.png")
            )