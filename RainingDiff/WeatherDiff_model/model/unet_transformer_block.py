# UNET WITH CROSS ATTENTION FOR CLEAR→RAINY SYNTHESIS

import math
import torch
import torch.nn as nn


def get_timestep_embedding(timesteps, embedding_dim):
    assert len(timesteps.shape) == 1
    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb)
    emb = emb.to(device=timesteps.device)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb


def nonlinearity(x):
    # swish
    return x * torch.sigmoid(x)


def Normalize(in_channels):
    return torch.nn.GroupNorm(
        num_groups=32, num_channels=in_channels, eps=1e-6, affine=True
    )


class Upsample(nn.Module):
    def __init__(self, in_channels, with_conv):
        super().__init__()
        self.with_conv = with_conv
        if self.with_conv:
            self.conv = torch.nn.Conv2d(
                in_channels, in_channels, kernel_size=3, stride=1, padding=1
            )

    def forward(self, x):
        x = torch.nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")
        if self.with_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    def __init__(self, in_channels, with_conv):
        super().__init__()
        self.with_conv = with_conv
        if self.with_conv:
            self.conv = torch.nn.Conv2d(
                in_channels, in_channels, kernel_size=3, stride=2, padding=0
            )

    def forward(self, x):
        if self.with_conv:
            pad = (0, 1, 0, 1)
            x = torch.nn.functional.pad(x, pad, mode="constant", value=0)
            x = self.conv(x)
        else:
            x = torch.nn.functional.avg_pool2d(x, kernel_size=2, stride=2)
        return x


class ResnetBlock(nn.Module):
    def __init__(self, *, in_channels, out_channels=None, temb_channels, dropout):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels

        self.norm1 = Normalize(in_channels)
        self.conv1 = torch.nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        self.temb_proj = torch.nn.Linear(temb_channels, out_channels)
        self.norm2 = Normalize(out_channels)
        self.dropout = torch.nn.Dropout(dropout)
        self.conv2 = torch.nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1
        )

        if self.in_channels != self.out_channels:
            self.nin_shortcut = torch.nn.Conv2d(
                in_channels, out_channels, kernel_size=1, stride=1, padding=0
            )

    def forward(self, x, temb):
        h = x
        h = self.norm1(h)
        h = nonlinearity(h)
        h = self.conv1(h)

        h = h + self.temb_proj(nonlinearity(temb))[:, :, None, None]

        h = self.norm2(h)
        h = nonlinearity(h)
        h = self.dropout(h)
        h = self.conv2(h)

        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)

        return x + h

class SimpleTransformerBlock(nn.Module):
    """
    Lightweight self-attention + MLP block for low-res feature maps.
    No time embedding inside
    to be run after a ResnetBlock that already saw temb.
    """
    def __init__(self, dim, num_heads=4, mlp_ratio=2.0):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.mlp_hidden_dim = int(dim * mlp_ratio)
    
        # Layer norms over channels
        self.norm1 = Normalize(dim)
        self.norm2 = Normalize(dim)

        # Attention: conv projections to keep 2D structure
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)

        # MLP: 1x1 conv -> GELU -> 1x1 conv
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, self.mlp_hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(self.mlp_hidden_dim, dim, kernel_size=1),
        )

    def forward(self, x):
        """
        x: [B, C, H, W]
        """
        b, c, h, w = x.shape

        # Self-attention
        h1 = self.norm1(x)
        qkv = self.qkv(h1)                    # [B, 3C, H, W]
        q, k, v = torch.chunk(qkv, 3, dim=1)  # each [B, C, H, W]

        # Flatten spatial dims → [B, heads, HW, C_head]
        def reshape_heads(t):
            B, C, H, W = t.shape
            head_dim = C // self.num_heads
            t = t.view(B, self.num_heads, head_dim, H * W)  # [B, h, d, HW]
            t = t.permute(0, 1, 3, 2)                       # [B, h, HW, d]
            return t

        q_ = reshape_heads(q)
        k_ = reshape_heads(k)
        v_ = reshape_heads(v)

        attn = torch.matmul(q_, k_.transpose(-2, -1)) * (q_.shape[-1] ** -0.5)
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v_)                       # [B, h, HW, d]

        # Merge heads back
        out = out.permute(0, 1, 3, 2).contiguous()         # [B, h, d, HW]
        out = out.view(b, c, h, w)                         # [B, C, H, W]
        out = self.proj(out)

        x = x + out

        # MLP
        h2 = self.norm2(x)
        h2 = self.mlp(h2)
        x = x + h2

        return x

class CrossAttnBlock(nn.Module):
    """
    Cross attention from clear-image context to noisy rainy features.
    """

    def __init__(self, in_channels, context_channels):
        super().__init__()
        self.in_channels = in_channels
        self.norm = Normalize(in_channels)

        self.q = torch.nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.k = torch.nn.Conv2d(context_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.v = torch.nn.Conv2d(context_channels, in_channels, kernel_size=1, stride=1, padding=0)

        self.proj_out = torch.nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x, context):
        h_ = self.norm(x)
        q = self.q(h_)

        # Resize context if needed
        if context.shape[2:] != q.shape[2:]:
            context = torch.nn.functional.interpolate(
                context, size=q.shape[2:], mode="bilinear", align_corners=False
            )

        k = self.k(context)
        v = self.v(context)

        b, c, h, w = q.shape
        q = q.view(b, c, h * w).permute(0, 2, 1)  # [B, HW_q, C]
        k = k.view(b, c, -1)                      # [B, C, HW_k]
        v = v.view(b, c, -1)                      # [B, C, HW_k]

        # Scaled dot‑product attention: w_ [B, HW_q, HW_k]
        w_ = torch.bmm(q, k) * (int(c) ** -0.5)
        w_ = torch.nn.functional.softmax(w_, dim=-1)

        # Aggregate values: v [B, C, HW_k], w_.T [B, HW_k, HW_q] → [B, C, HW_q]
        w_T = w_.permute(0, 2, 1)
        h_out = torch.bmm(v, w_T)
        h_out = h_out.view(b, c, h, w)

        return x + self.proj_out(h_out)


class DiffusionUNet(nn.Module):
    """
    Conditional UNet:
      Input tensor to forward(): [clear(3), noisy_rainy(3)].
      Internally:
        - clear branch → clear_extractor → context for cross‑attn
        - noisy_rainy branch → conv_in -> ResBlocks + CrossAttn
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        ch, out_ch, ch_mult = (
            config.model.ch,
            config.model.out_ch,
            tuple(config.model.ch_mult),
        )
        num_res_blocks = config.model.num_res_blocks
        attn_resolutions = config.model.attn_resolutions
        dropout = config.model.dropout
        resolution = config.data.image_size
        resamp_with_conv = config.model.resamp_with_conv

        self.ch = ch
        self.temb_ch = self.ch * 4
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution

        # The noisy rainy stream is 3 channels; clear comes in separately
        self.in_channels = 3

        # Clear image feature extractor
        self.context_ch = ch * 2
        self.clear_extractor = nn.Sequential(
            torch.nn.Conv2d(3, ch, kernel_size=3, padding=1),
            torch.nn.SiLU(),
            torch.nn.Conv2d(ch, self.context_ch, kernel_size=3, stride=2, padding=1),
            torch.nn.SiLU(),
            torch.nn.Conv2d(self.context_ch, self.context_ch, kernel_size=3, padding=1),
        )

        # Timestep embedding
        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList(
            [
                torch.nn.Linear(self.ch, self.temb_ch),
                torch.nn.Linear(self.temb_ch, self.temb_ch),
            ]
        )
        
        '''
        # Down path
        self.conv_in = torch.nn.Conv2d(
            self.in_channels, self.ch, kernel_size=3, stride=1, padding=1
        )

        curr_res = resolution
        in_ch_mult = (1,) + ch_mult
        self.down = nn.ModuleList()
        block_in = None

        #down transformer
        self.down_trans = nn.ModuleList([None] * self.num_resolutions)
        
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]

            # One CrossAttnBlock per ResnetBlock when attn is enabled
            for i_block in range(self.num_res_blocks):
                block.append(
                    ResnetBlock(
                        in_channels=block_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout,
                    )
                )
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(
                        CrossAttnBlock(block_in, context_channels=self.context_ch)
                    )

            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, resamp_with_conv)
                curr_res = curr_res // 2

            self.down.append(down)
            
            # After appending down, transformer block and the lowest/deepest level
            if i_level == self.num_resolutions - 1:
                self.down_trans[i_level] = SimpleTransformerBlock(dim=block_in, num_heads=4, mlp_ratio=2.0)
            else:
                self.down_trans[i_level] = None
'''
        # Down path
        self.conv_in = torch.nn.Conv2d(
            self.in_channels, self.ch, kernel_size=3, stride=1, padding=1
        )

        curr_res = resolution
        in_ch_mult = (1,) + ch_mult
        self.down = nn.ModuleList()
        self.down_trans = nn.ModuleList()  # one module per level
        block_in = None

        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]

            for i_block in range(self.num_res_blocks):
                block.append(
                    ResnetBlock(
                        in_channels=block_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout,
                    )
                )
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(
                        CrossAttnBlock(block_in, context_channels=self.context_ch)
                    )

            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, resamp_with_conv)
                curr_res = curr_res // 2

            self.down.append(down)

            # Transformer only at deepest encoder level, Identity elsewhere
            if i_level == self.num_resolutions - 1:
                self.down_trans.append(
                    SimpleTransformerBlock(dim=block_in, num_heads=4, mlp_ratio=2.0)
                )
            else:
                self.down_trans.append(nn.Identity())

        # Middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(
            in_channels=block_in,
            out_channels=block_in,
            temb_channels=self.temb_ch,
            dropout=dropout,
        )
        self.mid.attn_1 = CrossAttnBlock(block_in, context_channels=self.context_ch)
        self.mid.block_2 = ResnetBlock(
            in_channels=block_in,
            out_channels=block_in,
            temb_channels=self.temb_ch,
            dropout=dropout,
        )

        # NEW: one transformer block at bottleneck
        self.mid.trans = SimpleTransformerBlock(dim=block_in, num_heads=4, mlp_ratio=2.0)
        
        # Up path
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            skip_in = ch * ch_mult[i_level]

            for i_block in range(self.num_res_blocks + 1):
                if i_block == self.num_res_blocks:
                    skip_in = ch * in_ch_mult[i_level]
                block.append(
                    ResnetBlock(
                        in_channels=block_in + skip_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout,
                    )
                )
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(
                        CrossAttnBlock(block_in, context_channels=self.context_ch)
                    )

            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = Upsample(block_in, resamp_with_conv)
                curr_res = curr_res * 2

            # prepend to maintain correct order
            self.up.insert(0, up)

        # Output
        self.norm_out = Normalize(block_in)
        self.conv_out = torch.nn.Conv2d(
            block_in, out_ch, kernel_size=3, stride=1, padding=1
        )

    def forward(self, x_6ch, t, context=None, **kwargs):
        """
        x_6ch: [B, 6, H, W] = [clear(3), noisy_rainy(3)]
        """
        assert x_6ch.shape[2] == x_6ch.shape[3] == self.resolution

        # Split input into clear condition and noisy rainy target
        x_clear = x_6ch[:, :3, :, :]
        x_noisy = x_6ch[:, 3:, :, :]

        # Clear context features
        context = self.clear_extractor(x_clear)

        # Timestep embedding
        temb = get_timestep_embedding(t, self.ch)
        temb = self.temb.dense[0](temb)
        temb = nonlinearity(temb)
        temb = self.temb.dense[1](temb)

        # Down path
        '''       
        hs = [self.conv_in(x_noisy)]
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1], temb)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h, context=context)
                hs.append(h)
                
            # NEW: transformer only at deepest level (last i_level)
            if hasattr(self, "down_trans") and self.down_trans[i_level] is not None:
                h = self.down_trans[i_level](hs[-1])
                hs[-1] = h
                
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))
        '''            
        hs = [self.conv_in(x_noisy)]
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1], temb)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h, context=context)
                hs.append(h)

            # Transformer at this level (Identity on non-deepest levels)
            h = self.down_trans[i_level](hs[-1])
            hs[-1] = h

            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # Middle
        h = hs[-1]
        h = self.mid.block_1(h, temb)
        h = self.mid.attn_1(h, context=context)
        h = self.mid.block_2(h, temb)
        h = self.mid.trans(h)  #transformer bloack at lowest level

        # Up path
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                h = self.up[i_level].block[i_block](
                    torch.cat([h, hs.pop()], dim=1), temb
                )
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h, context=context)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        # Output head
        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        return h