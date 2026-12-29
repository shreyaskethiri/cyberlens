"""Clean, self-contained PyTorch architectures matching verified official checkpoints.

Each network mirrors the upstream layer hierarchy and parameter names verbatim while using
pure PyTorch tensor reshapes (avoiding runtime einops/pdb/basicsr import dependencies) so
pretrained checkpoints load with `strict=True` and export cleanly to ONNX/OpenVINO.
"""

from __future__ import annotations

import math
import numbers
from typing import Any, Dict, Iterable, List, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_state_dict_clean(model: nn.Module, checkpoint_obj: Any) -> Dict[str, Any]:
    """Unwrap common checkpoint envelopes and strip `module.` DataParallel prefixes cleanly."""
    if isinstance(checkpoint_obj, dict):
        if "params" in checkpoint_obj and isinstance(checkpoint_obj["params"], dict):
            raw_sd = checkpoint_obj["params"]
        elif "state_dict" in checkpoint_obj and isinstance(checkpoint_obj["state_dict"], dict):
            raw_sd = checkpoint_obj["state_dict"]
        elif "model_state_dict" in checkpoint_obj and isinstance(checkpoint_obj["model_state_dict"], dict):
            raw_sd = checkpoint_obj["model_state_dict"]
        elif "model" in checkpoint_obj and isinstance(checkpoint_obj["model"], dict):
            raw_sd = checkpoint_obj["model"]
        else:
            raw_sd = checkpoint_obj
    else:
        raise TypeError(f"Unsupported checkpoint container type: {type(checkpoint_obj).__name__}")

    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if not isinstance(k, str):
            continue
        nk = k[7:] if k.startswith("module.") else k
        cleaned[nk] = v
    model.load_state_dict(cleaned, strict=True)
    return {"num_tensors": len(cleaned)}


# ---------------------------------------------------------------------------
# 1. Zero-DCE++ (Li et al., TPAMI 2021) — Low-Light Curve Estimation
# ---------------------------------------------------------------------------

class CSDN_Tem(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.depth_conv = nn.Conv2d(
            in_channels=in_ch, out_channels=in_ch, kernel_size=3, stride=1, padding=1, groups=in_ch
        )
        self.point_conv = nn.Conv2d(
            in_channels=in_ch, out_channels=out_ch, kernel_size=1, stride=1, padding=0, groups=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.point_conv(self.depth_conv(x))


class ZeroDCEPlusPlus(nn.Module):
    """Official Zero-DCE++ `enhance_net_nopool` layer layout."""

    def __init__(self, scale_factor: int = 1) -> None:
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.scale_factor = int(scale_factor)
        number_f = 32
        self.e_conv1 = CSDN_Tem(3, number_f)
        self.e_conv2 = CSDN_Tem(number_f, number_f)
        self.e_conv3 = CSDN_Tem(number_f, number_f)
        self.e_conv4 = CSDN_Tem(number_f, number_f)
        self.e_conv5 = CSDN_Tem(number_f * 2, number_f)
        self.e_conv6 = CSDN_Tem(number_f * 2, number_f)
        self.e_conv7 = CSDN_Tem(number_f * 2, 3)

    def enhance(self, x: torch.Tensor, x_r: torch.Tensor) -> torch.Tensor:
        for _ in range(8):
            x = x + x_r * (x * x - x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale_factor == 1:
            x_down = x
        else:
            x_down = F.interpolate(x, scale_factor=1.0 / self.scale_factor, mode="bilinear", align_corners=False)

        x1 = self.relu(self.e_conv1(x_down))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], dim=1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], dim=1)))
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], dim=1)))
        if self.scale_factor != 1:
            x_r = F.interpolate(x_r, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.enhance(x, x_r)


# ---------------------------------------------------------------------------
# 2. AOD-Net (Li et al., ICCV 2017) — All-in-One Dehazing Network
# ---------------------------------------------------------------------------

class AODNet(nn.Module):
    """Official AOD-Net (`dehaze_net`) layer layout."""

    def __init__(self) -> None:
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.e_conv1 = nn.Conv2d(3, 3, 1, 1, 0, bias=True)
        self.e_conv2 = nn.Conv2d(3, 3, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(6, 3, 5, 1, 2, bias=True)
        self.e_conv4 = nn.Conv2d(6, 3, 7, 1, 3, bias=True)
        self.e_conv5 = nn.Conv2d(12, 3, 3, 1, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(torch.cat((x1, x2), dim=1)))
        x4 = self.relu(self.e_conv4(torch.cat((x2, x3), dim=1)))
        x5 = self.relu(self.e_conv5(torch.cat((x1, x2, x3, x4), dim=1)))
        clean_image = self.relu((x5 * x) - x5 + 1.0)
        return torch.clamp(clean_image, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 3. FastDVDnet (Tassano et al., CVPR 2020) — Multi-Frame Video Denoising
# ---------------------------------------------------------------------------

class _CvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.convblock = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convblock(x)


class _InputCvBlock(nn.Module):
    def __init__(self, num_in_frames: int, out_ch: int) -> None:
        super().__init__()
        self.interm_ch = 30
        self.convblock = nn.Sequential(
            nn.Conv2d(
                num_in_frames * 4,
                num_in_frames * self.interm_ch,
                kernel_size=3,
                padding=1,
                groups=num_in_frames,
                bias=False,
            ),
            nn.BatchNorm2d(num_in_frames * self.interm_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_in_frames * self.interm_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convblock(x)


class _DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.convblock = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            _CvBlock(out_ch, out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convblock(x)


class _UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.convblock = nn.Sequential(
            _CvBlock(in_ch, in_ch),
            nn.Conv2d(in_ch, out_ch * 4, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convblock(x)


class _OutputCvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.convblock = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convblock(x)


class _DenBlock(nn.Module):
    def __init__(self, num_input_frames: int = 3) -> None:
        super().__init__()
        self.chs_lyr0 = 32
        self.chs_lyr1 = 64
        self.chs_lyr2 = 128
        self.inc = _InputCvBlock(num_in_frames=num_input_frames, out_ch=self.chs_lyr0)
        self.downc0 = _DownBlock(in_ch=self.chs_lyr0, out_ch=self.chs_lyr1)
        self.downc1 = _DownBlock(in_ch=self.chs_lyr1, out_ch=self.chs_lyr2)
        self.upc2 = _UpBlock(in_ch=self.chs_lyr2, out_ch=self.chs_lyr1)
        self.upc1 = _UpBlock(in_ch=self.chs_lyr1, out_ch=self.chs_lyr0)
        self.outc = _OutputCvBlock(in_ch=self.chs_lyr0, out_ch=3)

    def forward(
        self,
        in0: torch.Tensor,
        in1: torch.Tensor,
        in2: torch.Tensor,
        noise_map: torch.Tensor,
    ) -> torch.Tensor:
        x0 = self.inc(torch.cat((in0, noise_map, in1, noise_map, in2, noise_map), dim=1))
        x1 = self.downc0(x0)
        x2 = self.downc1(x1)
        x2 = self.upc2(x2)
        x1 = self.upc1(x1 + x2)
        x = self.outc(x0 + x1)
        return in1 - x


class FastDVDnet(nn.Module):
    """Official FastDVDnet architecture taking `[B, 15, H, W]` + noise_map `[B, 1, H, W]`."""

    def __init__(self, num_input_frames: int = 5) -> None:
        super().__init__()
        self.num_input_frames = num_input_frames
        self.temp1 = _DenBlock(num_input_frames=3)
        self.temp2 = _DenBlock(num_input_frames=3)

    def forward(self, x: torch.Tensor, noise_map: torch.Tensor) -> torch.Tensor:
        frames = [x[:, 3 * m : 3 * m + 3, :, :] for m in range(self.num_input_frames)]
        x20 = self.temp1(frames[0], frames[1], frames[2], noise_map)
        x21 = self.temp1(frames[1], frames[2], frames[3], noise_map)
        x22 = self.temp1(frames[2], frames[3], frames[4], noise_map)
        return torch.clamp(self.temp2(x20, x21, x22, noise_map), 0.0, 1.0)


# ---------------------------------------------------------------------------
# 4. Retinexformer (Cai et al., ICCV 2023) — One-Stage Illumination-Guided
# ---------------------------------------------------------------------------

class _RFPreNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module) -> None:
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self.fn(self.norm(x), *args, **kwargs)


class _RFGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x)


class Illumination_Estimator(nn.Module):
    def __init__(self, n_fea_middle: int, n_fea_in: int = 4, n_fea_out: int = 3) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(n_fea_in, n_fea_middle, kernel_size=1, bias=True)
        self.depth_conv = nn.Conv2d(n_fea_middle, n_fea_middle, kernel_size=5, padding=2, bias=True, groups=n_fea_in)
        self.conv2 = nn.Conv2d(n_fea_middle, n_fea_out, kernel_size=1, bias=True)

    def forward(self, img: torch.Tensor):
        mean_c = img.mean(dim=1, keepdim=True)
        inp = torch.cat([img, mean_c], dim=1)
        x_1 = self.conv1(inp)
        illu_fea = self.depth_conv(x_1)
        illu_map = self.conv2(illu_fea)
        return illu_fea, illu_map


class IG_MSA(nn.Module):
    def __init__(self, dim: int, dim_head: int = 64, heads: int = 8) -> None:
        super().__init__()
        self.num_heads = heads
        self.dim_head = dim_head
        self.to_q = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_k = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_v = nn.Linear(dim, dim_head * heads, bias=False)
        self.rescale = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj = nn.Linear(dim_head * heads, dim, bias=True)
        self.pos_emb = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
            _RFGELU(),
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
        )
        self.dim = dim

    def forward(self, x_in: torch.Tensor, illu_fea_trans: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x_in.shape
        n = h * w
        x = x_in.reshape(b, n, c)
        q_inp = self.to_q(x)
        k_inp = self.to_k(x)
        v_inp = self.to_v(x)
        illu_flat = illu_fea_trans.reshape(b, n, -1)

        # Reshape [b, n, heads*dim_head] -> [b, heads, n, dim_head] cleanly without einops
        q = q_inp.reshape(b, n, self.num_heads, self.dim_head).permute(0, 2, 1, 3)
        k = k_inp.reshape(b, n, self.num_heads, self.dim_head).permute(0, 2, 1, 3)
        v = v_inp.reshape(b, n, self.num_heads, self.dim_head).permute(0, 2, 1, 3)
        illu_attn = illu_flat.reshape(b, n, self.num_heads, self.dim_head).permute(0, 2, 1, 3)

        v = v * illu_attn
        q = F.normalize(q.transpose(-2, -1), dim=-1, p=2)
        k = F.normalize(k.transpose(-2, -1), dim=-1, p=2)
        v = v.transpose(-2, -1)
        attn = (k @ q.transpose(-2, -1)) * self.rescale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).permute(0, 3, 1, 2).reshape(b, n, self.num_heads * self.dim_head)
        out_c = self.proj(out).reshape(b, h, w, c)
        out_p = self.pos_emb(v_inp.reshape(b, h, w, c).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return out_c + out_p


class _RFFeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim * mult, 1, 1, bias=False),
            _RFGELU(),
            nn.Conv2d(dim * mult, dim * mult, 3, 1, 1, bias=False, groups=dim * mult),
            _RFGELU(),
            nn.Conv2d(dim * mult, dim, 1, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1)


class IGAB(nn.Module):
    def __init__(self, dim: int, dim_head: int = 64, heads: int = 8, num_blocks: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.ModuleList([
                IG_MSA(dim=dim, dim_head=dim_head, heads=heads),
                _RFPreNorm(dim, _RFFeedForward(dim=dim)),
            ])
            for _ in range(num_blocks)
        ])

    def forward(self, x: torch.Tensor, illu_fea: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        illu_t = illu_fea.permute(0, 2, 3, 1)
        for attn, ff in self.blocks:
            x = attn(x, illu_fea_trans=illu_t) + x
            x = ff(x) + x
        return x.permute(0, 3, 1, 2)


class _RF_Denoiser(nn.Module):
    def __init__(
        self,
        in_dim: int = 3,
        out_dim: int = 3,
        dim: int = 40,
        level: int = 2,
        num_blocks: Sequence[int] = (1, 2, 2),
    ) -> None:
        super().__init__()
        self.dim = dim
        self.level = level
        self.embedding = nn.Conv2d(in_dim, self.dim, 3, 1, 1, bias=False)
        self.encoder_layers = nn.ModuleList([])
        dim_level = dim
        for i in range(level):
            self.encoder_layers.append(
                nn.ModuleList([
                    IGAB(dim=dim_level, num_blocks=num_blocks[i], dim_head=dim, heads=dim_level // dim),
                    nn.Conv2d(dim_level, dim_level * 2, 4, 2, 1, bias=False),
                    nn.Conv2d(dim_level, dim_level * 2, 4, 2, 1, bias=False),
                ])
            )
            dim_level *= 2
        self.bottleneck = IGAB(dim=dim_level, dim_head=dim, heads=dim_level // dim, num_blocks=num_blocks[-1])
        self.decoder_layers = nn.ModuleList([])
        for i in range(level):
            self.decoder_layers.append(
                nn.ModuleList([
                    nn.ConvTranspose2d(dim_level, dim_level // 2, stride=2, kernel_size=2, padding=0, output_padding=0),
                    nn.Conv2d(dim_level, dim_level // 2, 1, 1, bias=False),
                    IGAB(dim=dim_level // 2, num_blocks=num_blocks[level - 1 - i], dim_head=dim, heads=(dim_level // 2) // dim),
                ])
            )
            dim_level //= 2
        self.mapping = nn.Conv2d(self.dim, out_dim, 3, 1, 1, bias=False)

    def forward(self, x: torch.Tensor, illu_fea: torch.Tensor) -> torch.Tensor:
        fea = self.embedding(x)
        fea_encoder = []
        illu_fea_list = []
        for igab, fea_down, illu_down in self.encoder_layers:
            fea = igab(fea, illu_fea)
            illu_fea_list.append(illu_fea)
            fea_encoder.append(fea)
            fea = fea_down(fea)
            illu_fea = illu_down(illu_fea)
        fea = self.bottleneck(fea, illu_fea)
        for i, (fea_up, fusion, dec_igab) in enumerate(self.decoder_layers):
            fea = fea_up(fea)
            fea = fusion(torch.cat([fea, fea_encoder[self.level - 1 - i]], dim=1))
            fea = dec_igab(fea, illu_fea_list[self.level - 1 - i])
        return self.mapping(fea) + x


class RetinexFormer_Single_Stage(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 3, n_feat: int = 40, level: int = 2, num_blocks=(1, 2, 2)) -> None:
        super().__init__()
        self.estimator = Illumination_Estimator(n_feat)
        self.denoiser = _RF_Denoiser(in_dim=in_channels, out_dim=out_channels, dim=n_feat, level=level, num_blocks=num_blocks)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        illu_fea, illu_map = self.estimator(img)
        input_img = img * illu_map + img
        return self.denoiser(input_img, illu_fea)


class RetinexFormer(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 3, n_feat: int = 40, stage: int = 1, num_blocks=(1, 2, 2)) -> None:
        super().__init__()
        self.stage = stage
        self.body = nn.Sequential(
            *[
                RetinexFormer_Single_Stage(in_channels=in_channels, out_channels=out_channels, n_feat=n_feat, level=2, num_blocks=num_blocks)
                for _ in range(stage)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.body(x), 0.0, 1.0)


# ---------------------------------------------------------------------------
# 5. Restormer (Zamir et al., CVPR 2022) — Real Denoising & Deraining
# ---------------------------------------------------------------------------

def _to_3d(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    return x.permute(0, 2, 3, 1).reshape(b, h * w, c)


def _to_4d(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    b, hw, c = x.shape
    return x.reshape(b, h, w, c).permute(0, 3, 1, 2)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape: int) -> None:
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)  # type: ignore[assignment]
        self.weight = nn.Parameter(torch.ones(torch.Size(normalized_shape)))
        self.normalized_shape = torch.Size(normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape: int) -> None:
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)  # type: ignore[assignment]
        self.weight = nn.Parameter(torch.ones(torch.Size(normalized_shape)))
        self.bias = nn.Parameter(torch.zeros(torch.Size(normalized_shape)))
        self.normalized_shape = torch.Size(normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class _RestormerLayerNorm(nn.Module):
    def __init__(self, dim: int, LayerNorm_type: str) -> None:
        super().__init__()
        self.body: nn.Module = BiasFree_LayerNorm(dim) if LayerNorm_type == "BiasFree" else WithBias_LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        return _to_4d(self.body(_to_3d(x)), h, w)


class _RestormerFeedForward(nn.Module):
    def __init__(self, dim: int, ffn_expansion_factor: float, bias: bool) -> None:
        super().__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1, groups=hidden_features * 2, bias=bias
        )
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        return self.project_out(x)


class _RestormerAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, bias: bool) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        c_head = c // self.num_heads
        q = q.reshape(b, self.num_heads, c_head, h * w)
        k = k.reshape(b, self.num_heads, c_head, h * w)
        v = v.reshape(b, self.num_heads, c_head, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        out = (attn @ v).reshape(b, c, h, w)
        return self.project_out(out)


class _RestormerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_expansion_factor: float, bias: bool, LayerNorm_type: str) -> None:
        super().__init__()
        self.norm1 = _RestormerLayerNorm(dim, LayerNorm_type)
        self.attn = _RestormerAttention(dim, num_heads, bias)
        self.norm2 = _RestormerLayerNorm(dim, LayerNorm_type)
        self.ffn = _RestormerFeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class _OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c: int = 3, embed_dim: int = 48, bias: bool = False) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _RestormerDownsample(nn.Module):
    def __init__(self, n_feat: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class _RestormerUpsample(nn.Module):
    def __init__(self, n_feat: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class Restormer(nn.Module):
    """Official Restormer architecture (Real Denoising uses BiasFree; Deraining uses WithBias)."""

    def __init__(
        self,
        inp_channels: int = 3,
        out_channels: int = 3,
        dim: int = 48,
        num_blocks: Sequence[int] = (4, 6, 6, 8),
        num_refinement_blocks: int = 4,
        heads: Sequence[int] = (1, 2, 4, 8),
        ffn_expansion_factor: float = 2.66,
        bias: bool = False,
        LayerNorm_type: str = "WithBias",
        dual_pixel_task: bool = False,
    ) -> None:
        super().__init__()
        self.patch_embed = _OverlapPatchEmbed(inp_channels, dim)
        self.encoder_level1 = nn.Sequential(
            *[_RestormerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[0])]
        )
        self.down1_2 = _RestormerDownsample(dim)
        self.encoder_level2 = nn.Sequential(
            *[_RestormerBlock(dim=int(dim * 2), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[1])]
        )
        self.down2_3 = _RestormerDownsample(int(dim * 2))
        self.encoder_level3 = nn.Sequential(
            *[_RestormerBlock(dim=int(dim * 4), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[2])]
        )
        self.down3_4 = _RestormerDownsample(int(dim * 4))
        self.latent = nn.Sequential(
            *[_RestormerBlock(dim=int(dim * 8), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[3])]
        )
        self.up4_3 = _RestormerUpsample(int(dim * 8))
        self.reduce_chan_level3 = nn.Conv2d(int(dim * 8), int(dim * 4), kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(
            *[_RestormerBlock(dim=int(dim * 4), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[2])]
        )
        self.up3_2 = _RestormerUpsample(int(dim * 4))
        self.reduce_chan_level2 = nn.Conv2d(int(dim * 4), int(dim * 2), kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(
            *[_RestormerBlock(dim=int(dim * 2), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[1])]
        )
        self.up2_1 = _RestormerUpsample(int(dim * 2))
        self.decoder_level1 = nn.Sequential(
            *[_RestormerBlock(dim=int(dim * 2), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[0])]
        )
        self.refinement = nn.Sequential(
            *[_RestormerBlock(dim=int(dim * 2), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_refinement_blocks)]
        )
        self.dual_pixel_task = dual_pixel_task
        if self.dual_pixel_task:
            self.skip_conv = nn.Conv2d(dim, int(dim * 2), kernel_size=1, bias=bias)
        self.output = nn.Conv2d(int(dim * 2), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, inp_img: torch.Tensor) -> torch.Tensor:
        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)

        inp_enc_level2 = self.down1_2(out_enc_level1)
        out_enc_level2 = self.encoder_level2(inp_enc_level2)

        inp_enc_level3 = self.down2_3(out_enc_level2)
        out_enc_level3 = self.encoder_level3(inp_enc_level3)

        inp_enc_level4 = self.down3_4(out_enc_level3)
        latent = self.latent(inp_enc_level4)

        inp_dec_level3 = self.reduce_chan_level3(torch.cat([self.up4_3(latent), out_enc_level3], dim=1))
        out_dec_level3 = self.decoder_level3(inp_dec_level3)

        inp_dec_level2 = self.reduce_chan_level2(torch.cat([self.up3_2(out_dec_level3), out_enc_level2], dim=1))
        out_dec_level2 = self.decoder_level2(inp_dec_level2)

        out_dec_level1 = self.decoder_level1(torch.cat([self.up2_1(out_dec_level2), out_enc_level1], dim=1))
        out_dec_level1 = self.refinement(out_dec_level1)

        if self.dual_pixel_task:
            out = self.output(out_dec_level1 + self.skip_conv(inp_enc_level1))
        else:
            out = self.output(out_dec_level1) + inp_img
        return torch.clamp(out, 0.0, 1.0)
