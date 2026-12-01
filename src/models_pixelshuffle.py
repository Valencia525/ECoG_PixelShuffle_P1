"""Arquitectura A5-PixelShuffle: f->2f->4f->8f->8f, kernels [5,5,7,7,7]/[7,7,7,5,5] y PixelShuffle 1D depthwise."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class ChannelLayerNorm(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class ConvNormAct(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        padding = dilation * (kernel - 1) // 2
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=kernel, padding=padding, dilation=dilation, bias=False)
        self.norm = ChannelLayerNorm(c_out)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.norm(self.conv(x))))


class PixelShuffle1DDepthwise(nn.Module):
    """Sub-Pixel Convolution 1D depthwise: Conv1d(C -> 2C, k=3, groups=C) + intercalado temporal T -> 2T."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.proj = nn.Conv1d(
            channels, 2 * channels, kernel_size=kernel_size, padding=padding, groups=channels, bias=False
        )
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        y = self.proj(x)
        return y.view(b, c, 2, t).permute(0, 1, 3, 2).contiguous().view(b, c, t * 2)


class DecoderBlockPS(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, kernel: int, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        self.upsample = PixelShuffle1DDepthwise(in_ch, kernel_size=3)
        self.conv_block = ConvNormAct(in_ch + skip_ch, out_ch, kernel=kernel, dilation=dilation, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        if x.shape[-1] != skip.shape[-1]:
            raise ValueError(f"Longitud tras PixelShuffle ({x.shape[-1]}) != skip ({skip.shape[-1]})")
        return self.conv_block(torch.cat([x, skip], dim=1))


class A5PixelShuffleNet(nn.Module):
    def __init__(
        self,
        n_inputs: int,
        base_filters: int,
        n_outputs: int = 5,
        window: int = 256,
        encoder_kernels: list[int] | None = None,
        encoder_dilations: list[int] | None = None,
        decoder_kernels: list[int] | None = None,
        channel_multipliers: list[int] | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_inputs = n_inputs
        self.base_filters = base_filters
        self.n_outputs = n_outputs
        self.window = window

        mults = channel_multipliers or [1, 2, 4, 8, 8]
        enc_k = encoder_kernels or [5, 5, 7, 7, 7]
        enc_d = encoder_dilations or [1, 2, 3, 1, 2]
        dec_k = decoder_kernels or [7, 7, 7, 5, 5]

        enc_channels = [base_filters * m for m in mults]
        dec_channels = list(reversed(enc_channels))

        self.stem = ConvNormAct(n_inputs, base_filters, kernel=3, dilation=1, dropout=dropout)
        self.encoder = nn.ModuleList()
        c_in = base_filters
        for c_out, k, d in zip(enc_channels, enc_k, enc_d):
            self.encoder.append(ConvNormAct(c_in, c_out, kernel=k, dilation=d, dropout=dropout))
            c_in = c_out

        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

        self.decoder = nn.ModuleList()
        in_ch = enc_channels[-1]
        for skip_ch, out_ch, k in zip(reversed(enc_channels), dec_channels, dec_k):
            self.decoder.append(DecoderBlockPS(in_ch, skip_ch, out_ch, kernel=k, dilation=1, dropout=dropout))
            in_ch = out_ch

        self.head = nn.Conv1d(in_ch, n_outputs, kernel_size=1)
        self.architecture_summary = {
            "encoder_channels": enc_channels,
            "decoder_channels": dec_channels,
            "encoder_kernels": enc_k,
            "encoder_dilations": enc_d,
            "decoder_kernels": dec_k,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.flatten(1, 2)
        if x.shape[1] != self.n_inputs or x.shape[-1] != self.window:
            raise ValueError(f"Entrada {tuple(x.shape)} inválida; esperada (B, {self.n_inputs}, {self.window})")

        x = self.stem(x)
        skips: list[torch.Tensor] = []
        for enc_block in self.encoder:
            x = enc_block(x)
            skips.append(x)
            x = self.pool(x)

        for dec_block, skip in zip(self.decoder, reversed(skips)):
            x = dec_block(x, skip)

        return self.head(x)


def build_a5_pixelshuffle(n_inputs: int, base_filters: int, cfg: dict[str, Any]) -> A5PixelShuffleNet:
    arch = cfg["architecture"]
    return A5PixelShuffleNet(
        n_inputs=n_inputs,
        base_filters=base_filters,
        n_outputs=len(cfg["data"]["fingers"]),
        window=cfg["preprocessing_p1"]["window"],
        encoder_kernels=list(arch["encoder_kernels"]),
        encoder_dilations=list(arch["encoder_dilations"]),
        decoder_kernels=list(arch["decoder_kernels"]),
        channel_multipliers=list(arch["channel_multipliers"]),
        dropout=float(arch["dropout"]),
    )


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
