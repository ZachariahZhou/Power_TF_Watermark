"""Residual convolutional encoder and blind decoder (paper section III)."""

from dataclasses import dataclass
from math import ceil, prod

import torch
from torch import nn
from torch.nn import functional as F

from .preprocessing import SeriesTransform


@dataclass(frozen=True)
class ModelConfig:
    watermark_bits: int = 100
    compact: bool = False


def conv_block(in_channels: int, out_channels: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class Encoder(nn.Module):
    def __init__(self, grid: tuple[int, int], config: ModelConfig):
        super().__init__()
        self.grid = grid
        first, second, third, fourth = (8, 16, 24, 32) if config.compact else (32, 128, 1024, 2048)
        self.payload = nn.Linear(config.watermark_bits, prod(grid))
        self.down = nn.ModuleList(
            [
                conv_block(2, first, 1),
                conv_block(first, second, 2),
                conv_block(second, third, 2),
                conv_block(third, fourth, 2),
            ]
        )
        middle_up = 16 if config.compact else 256
        up_channels = [(fourth, third), (third, middle_up), (middle_up, 1)]
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(source, target, kernel_size=3, stride=2, padding=1)
            for source, target in up_channels
        )
        self.up_norm = nn.ModuleList(nn.BatchNorm2d(target) for _, target in up_channels)

    def forward(self, data: torch.Tensor, bits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        payload = self.payload(bits).relu().reshape(len(data), 1, *self.grid)
        current = torch.cat((payload, data), dim=1)
        down_shapes = []
        for block in self.down:
            current = block(current)
            down_shapes.append(current.shape[-2:])
        embedding = current
        for conv, norm, shape in zip(self.up, self.up_norm, reversed(down_shapes[:-1])):
            current = F.relu(norm(conv(current, output_size=shape)))
        return current.tanh(), embedding


class Decoder(nn.Module):
    def __init__(self, grid: tuple[int, int], config: ModelConfig):
        super().__init__()
        channels = (1, 8, 8, 16, 16, 32) if config.compact else (1, 32, 32, 64, 64, 128)
        self.features = nn.Sequential(
            *(
                conv_block(source, target, stride)
                for source, target, stride in zip(channels, channels[1:], (1, 2, 2, 2, 2))
            )
        )
        hidden = 64 if config.compact else 512
        height, width = grid
        self.logits = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels[-1] * ceil(height / 16) * ceil(width / 16), hidden),
            nn.ReLU(),
            nn.Linear(hidden, config.watermark_bits),
        )

    def forward(self, data: torch.Tensor) -> torch.Tensor:
        return self.logits(self.features(data))


class WatermarkModel(nn.Module):
    def __init__(self, transform: SeriesTransform, config: ModelConfig):
        super().__init__()
        self.encoder = Encoder(transform.grid, config)
        self.decoder = Decoder(transform.grid, config)
        self.register_buffer("valid", torch.from_numpy(transform.valid_mask()), persistent=False)

    def embed(self, data: torch.Tensor, bits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual, embedding = self.encoder(data, bits)
        return (data + residual) * self.valid, embedding

    def decode(self, data: torch.Tensor) -> torch.Tensor:
        return self.decoder(data * self.valid)
