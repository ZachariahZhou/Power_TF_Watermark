"""Joint training, checkpoints, and batched inference."""

import os
from dataclasses import asdict, dataclass
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterator

import numpy as np
import torch
from torch.nn import functional as F

from .model import ModelConfig, WatermarkModel
from .preprocessing import SeriesTransform


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 5000
    batch_size: int = 32
    learning_rate: float = 0.001
    noise_std: float = 0.1
    accuracy_target: float = 0.9
    ramp_steps: int = 300
    distortion_weight: float = 10.0
    embedding_loss: bool = True
    vary_bits: bool = False


def train_epochs(
    model: WatermarkModel,
    transform: SeriesTransform,
    series: np.ndarray,
    payload: np.ndarray,
    config: TrainingConfig,
    device: torch.device,
) -> Iterator[dict[str, int | float]]:
    model.train()
    grids = torch.from_numpy(transform.transform(series).astype(np.float32))
    bits = torch.from_numpy(payload.astype(np.float32))
    # Balance the batches so BatchNorm can also handle small grids and a partial last batch.
    batch_count = min(ceil(len(series) / config.batch_size), len(series) // 2)
    batches = tuple(zip(grids.tensor_split(batch_count), bits.tensor_split(batch_count)))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    steps_since_target = None
    valid_count = int(model.valid.sum().item())
    for epoch in range(1, config.epochs + 1):
        totals = dict(
            loss=0.0, accuracy_loss=0.0, content_loss=0.0, embedding_loss=0.0, bit_accuracy=0.0
        )
        for clean, expected in batches:
            clean = clean.to(device)
            expected = expected.to(device)
            if config.vary_bits:
                expected = torch.randint_like(expected, 0, 2)
            weight = 0.0
            if steps_since_target is not None:
                weight = config.distortion_weight * min(1.0, steps_since_target / config.ramp_steps)

            optimizer.zero_grad(set_to_none=True)
            watermarked, embedding = model.embed(clean, expected)
            noisy = watermarked
            if config.noise_std:
                noisy = noisy + config.noise_std * torch.randn_like(noisy)
            logits = model.decode(noisy)
            accuracy_loss = F.binary_cross_entropy_with_logits(logits, expected)
            content_loss = (watermarked - clean).square().sum() / (len(clean) * valid_count)
            embedding_loss = watermarked.new_zeros(())
            if config.embedding_loss:
                _, watermarked_embedding = model.encoder(watermarked, expected)
                embedding_loss = F.mse_loss(watermarked_embedding, embedding)
            loss = accuracy_loss + weight * (content_loss + embedding_loss)
            loss.backward()
            optimizer.step()

            bit_accuracy = ((logits.detach() > 0) == expected.bool()).float().mean().item()
            if steps_since_target is not None:
                steps_since_target += 1
            elif bit_accuracy >= config.accuracy_target:
                steps_since_target = 1
            totals["loss"] += loss.item() * len(clean)
            totals["accuracy_loss"] += accuracy_loss.item() * len(clean)
            totals["content_loss"] += content_loss.item() * len(clean)
            totals["embedding_loss"] += embedding_loss.item() * len(clean)
            totals["bit_accuracy"] += bit_accuracy * len(clean)

        yield {
            "epoch": epoch,
            **{name: total / len(series) for name, total in totals.items()},
            "distortion_weight": weight,
        }


def save_checkpoint(
    path: Path, model: WatermarkModel, transform: SeriesTransform, config: ModelConfig
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(
            {
                "version": 1,
                "model": asdict(config),
                "length": transform.length,
                "domain": transform.domain,
                "minimum": torch.from_numpy(transform.minimum),
                "scale": torch.from_numpy(transform.scale),
                "weights": model.state_dict(),
            },
            temporary,
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(
    path: Path, device: torch.device
) -> tuple[WatermarkModel, SeriesTransform, ModelConfig]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != 1:
        raise ValueError("Expected a version 1 checkpoint from this package.")
    transform = SeriesTransform(
        checkpoint["length"],
        checkpoint["domain"],
        checkpoint["minimum"].numpy(),
        checkpoint["scale"].numpy(),
    )
    config = ModelConfig(**checkpoint["model"])
    model = WatermarkModel(transform, config)
    model.load_state_dict(checkpoint["weights"])
    return model.to(device).eval(), transform, config


@torch.inference_mode()
def embed_series(model, transform, series, payload, device, batch_size):
    model.eval()
    result = []
    for start in range(0, len(series), batch_size):
        window = slice(start, start + batch_size)
        features = transform.transform(series[window])
        clean = torch.as_tensor(features, dtype=torch.float32, device=device)
        bits = torch.as_tensor(payload[window], dtype=torch.float32, device=device)
        residual, _ = model.encoder(clean, bits)
        # Preserve the clean float64 signal when the predicted perturbation is tiny.
        delta = (residual * model.valid).cpu().numpy()
        result.append(transform.inverse(features + delta))
    return np.concatenate(result, axis=0)


@torch.inference_mode()
def extract_bits(model, transform, series, device, batch_size):
    model.eval()
    result = []
    for start in range(0, len(series), batch_size):
        features = transform.transform(series[start : start + batch_size])
        data = torch.as_tensor(features, dtype=torch.float32, device=device)
        result.append((model.decode(data) > 0).to(torch.uint8).cpu().numpy())
    return np.concatenate(result, axis=0)
