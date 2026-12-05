"""Command-line entry points for generating, training, and evaluating watermarks."""

import argparse
import csv
import json
from functools import partial
from math import isfinite
from pathlib import Path

import numpy as np
import torch

from .baselines import embed_baseline, extract_baseline
from .data import load_payload, random_bits, read_series, write_bits, write_series
from .evaluation import ats_accuracy, distortion, perturb, recovery, spectral_error
from .model import ModelConfig, WatermarkModel
from .preprocessing import SeriesTransform
from .workflow import (
    TrainingConfig,
    embed_series,
    extract_bits,
    load_checkpoint,
    save_checkpoint,
    train_epochs,
)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def nonnegative_float(value: str) -> float:
    number = float(value)
    if not isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return number


def proportion(value: str) -> float:
    number = nonnegative_float(value)
    if number > 1:
        raise argparse.ArgumentTypeError("expected a fraction between 0 and 1")
    return number


def device_for(args) -> torch.device:
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "CUDA is unavailable. Use --device cpu or install a CUDA-enabled PyTorch build."
        )
    torch.set_num_threads(args.threads)
    return torch.device(device)


def make_demo(args) -> None:
    if args.length < 2:
        raise ValueError("The series length must be at least 2.")
    if args.bits_output and args.bits_output.resolve() == args.output.resolve():
        raise ValueError("Choose different paths for the profiles and payloads.")
    rng = np.random.default_rng(args.seed)
    time = np.arange(args.length) / args.length
    amplitude = rng.uniform(0.1, 0.3, (args.samples, 1))
    phase = rng.uniform(-np.pi, np.pi, (args.samples, 1))
    series = 0.5 + amplitude * np.sin(2 * np.pi * time + phase)
    series += 0.08 * np.cos(4 * np.pi * time) + rng.normal(0, 0.01, series.shape)
    write_series(args.output, series.clip(0, 1))
    if args.bits_output:
        write_bits(args.bits_output, random_bits(args.samples, args.watermark_bits, args.seed))


def train(args) -> None:
    device = device_for(args)
    torch.manual_seed(args.seed)
    if args.batch_size < 2 or args.learning_rate == 0:
        raise ValueError(
            "Training requires a batch size of at least 2 and a positive learning rate."
        )
    if args.vary_bits and (args.bits is not None or args.text is not None):
        raise ValueError("Use --vary-bits with automatically generated payloads.")
    if args.history and args.history.resolve() == args.output.resolve():
        raise ValueError("Choose different paths for the checkpoint and training history.")

    if args.init_checkpoint:
        model, source_transform, model_config = load_checkpoint(args.init_checkpoint, device)
        if args.domain and args.domain != source_transform.domain:
            raise ValueError("Fine-tuning requires the same domain as the source checkpoint.")
        if args.watermark_bits and args.watermark_bits != model_config.watermark_bits:
            raise ValueError(
                "Fine-tuning requires the same payload length as the source checkpoint."
            )
        if args.compact and not model_config.compact:
            raise ValueError("Fine-tuning uses the architecture of the source checkpoint.")
        if args.length and args.length != source_transform.length:
            raise ValueError(
                "Fine-tuning requires the same series length as the source checkpoint."
            )
        series = read_series(args.input, header=not args.no_header, length=source_transform.length)
        transform = SeriesTransform.fit(series, source_transform.domain)
    else:
        series = read_series(args.input, header=not args.no_header, length=args.length)
        transform = SeriesTransform.fit(series, args.domain or "frequency")
        model_config = ModelConfig(args.watermark_bits or 100, args.compact)
        model = WatermarkModel(transform, model_config).to(device)
    if len(series) < 2:
        raise ValueError("Training requires at least two series.")

    size = model_config.watermark_bits
    if args.bits is None and args.text is None:
        payload = random_bits(len(series), size, args.seed)
    else:
        payload = load_payload(len(series), size, args.bits, args.text)
    config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        noise_std=args.noise_std,
        accuracy_target=args.accuracy_target,
        ramp_steps=args.ramp_steps,
        distortion_weight=args.distortion_weight,
        embedding_loss=not args.no_embedding_loss,
        vary_bits=args.vary_bits,
    )
    if args.history:
        args.history.parent.mkdir(parents=True, exist_ok=True)
    history_file = args.history.open("w", newline="", encoding="utf-8") if args.history else None
    try:
        writer = None
        for report in train_epochs(model, transform, series, payload, config, device):
            epoch = report["epoch"]
            print(
                f"epoch {epoch}/{config.epochs}  loss={report['loss']:.6f}  "
                f"bit_accuracy={report['bit_accuracy']:.4f}  weight={report['distortion_weight']:.4f}",
                flush=True,
            )
            if history_file is not None:
                if writer is None:
                    writer = csv.DictWriter(history_file, fieldnames=list(report))
                    writer.writeheader()
                writer.writerow(report)
                history_file.flush()
            if epoch == config.epochs or (args.save_every and epoch % args.save_every == 0):
                save_checkpoint(args.output, model, transform, model_config)
    finally:
        if history_file is not None:
            history_file.close()


def embed(args) -> None:
    device = device_for(args)
    model, transform, config = load_checkpoint(args.checkpoint, device)
    series = read_series(args.input, header=not args.no_header, length=transform.length)
    bits = load_payload(len(series), config.watermark_bits, args.bits, args.text)
    write_series(args.output, embed_series(model, transform, series, bits, device, args.batch_size))


def extract(args) -> None:
    device = device_for(args)
    model, transform, _ = load_checkpoint(args.checkpoint, device)
    series = read_series(args.input, header=not args.no_header, length=transform.length)
    write_bits(args.output, extract_bits(model, transform, series, device, args.batch_size))


def evaluate(args) -> None:
    if args.checkpoint:
        device = device_for(args)
        model, transform, config = load_checkpoint(args.checkpoint, device)
        if args.length and args.length != transform.length:
            raise ValueError("The specified series length differs from the checkpoint's length.")
        original = read_series(args.input, header=not args.no_header, length=transform.length)
        size = config.watermark_bits
        make_marked = partial(
            embed_series, model, transform, device=device, batch_size=args.batch_size
        )
        decode = partial(extract_bits, model, transform, device=device, batch_size=args.batch_size)
    else:
        original = read_series(args.input, header=not args.no_header, length=args.length)
        size = args.watermark_bits
        make_marked = partial(embed_baseline, args.baseline)
        decode = partial(extract_baseline, args.baseline, original=original, size=size)
        # Validate the baseline capacity even if an external watermarked file is used.
        capacity = original.shape[1] if args.baseline == "lsb" else original.shape[1] // 2
        if size > capacity:
            raise ValueError(
                f"The {args.baseline} baseline supports at most {capacity} bits per profile."
            )
    bits = load_payload(len(original), size, args.bits, args.text)
    if args.watermarked:
        watermarked = read_series(args.watermarked, length=original.shape[1])
    else:
        watermarked = make_marked(original, bits)
    report = {
        "profiles": len(original),
        "watermark_bits": size,
        "detection_threshold": args.threshold,
        "distortion": distortion(original, watermarked),
        "watermarked": recovery(decode(watermarked), bits, args.threshold),
        "unmarked": recovery(decode(original), bits, args.threshold),
        "perturbations": [],
    }
    rng = np.random.default_rng(args.seed)
    for std in args.gaussian_std:
        for fraction in args.noise_fractions:
            result = recovery(
                decode(perturb(watermarked, fraction, rng, std)), bits, args.threshold
            )
            report["perturbations"].append(
                {"kind": "gaussian", "std": std, "fraction": fraction, **result}
            )
    for fraction in args.missing_fractions:
        result = recovery(decode(perturb(watermarked, fraction, rng)), bits, args.threshold)
        report["perturbations"].append({"kind": "missing", "fraction": fraction, **result})
    if args.spectral_output:
        errors = spectral_error(original, watermarked)
        args.spectral_output.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            args.spectral_output,
            np.column_stack((np.arange(len(errors)), errors)),
            delimiter=",",
            header="frequency_bin,mean_absolute_error",
            comments="",
            fmt=("%d", "%.17g"),
        )
    write_report(report, args.output)


def ats(args) -> None:
    device = device_for(args)
    model, transform, config = load_checkpoint(args.checkpoint, device)
    original = read_series(args.input, header=not args.no_header, length=transform.length)
    if len(original) < 4:
        raise ValueError("The ATS experiment requires at least four profiles.")
    bits = load_payload(len(original), config.watermark_bits, args.bits, args.text)
    groups = [original]
    for _ in range(3):
        groups.append(embed_series(model, transform, groups[-1], bits, device, args.batch_size))
    features = [transform.transform(series).reshape(len(original), -1) for series in groups]
    write_report(ats_accuracy(features, args.seed), args.output)


def write_report(report: dict, path: Path | None) -> None:
    content = json.dumps(report, indent=2, allow_nan=False)
    if path is None:
        print(content)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content + "\n", encoding="utf-8")


def add_input(parser, *, length=False) -> None:
    parser.add_argument("--input", type=Path, required=True, help="time-domain series CSV")
    parser.add_argument(
        "--no-header", action="store_true", help="read the input CSV without a header"
    )
    if length:
        parser.add_argument(
            "--length", type=positive_int, help="window length for a single value column"
        )


def add_payload(parser, *, required=True) -> None:
    group = parser.add_mutually_exclusive_group(required=required)
    group.add_argument(
        "--bits", type=Path, help="headerless CSV with one shared payload or one payload per row"
    )
    group.add_argument("--text", help="ASCII watermark text, padded to the model's payload length")


def add_runtime(parser) -> None:
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument(
        "--threads", type=positive_int, default=4, help="number of PyTorch CPU threads"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser(
        "make-demo", help="generate anonymized synthetic profiles and optional payloads"
    )
    demo.add_argument("--output", type=Path, required=True)
    demo.add_argument("--bits-output", type=Path)
    demo.add_argument("--samples", type=positive_int, default=16)
    demo.add_argument("--length", type=positive_int, default=1440)
    demo.add_argument("--watermark-bits", type=positive_int, default=100)
    demo.add_argument("--seed", type=nonnegative_int, default=1)
    demo.set_defaults(run=make_demo)

    training = commands.add_parser(
        "train", help="fit an encoder and decoder, or fine-tune a checkpoint"
    )
    add_input(training, length=True)
    add_payload(training, required=False)
    add_runtime(training)
    training.add_argument("--output", type=Path, required=True, help="output checkpoint path")
    training.add_argument("--history", type=Path, help="optional per-epoch metrics CSV")
    training.add_argument("--init-checkpoint", type=Path, help="initialize weights for fine-tuning")
    training.add_argument(
        "--save-every",
        type=nonnegative_int,
        default=200,
        help="checkpoint interval, 0 for final only",
    )
    training.add_argument(
        "--domain", choices=("time", "frequency"), help="defaults to frequency for a new model"
    )
    training.add_argument(
        "--watermark-bits", type=positive_int, help="defaults to 100 for a new model"
    )
    training.add_argument(
        "--compact", action="store_true", help="use a smaller model for smoke tests"
    )
    training.add_argument(
        "--vary-bits", action="store_true", help="sample new random payloads in every minibatch"
    )
    training.add_argument("--epochs", type=positive_int, default=5000)
    training.add_argument("--learning-rate", type=nonnegative_float, default=0.001)
    training.add_argument("--noise-std", type=nonnegative_float, default=0.1)
    training.add_argument("--accuracy-target", type=proportion, default=0.9)
    training.add_argument("--ramp-steps", type=positive_int, default=300)
    training.add_argument("--distortion-weight", type=nonnegative_float, default=10.0)
    training.add_argument("--no-embedding-loss", action="store_true")
    training.add_argument("--seed", type=nonnegative_int, default=1)
    training.set_defaults(run=train)

    embedding = commands.add_parser("embed", help="write watermarked time-domain profiles")
    embedding.set_defaults(run=embed)
    extraction = commands.add_parser("extract", help="decode watermark bits without clean profiles")
    extraction.set_defaults(run=extract)
    for command in (embedding, extraction):
        add_input(command)
        add_runtime(command)
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    add_payload(embedding)

    evaluation = commands.add_parser(
        "evaluate", help="measure distortion, recovery, and robustness"
    )
    add_input(evaluation, length=True)
    add_payload(evaluation)
    add_runtime(evaluation)
    method = evaluation.add_mutually_exclusive_group(required=True)
    method.add_argument("--checkpoint", type=Path)
    method.add_argument("--baseline", choices=("lsb", "dwt"))
    evaluation.add_argument(
        "--watermark-bits", type=positive_int, default=100, help="payload length for baselines"
    )
    evaluation.add_argument(
        "--watermarked", type=Path, help="optional aligned watermarked CSV with a header"
    )
    evaluation.add_argument("--threshold", type=proportion, default=0.75)
    evaluation.add_argument("--gaussian-std", type=nonnegative_float, nargs="+", default=[])
    evaluation.add_argument("--noise-fractions", type=proportion, nargs="+", default=[1.0])
    evaluation.add_argument("--missing-fractions", type=proportion, nargs="+", default=[])
    evaluation.add_argument("--spectral-output", type=Path, help="optional frequency-bin error CSV")
    evaluation.add_argument(
        "--output", type=Path, help="output JSON file, defaults to standard output"
    )
    evaluation.add_argument("--seed", type=nonnegative_int, default=1)
    evaluation.set_defaults(run=evaluate)

    secrecy = commands.add_parser("ats", help="run the optional artificial-training-sets SVM study")
    add_input(secrecy)
    add_payload(secrecy)
    add_runtime(secrecy)
    secrecy.add_argument("--checkpoint", type=Path, required=True)
    secrecy.add_argument("--output", type=Path)
    secrecy.add_argument("--seed", type=nonnegative_int, default=1)
    secrecy.set_defaults(run=ats)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")
