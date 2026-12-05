"""CSV input and binary payloads shared by the training and evaluation tools."""

from pathlib import Path

import numpy as np


def read_series(path: Path, *, header: bool = True, length: int | None = None) -> np.ndarray:
    """Read one series per row, or window a single value column with an explicit length."""
    values = np.loadtxt(
        path,
        delimiter=",",
        skiprows=int(header),
        ndmin=2,
        encoding="utf-8-sig",
        comments=None,
        quotechar='"',
    )
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"Expected a nonempty CSV with finite numeric values in {path}.")
    if length is not None:
        if length < 2:
            raise ValueError("The series length must be at least 2.")
        if values.shape[1] == 1:
            if len(values) % length:
                raise ValueError(
                    f"The single value column does not divide into windows of length {length}."
                )
            values = values.reshape(-1, length)
        elif values.shape[1] != length:
            raise ValueError(f"Expected {length} values per row, found {values.shape[1]}.")
    if values.shape[1] < 2:
        raise ValueError("A single value column requires an explicit --length.")
    return values


def write_series(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ",".join(f"t{index}" for index in range(values.shape[1]))
    np.savetxt(path, values, delimiter=",", header=header, comments="", fmt="%.17g")


def write_bits(path: Path, bits: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, bits, delimiter=",", fmt="%d")


def random_bits(samples: int, size: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 2, size=(samples, size), dtype=np.uint8)


def encode_ascii(text: str, size: int) -> np.ndarray:
    """Encode 8-bit ASCII bytes and pad any unused bits with zeros."""
    try:
        payload = np.frombuffer(text.encode("ascii"), dtype=np.uint8)
    except UnicodeEncodeError as exc:
        raise ValueError("Watermark text must contain ASCII characters only.") from exc
    if not 0 < payload.size * 8 <= size:
        raise ValueError(f"Watermark text must contain between 1 and {size // 8} ASCII characters.")
    bits = np.unpackbits(payload)
    return np.pad(bits, (0, size - bits.size))


def decode_ascii(bits: np.ndarray, characters: int) -> str:
    """Decode a payload with a known character count, ignoring trailing padding."""
    bits = np.asarray(bits)
    if bits.ndim != 1 or not 0 < characters * 8 <= bits.size or not np.isin(bits, [0, 1]).all():
        raise ValueError(
            "Expected a binary vector with enough bits for the supplied character count."
        )
    return np.packbits(bits[: characters * 8].astype(np.uint8)).tobytes().decode("ascii")


def load_payload(samples: int, size: int, path: Path | None, text: str | None) -> np.ndarray:
    if path is not None:
        bits = np.loadtxt(
            path, delimiter=",", ndmin=2, encoding="utf-8-sig", comments=None, quotechar='"'
        )
        if bits.shape not in {(1, size), (samples, size)} or not np.isin(bits, [0, 1]).all():
            raise ValueError(f"Expected one or {samples} rows of {size} binary values in {path}.")
        bits = bits.astype(np.uint8)
    else:
        if text is None:
            raise ValueError("Provide --bits or --text.")
        bits = encode_ascii(text, size)[None, :]
    return np.broadcast_to(bits, (samples, size)).copy()
