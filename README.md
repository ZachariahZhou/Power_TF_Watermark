# Frequency-Domain Watermarking for Power Time Series

PyTorch implementation of deep-learning-based frequency-domain watermarking for power system time-series data, with blind extraction and robustness evaluation.

This repository accompanies *Deep-Learning-Based Frequency-Domain Watermarking for Power System Time Series Data Asset Protection*, accepted for publication in the *CSEE Journal of Power and Energy Systems*. [Journal DOI](https://doi.org/10.17775/CSEEJPES.2025.10490) · [arXiv preprint](https://arxiv.org/abs/2511.07802) · [Citation](#citation)

The encoder embeds a binary payload into each fixed-length profile and returns the watermarked profile in the original units. The decoder recovers the bits from a suspected profile using the trained checkpoint, including its normalization statistics. Recovery requires no clean reference profile.

## Install

Use Python 3.10 or newer in a virtual environment. CUDA is optional. Commands choose CUDA when PyTorch detects it and otherwise run on CPU.

```sh
python -m pip install .
python -m power_watermark --help
```

The same commands are available through `power-watermark` after installation. For the optional SVM secrecy experiment, install `python -m pip install ".[ats]"`.

## Run the synthetic example

From the repository root, run these commands in order. The generator creates synthetic 1440-point profiles and an independent 100-bit payload for each profile.

```sh
python -m power_watermark make-demo --output runs/demo/profiles.csv --bits-output runs/demo/expected.csv
python -m power_watermark train --input runs/demo/profiles.csv --bits runs/demo/expected.csv --output runs/demo/model.pt --history runs/demo/training.csv --compact --epochs 2 --device cpu
python -m power_watermark embed --checkpoint runs/demo/model.pt --input runs/demo/profiles.csv --bits runs/demo/expected.csv --output runs/demo/watermarked.csv
python -m power_watermark extract --checkpoint runs/demo/model.pt --input runs/demo/watermarked.csv --output runs/demo/extracted.csv
python -m power_watermark evaluate --checkpoint runs/demo/model.pt --input runs/demo/profiles.csv --watermarked runs/demo/watermarked.csv --bits runs/demo/expected.csv --gaussian-std 0.01 0.05 0.1 --noise-fractions 0.25 1 --missing-fractions 0.15 0.5 --output runs/demo/metrics.json
```

This short run exercises training, checkpoint loading, embedding, blind extraction, and scoring. Its accuracy reflects two epochs on synthetic data.

## Input files and payloads

- Store one time series per CSV row, with numeric values in chronological order and a header row. Exclude timestamp, identifier, and index columns. Pass `--no-header` for headerless `--input` files.
- A single numeric column can be split into consecutive, nonoverlapping windows. Pass `--length 1440` when training a daily model from this format. Inference takes the window length from the checkpoint. Input length must divide evenly into windows.
- A `--bits` file is a headerless CSV with comma-separated `0` and `1` values. Supply one row to share a payload across profiles, or one row per profile in input order. The number of columns must equal the model's payload length.
- `--text "GRID"` encodes 8 bits per ASCII character and pads the rest with zeros. A 100-bit model accepts up to 12 ASCII characters. `extract` writes a headerless bit matrix. The `decode_ascii` helper in `power_watermark.data` converts a row to text given the original character count.
- Training without `--bits` or `--text` assigns each input profile a fixed random payload. `--seed` controls model initialization and this assignment. To use those exact expected bits later, save them with `power_watermark.data.random_bits` using the same profile count, payload length and seed. `--vary-bits` samples new payloads each minibatch for experiments with unseen payloads. Measure generalization on held-out profiles and payloads before relying on recovery of new text.

## Paper experiments

### Main model and ablations

The load case study uses 704 one-minute daily household load profiles from Pecan Street Dataport. Prepare selected profiles in the CSV format above and manage dataset access through the provider. The PV case study uses 224 daily DKASC profiles. A corresponding numeric voltage profile CSV can be used for the variable-length case study. The release uses synthetic inputs for its runnable example. [Pecan Street Dataport](https://www.pecanstreet.org/dataport/) · [DKA Solar Centre data notes](http://dkasolarcentre.com.au/download/notes-on-the-data/)

```sh
python -m power_watermark train --input data/load_train.csv --bits data/load_train_bits.csv --output runs/frequency.pt --history runs/frequency.csv
python -m power_watermark train --input data/load_train.csv --bits data/load_train_bits.csv --domain time --output runs/time.pt
python -m power_watermark train --input data/load_train.csv --bits data/load_train_bits.csv --no-embedding-loss --output runs/no_embedding.pt
python -m power_watermark train --input data/load_train.csv --bits data/load_train_bits.csv --noise-std 0 --output runs/no_noise.pt
```

The defaults follow the paper's case-study configuration. Adam uses a learning rate of `0.001`, 5000 epochs and a batch size of 32. The accuracy loss uses BCE with logits and has weight 1. The content and embedding-matching losses use MSE. Their shared weight starts at 0 and rises linearly to 10 over 300 steps after minibatch bit accuracy reaches 90%. During training, the decoder sees Gaussian noise with standard deviation 0.1 in model-input coordinates. The checkpoint contains model weights and the training normalization statistics. `--save-every` sets how often the latest weights are saved. `--init-checkpoint` starts a fresh optimizer and weight schedule for fine-tuning.

For the capacity study, train separate models with `--watermark-bits 100`, `500`, `1000`, `2000`, or `3000`, using payload files of the corresponding width. For PV transfer, pass `--init-checkpoint runs/frequency.pt` and the PV CSV to `train`. Fine-tuning fits normalization on the PV training set. For voltage profiles, train a new model with the voltage series length. The model derives its 2-D input shape from the number of coefficients.

### Evaluation

```sh
python -m power_watermark evaluate --checkpoint runs/frequency.pt --input data/load_eval.csv --bits data/load_eval_bits.csv --spectral-output runs/frequency_error.csv --output runs/frequency_eval.json
python -m power_watermark evaluate --baseline lsb --input data/load_eval.csv --bits data/load_eval_bits.csv
python -m power_watermark evaluate --baseline dwt --input data/load_eval.csv --bits data/load_eval_bits.csv
python -m power_watermark ats --checkpoint runs/frequency.pt --input data/load_eval.csv --bits data/load_eval_bits.csv
```

- `evaluate` compares aligned profiles, reports bit accuracy, and counts successful detections when more than 75% of the expected bits match. Reported accuracies and rates are fractions between 0 and 1. The unmarked detection rate estimates the false-positive rate for the supplied profiles and expected payloads. Use balanced random payloads for the paper's false-positive setting, since a short zero-padded text has many predictable bits.
- Use `--gaussian-std` with `--noise-fractions` and `--missing-fractions` for time-domain robustness sweeps. The standard deviations use the input CSV's units. To run a sweep in normalized units, prepare the evaluation profiles in those units before training and embedding. Missing samples are zero-masked at randomly selected positions.
- Distortion metrics include RMSE, cosine similarity, magnitude-spectrum similarity, KL divergence over shared histogram bins, and `frechet_value_distance`. The last field follows the scalar Gaussian calculation in the experiment scripts. Inference with an independently chosen deep feature extractor would define a different Fréchet metric. `--spectral-output` exports mean absolute coefficient errors across profiles for each frequency bin.
- LSB quantizes values at a scale of `2**16`. Haar DWT adds an amplitude of `0.01` to selected detail coefficients and uses the clean profiles for extraction. All models and baselines can be compared using the same payloads and input units.
- `ats` trains a linear SVM using original/singly marked profiles and doubly/triply marked profiles, then evaluates on singly/doubly marked versions of held-out source profiles. Run it with the trained model and true payloads for the full-knowledge setting. Use a separately trained model and true or independently generated payloads for the other knowledge settings.

## Implementation notes

| Module | Role |
| --- | --- |
| `preprocessing.py` | Orthogonal real FFT, per-bin min–max scaling of real and imaginary parts, 2-D reshaping and inverse FFT. The time-domain baseline uses global min–max scaling. |
| `model.py` | Payload projection, residual convolutional encoder and blind convolutional decoder. |
| `workflow.py` | Joint losses, Gaussian noise layer, dynamic weighting, checkpoints and batched inference. |
| `baselines.py` and `evaluation.py` | Conventional baselines, distortion and recovery metrics, perturbations, and the ATS experiment. |

The original frequency scripts used a fixed 10080-point window and a `101 × 101` grid. The release accepts daily and weekly windows through the same interface, infers transposed convolution shapes from the input, and excludes padded coordinates and purely real bins' imaginary components from embedding. It also uses the paper's 300-step weight ramp, separate real and imaginary normalization statistics, and the square root in RMSE. Train new checkpoints with this version. Paper tables and figures require their corresponding datasets and experiment settings. The release provides numeric evaluation and frequency-error exports for analysis.

## Citation

If you use this code in your research, please cite the journal article.

```bibtex
@article{zhou_frequency_domain_watermarking,
  author  = {Zhou, Zhenghao and Li, Yiyan and Yu, Xinjie and Ping, Jian and
             Xu, Xiaoyuan and Yan, Zheng and Shahidehpour, Mohammad},
  title   = {Deep-Learning-Based Frequency-Domain Watermarking for Power System Time Series Data Asset Protection},
  journal = {CSEE Journal of Power and Energy Systems},
  doi     = {10.17775/CSEEJPES.2025.10490},
  note    = {Accepted for publication}
}
```
