# Audio VAE training framework

This CLI recursively reads uncompressed stereo PCM16 WAV files in deterministic
path order, uses FFmpeg to decode them to float32, preserves each input as
`(2, frames)`, trains a plain PyTorch VAE, and clusters the latent embeddings
with K-Means. PostgreSQL tracks source metadata, runs, model artifacts, and
cluster assignments; raw audio arrays are never stored in the database.

## Requirements

- Python 3.11 or newer with the project dependencies installed
- FFmpeg available as `ffmpeg` on `PATH`
- A PostgreSQL database reachable through a SQLAlchemy psycopg URL

Set the database URL in the environment:

```powershell
$env:DATABASE_URL = "postgresql+psycopg://user:password@localhost:5432/audio_training"
```

The database user must be allowed to create and update the framework tables.
The application creates missing tables at startup.

## Run training

The default input directory is `data`, the default checkpoint directory is
`artifacts`, and one child process performs the complete pipeline:

```powershell
.venv\Scripts\python.exe main.py train --input-dir data --epochs 10 --clusters 4
```

The database URL may instead be passed with `--database-url`. Available options
are:

```text
--input-dir PATH       WAV directory (default: data)
--database-url URL     PostgreSQL URL (fallback: DATABASE_URL)
--output-dir PATH      checkpoint directory (default: artifacts)
--epochs N             training epochs (default: 10)
--batch-size N         VAE batch size (default: 32)
--latent-dim N         latent vector width (default: 8)
--clusters N           K-Means cluster count (default: 4)
--frames N             frames retained per channel (default: 44100)
```

Only uncompressed PCM16 WAVs with at least two channels are accepted. FFmpeg
keeps channels 1 and 2 and drops any later channels (never downmixes), then
decodes to channel-first float32 `(2, frames)` before padding or truncation. A
malformed file is recorded as failed and skipped; valid files later in the
directory are still processed. A run fails if there are no valid files or fewer
valid files than requested clusters.

## Pipeline and persisted data

The child process executes these stages in order:

1. Discover and decode WAV files, then upsert successful source metadata.
2. Train the plain VAE with a batched `(N, 2, frames)` input.
3. Save the checkpoint and its artifact metadata.
4. Extract latent means and cluster them with deterministic K-Means.
5. Save cluster assignments and complete the training run.

`audio_files` tracks file paths, hashes, audio metadata, and ingestion status.
`training_runs` tracks configuration and lifecycle state. `model_artifacts`
tracks checkpoints, and `cluster_assignments` links derived labels to files and
runs.

The `train` command remains the baseline VAE/K-Means workflow. The `cvae-tune`
command runs the conditioned model only; it does not alter traditional ML.

## Conditioned cVAE metadata

Before cVAE training, associate every `audio_files` row with one
`condition_metadata` row through
`TrainingRepository.upsert_condition_metadata(audio_file, values, defect_type)`.
`values` is a non-empty, ordered sequence of finite numbers and `defect_type` is
the file-level class name. Keep the value order identical for every file because
that order defines the metadata vector consumed by FiLM and the conditional
prior. `TrainingRepository.get_condition_metadata(audio_file)` retrieves the
record. PostgreSQL stores only these numeric values and the label, never the raw
audio array.

The conditioned window API expects full-file, channel-first float32 stereo at
48 kHz. Training files are shuffled by source while windows from each file stay
chronological. Supported window durations are 100, 200, 500, 1000, 2000, and
5000 ms, with hop ratios 0.25, 0.5, or 0.75.

Augmentation is applied to the complete training file before windowing:

- shared noise preserves the relationship between the two channels;
- pitch-preserving time stretch is shared and scales conditioned
  time-of-flight; and
- differential integer channel jitter changes the measured inter-channel delay
  and updates time-of-flight accordingly.

Validation files are never augmented, and source identities are kept disjoint
between training and validation.

The cVAE ingresses each window as paired stereo `(2, frames)` and derives
cross-channel coherence before temporal modeling. A unidirectional GRU then
processes chronological windows within one source; its state is reset before
the next randomized source, preventing cross-file leakage. HPO includes GRU
hidden width and layer count alongside the existing cVAE settings.

## Run a resumable cVAE study

After metadata is present, run the 30-trial PostgreSQL-backed study. The names
must match the persisted numeric value order and include `tof_seconds`:

```powershell
.venv\Scripts\python.exe main.py cvae-tune `
  --database-url $env:DATABASE_URL `
  --condition-names tof_seconds,temperature,distance_m `
  --output-dir artifacts\cvae
```

The same study name and PostgreSQL storage URL resume the existing study.
Optuna uses a median pruner and searches the declared duration, hop,
architecture depth, metadata FiLM placement/balance/fusion, loss-weight,
learning-rate, and augmentation choices. KL warmup is 10%, 20%, or 30% of the
actual optimizer updates for that trial. Long windows reduce the effective batch
size before decoder expansion. Each trial
checkpoint persists the selected configuration, training-split condition
normalization, label map, model weights, epoch metrics, and ordered validation
window scores.

The reported validation metric is macro F1 after Hann-weighted aggregation to
one prediction per source file. Window scores remain ordered for inspection,
but they are not validated spatial event locations and must not be interpreted
as event-level detection or localization accuracy.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest src\tests -v
```
