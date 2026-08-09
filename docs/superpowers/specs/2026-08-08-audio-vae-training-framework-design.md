# Audio VAE Training Framework Design

## Purpose

Create a Python command-line framework that sequentially ingests WAV files, records provenance and training metadata in PostgreSQL, trains an unsupervised PyTorch variational autoencoder (VAE), and clusters its latent embeddings with traditional machine learning. The later conditional VAE (cVAE) will reuse the same model interface once cluster-derived labels are available.

## Repository layout

All application packages live under `src/`:

```text
src/
  data_manip/     # WAV discovery, decoding, normalization, segmentation
  database/       # PostgreSQL models, sessions, and repositories
  nn/             # VAE model, dataset, trainer, checkpoints, embeddings
  ml/             # clustering trainer and label persistence
```

The root-level `main.py` is the CLI entry point. User-facing instructions, including the project README, live under `docs/`.

## Data flow

1. The CLI accepts `--input-dir`, defaulting to `data`.
2. The main process starts one worker process through `multiprocessing`.
3. The worker discovers WAV files recursively and processes them in deterministic path order.
4. Each valid two-channel PCM16 WAV is decoded by FFmpeg into a channel-first, float32 NumPy array of shape `(2, frames)`, then padded or truncated to a configurable fixed frame count while preserving both channels.
5. The database records file metadata and ingestion status. Audio arrays remain on disk/in memory rather than being stored in PostgreSQL.
6. The NN package trains a plain VAE, saves a checkpoint, and produces one latent embedding per audio sample.
7. The ML package clusters the embeddings with K-Means and records each derived cluster label.
8. The training run is marked completed or failed and the worker exit code is returned by the CLI.

## Components

### `data_manip`

`WavReader` discovers only `.wav` files and accepts uncompressed, two-channel PCM16 WAV input. It uses FFmpeg to decode PCM16 to interleaved float32, reshapes the result to channel-first `(2, frames)`, and returns an `AudioSample` with the source path, array, sample rate, channel count, duration, and file hash. Invalid or unreadable files are reported as failed ingestions without halting the remaining sequential files.

`AudioPreprocessor` preserves the two input channels and applies fixed-length pad/truncate behavior. This gives the baseline VAE a stable `(2, frames)` input shape and retains the relationship between corresponding channels.

### `database`

SQLAlchemy uses `DATABASE_URL`, which must point to PostgreSQL. Schema initialization creates tables for:

- `audio_files`: source path, SHA-256 hash, audio metadata, and ingestion state;
- `training_runs`: configuration, lifecycle status, timestamps, and errors;
- `model_artifacts`: checkpoint path and model metadata; and
- `cluster_assignments`: sample-to-cluster mappings for a particular training run.

Repositories receive sessions explicitly so tests can replace database access. Re-ingesting an unchanged file updates rather than duplicates its metadata.

### `nn`

`VAE` is a small fully connected PyTorch baseline with `encode`, `reparameterize`, `decode`, and `forward` methods. Its forward API accepts optional `condition=None`; the baseline rejects non-empty conditions, explicitly reserving the cVAE extension point.

`VAETrainer` builds a dataset and data loader, optimizes reconstruction plus KL-divergence loss, saves a checkpoint, and exports latent means. Device selection defaults to CUDA when available and otherwise CPU.

### `ml`

`ClusterTrainer` validates embeddings and runs scikit-learn `KMeans`, with the cluster count exposed as a CLI option. It returns deterministic sample-to-cluster assignments and persists them through the database repository. It does not train a supervised classifier in this iteration.

### CLI and process lifecycle

`main.py` provides `python main.py train` with `--input-dir`, `--database-url` (or environment fallback), `--epochs`, `--batch-size`, `--latent-dim`, `--clusters`, and `--output-dir`. It validates input before spawning one worker process. The worker logs each stage, writes artifacts below the output directory, and returns non-zero on a fatal setup/training failure.

## Error handling

The application fails before processing when the input directory, database URL, or database schema cannot be used. Individual malformed WAV files are recorded as failed and skipped. Training is stopped with a clear error when there are no valid samples or fewer samples than requested clusters. Run status is persisted whenever the database connection remains available.

## Testing and documentation

Tests will create a small WAV fixture and verify sequential discovery, audio-array normalization and fixed sizing, metadata upsert behavior, VAE output/embedding shapes, and clustering assignments. `docs/README.md` will explain dependencies, PostgreSQL configuration, the CLI, persisted data, and the cVAE upgrade path.

## Explicit scope boundaries

This is a functional starter framework, not a production-scale distributed trainer. It does not store raw arrays in PostgreSQL, serve predictions, infer semantic names for clusters, or train the cVAE until conditioning labels are supplied.
