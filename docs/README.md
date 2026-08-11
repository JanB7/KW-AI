# Physics-conditioned acoustic CVAE

This project trains one native-PyTorch conditional VAE on complete five-second,
48 kHz stereo acquisitions. The model learns reconstruction and a conditional
latent distribution without defect labels. A frozen downstream Torch K-Means
stage creates two pseudo-clusters, then a BCE classifier approximates those
clusters. Its positive output means *anomalous cluster*, not a validated defect.

## Requirements

- Python 3.11+
- FFmpeg on `PATH`
- PostgreSQL through a SQLAlchemy psycopg URL
- PyTorch and TensorBoard, installed from the project dependencies

## Required physics inputs

Field notes must contain one row per WAV filename stem:

```csv
meas_id,distance_1_2,diameter_mm,thickness_mm
recording-1,250,500,10
```

The modes CSV contains exactly one geometry-matched row with explicit modal
frequency pairs:

```csv
diameter_mm,thickness_mm,mode_1_start_hz,mode_1_end_hz,mode_2_start_hz,mode_2_end_hz
500,10,100,1000,1000,3000
```

The versioned physics JSON supplies calibrated propagation limits:

```json
{
  "min_wave_velocity": 1000.0,
  "max_wave_velocity": 6000.0,
  "gcc_tolerance_seconds": 0.001
}
```

Optional fields include `max_modes`, `welch_length`, and `welch_hop`. The
pipeline rejects missing geometry, unmatched modes, invalid bands, or physics
configuration that excludes all valid GCC-PHAT lags.

## Train

```bash
python main.py train \
  --database-url "$DATABASE_URL" \
  --input-dir data \
  --field-notes-csv field_notes.csv \
  --modes-csv modes.csv \
  --physics-config physics.json \
  --output-dir artifacts
```

The command stores source metadata, then upserts a Python-SQLAlchemy
`physics_contexts` row containing geometry, GCC-PHAT delay, modal attenuation,
and modal coherence. It makes a deterministic, whole-file 80/20 split; no
window from a test file enters CVAE, normalization, K-Means, or classifier
fitting.

The CVAE uses 100 ms windows with a 25 ms hop, raw and native-STFT features,
FiLM physics conditioning, and a causal GRU. Its loss is reconstruction plus
KL warmup only. The checkpoint includes model state, normalizers, anomaly-score
state, K-Means centroids/orientation, classifier state, and evaluation summary.

Start TensorBoard for the single run directory:

```bash
tensorboard --logdir artifacts/tensorboard
```

It logs context validity, CVAE reconstruction/KL, latent distributions,
anomaly-score distributions, K-Means orientation, and pseudo-label classifier
agreement.
