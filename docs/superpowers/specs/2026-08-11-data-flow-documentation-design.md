# Data-flow documentation design

## Goal

Create `docs/data_flow.md` as the code-grounded reference for the current
physics-conditioned acoustic CVAE training system.

## Content

- Follow one source from WAV discovery through persistence, physics-context
  generation, file-level train/test split, CVAE training, pseudo-labelling,
  and checkpoint storage.
- Include one Mermaid flowchart of the neural network: physics-context encoder,
  raw and STFT feature branches, GRU, conditional latent distribution, and
  reconstruction decoder; show the downstream K-Means and classifier as
  post-training consumers.
- State the model's actual behavior and boundaries: it is label-free, has no
  inference CLI, and calls the high-scoring pseudo-cluster "anomalous" without
  establishing a defect diagnosis.
- Describe the test-leakage boundary and persisted artifacts.

## Constraints

- Preserve the existing, uncommitted `docs/README.md`.
- Document only implemented behavior in `src`; do not promise the removed
  baseline VAE, augmentation, tuning, or label-based workflows.
- Keep the Ponytail complexity audit as a separate handoff report.

## Verification

Review the new file against `src/pipeline.py`, `src/physics/context.py`,
`src/nn/unified.py`, and `src/nn/unified_trainer.py`; run `git diff --check`.
