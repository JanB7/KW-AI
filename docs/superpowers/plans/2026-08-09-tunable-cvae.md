# Tunable cVAE Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the baseline VAE with a metadata-conditioned cVAE and a resumable hyperparameter study for file-level defect-type detection.

**Architecture:** Training creates full-file, stereo-preserving augmented variants before deriving sequential overlapping windows. A dual-stream cVAE consumes raw and log-mel/coherence representations, conditions residual blocks and its prior using FiLM, and outputs defect-type logits. Optuna stores the selected configuration and trial history in PostgreSQL.

**Tech Stack:** PyTorch, TorchAudio, Optuna, PostgreSQL, SQLAlchemy, NumPy.

## Global Constraints

- Resample to 48 kHz, preserve stereo pairs, and generate 100–5000 ms windows from the fixed candidate grid.
- Shuffle files per epoch; never reorder windows from within one file.
- Augment training files only; validation files are unmodified and source-file disjoint.
- Apply shared noise/time dilation and differential channel jitter; update conditioned time-of-flight for both timing transforms.
- Use file-level defect-type labels and macro file F1; retain ordered window scores without claiming validated spatial event metrics.
- ML changes are out of scope.

---

### Task 1: Dependencies and metadata contract

**Files:**
- Modify: `pyproject.toml`
- Modify: `src/database/models.py`, `src/database/repository.py`
- Test: `src/tests/test_condition_metadata.py`

- [ ] Add failing tests for validation and retrieval of a per-audio-file numeric condition vector plus defect type.
- [ ] Run `pytest src/tests/test_condition_metadata.py -v` and confirm the metadata type is absent.
- [ ] Add `torchaudio` and `optuna`, then implement a one-to-one PostgreSQL condition-metadata record with ordered numeric values and a string defect type.
- [ ] Run the focused metadata tests and commit.

### Task 2: Sequential windowing and paired augmentation

**Files:**
- Create: `src/data_manip/conditioned_windows.py`
- Test: `src/tests/test_conditioned_windows.py`

- [ ] Write failing tests for exact 48 kHz window counts, file shuffle/window ordering, train-only augmentation, ToF updates, and deterministic seeds.
- [ ] Run the focused test and confirm missing-module failures.
- [ ] Implement full-file shared noise, shared TorchAudio time stretch, differential integer jitter, condition updates, and a file-sequential sampler.
- [ ] Run focused tests and commit.

### Task 3: cVAE model and training loss

**Files:**
- Create: `src/nn/cvae.py`
- Modify: `src/nn/__init__.py`
- Test: `src/tests/test_cvae.py`

- [ ] Write failing tests for four-channel spectral features, condition-dependent FiLM output, conditional prior KL, defect logits, and update-proportional beta warmup.
- [ ] Run focused tests and confirm missing symbols.
- [ ] Implement the raw/spectral dual-stream cVAE, residual FiLM blocks, metadata MLP, conditional prior, defect head, and combined loss.
- [ ] Run focused tests and commit.

### Task 4: Resumable cVAE HPO trainer

**Files:**
- Create: `src/nn/cvae_trainer.py`
- Test: `src/tests/test_cvae_trainer.py`

- [ ] Write failing CPU smoke tests for grouped source splits, Hann file aggregation, artifact configuration persistence, and an Optuna study resume.
- [ ] Run focused tests and confirm missing symbols.
- [ ] Implement the 30-trial median-pruned Optuna objective, declared candidate grid/search space, class-balanced loss, and model artifact output.
- [ ] Run focused tests and commit.

### Task 5: Documentation and regression verification

**Files:**
- Modify: `docs/README.md`
- Test: `src/tests/`

- [ ] Document PostgreSQL metadata preparation, cVAE tuning command/configuration, augmentation behavior, and file-level score limitations.
- [ ] Run the full suite with `pytest src/tests -v` and confirm success.
- [ ] Commit the documentation and verified cVAE task.

## Plan self-review

- Coverage includes metadata persistence, 48 kHz sequential augmentation, cVAE conditioning/features/loss, HPO persistence, and documentation.
- ML remains untouched.
- Interfaces flow from metadata records to ordered windows, then cVAE tensors, then trial artifacts.
