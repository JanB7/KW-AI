# Sequential cVAE GRU Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add causal per-file temporal memory to the paired-stereo cVAE.

**Architecture:** Raw stereo remains `(batch, 2, frames)` until the paired encoders produce one vector per window. Chronological windows from one source form a sequence for a unidirectional GRU; its state is reset for every source and the contextual output drives posterior, reconstruction, and classification heads.

**Tech Stack:** PyTorch, existing FiLM cVAE, NumPy, pytest.

## Global Constraints

- Preserve the two input channels as paired stereo through all audio encoders.
- Shuffle sources, never windows within a source.
- Use a unidirectional GRU and reset state at source boundaries.
- Do not modify baseline VAE/K-Means behavior.

---

### Task 1: Add temporal state to the cVAE

**Files:**
- Modify: `src/nn/cvae.py`
- Test: `src/tests/test_cvae.py`

**Interfaces:**
- Consumes: `ConditionalVAE.forward(raw_stereo, condition)`.
- Produces: `ConditionalVAE.forward_sequence(raw_stereo, condition, hidden_state=None)` where audio is `(batch, windows, 2, frames)`, condition is `(batch, windows, condition_dim)`, and the return value includes one `CVAEOutput` per sequence position plus final GRU state.

- [ ] **Step 1: Write failing sequence tests**

```python
output, state = model.forward_sequence(audio, condition)
assert output.class_logits.shape == (1, 3, 2)
assert state.shape[1] == 1
```

```python
first, state = model.forward_sequence(audio[:, :1], condition[:, :1])
continued, _ = model.forward_sequence(audio[:, 1:], condition[:, 1:], state)
assert not torch.allclose(output.class_logits[:, 1:], continued.class_logits)
```

- [ ] **Step 2: Run the new tests to verify failure**

Run: `.venv\Scripts\python.exe -m pytest src\tests\test_cvae.py -q -p no:cacheprovider`

Expected: FAIL because `forward_sequence` does not exist.

- [ ] **Step 3: Implement the minimal GRU path**

```python
self.temporal_gru = nn.GRU(joint_dim, temporal_hidden_dim, batch_first=True)
context, final_state = self.temporal_gru(sequence_features, hidden_state)
```

Use the existing paired raw and spectral encoders for each sequence element. Run latent heads on flattened GRU context and reshape every output back to `(batch, windows, ...)`.

- [ ] **Step 4: Run the model tests**

Run: `.venv\Scripts\python.exe -m pytest src\tests\test_cvae.py -q -p no:cacheprovider`

Expected: PASS.

### Task 2: Train and evaluate source sequences

**Files:**
- Modify: `src/nn/cvae_trainer.py`
- Test: `src/tests/test_cvae_trainer.py`

**Interfaces:**
- Consumes: ordered `ConditionedWindow` rows from `iter_conditioned_windows`.
- Produces: source-bounded sequence batches and HPO values `gru_hidden_dim`, `gru_layers`.

- [ ] **Step 1: Write failing source-boundary and configuration tests**

```python
sequences = trainer._source_sequences(windows)
assert [[window.window_index for window in sequence] for sequence in sequences] == [[0, 1], [0, 1]]
assert configured.gru_layers == 2
```

- [ ] **Step 2: Run the new tests to verify failure**

Run: `.venv\Scripts\python.exe -m pytest src\tests\test_cvae_trainer.py -q -p no:cacheprovider`

Expected: FAIL because source sequence batching and GRU settings are absent.

- [ ] **Step 3: Implement sequential train/evaluation calls**

```python
for sequence in self._source_sequences(training_windows):
    output, _ = model.forward_sequence(audio, condition)
```

Keep source state local to this call, use one source sequence per optimizer update, and preserve ordered per-window validation scores. Add GRU dimensions/layers to `CVAETrainerConfig` and Optuna suggestions.

- [ ] **Step 4: Run trainer tests**

Run: `.venv\Scripts\python.exe -m pytest src\tests\test_cvae_trainer.py -q -p no:cacheprovider`

Expected: PASS.

### Task 3: Verify the integrated path

**Files:**
- Modify: `docs/README.md`
- Test: `src/tests/test_cvae.py`, `src/tests/test_cvae_trainer.py`

- [ ] **Step 1: Document the causal source-sequence behavior**

State that the GRU is unidirectional, state resets at source boundaries, and hyperparameter tuning includes GRU hidden width/layer count.

- [ ] **Step 2: Run the complete suite**

Run: `.venv\Scripts\python.exe -m pytest src\tests -q -p no:cacheprovider`

Expected: PASS.

- [ ] **Step 3: Check the final diff**

Run: `git diff --check`

Expected: no whitespace errors.
