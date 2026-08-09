# Audio VAE Training Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a command-line WAV ingestion, PostgreSQL tracking, VAE training, and latent-clustering framework.

**Architecture:** `main.py` starts one worker process. The worker invokes four packages in order: WAV ingestion, PostgreSQL run/file recording, PyTorch VAE training and embedding extraction, then K-Means clustering and assignment persistence. The VAE accepts an optional condition hook but deliberately trains unconditioned in this version.

**Tech Stack:** Python 3.11+, NumPy, SciPy, SQLAlchemy, psycopg, PyTorch, scikit-learn, pytest.

## Global Constraints

- Place every application and test package below `src/`; place all README documentation below `docs/`.
- Read uncompressed two-channel PCM16 WAV files sequentially from `--input-dir`, which defaults to `data`, and decode them through FFmpeg to float32.
- Use PostgreSQL via a supplied `DATABASE_URL` or `--database-url`.
- Do not persist raw audio arrays in the database.
- Train a plain VAE before clustering latent embeddings; retain an optional conditioning argument for a later cVAE.
- Run the pipeline in exactly one child process created by the root CLI.

---

## File structure

- `pyproject.toml`: dependencies, package discovery, pytest configuration, and CLI metadata.
- `main.py`: argparse command and child-process lifecycle.
- `src/data_manip/models.py`: immutable `AudioSample` and `IngestionFailure` data types.
- `src/data_manip/wav_reader.py`: recursive deterministic PCM16 WAV discovery and FFmpeg float32 decoding.
- `src/data_manip/preprocessor.py`: fixed-length array conversion.
- `src/database/models.py`: SQLAlchemy schema.
- `src/database/repository.py`: metadata and run/assignment persistence operations.
- `src/database/session.py`: engine, session factory, and schema initialization.
- `src/nn/model.py`: VAE model and loss function.
- `src/nn/trainer.py`: dataset, training loop, checkpointing, embedding extraction.
- `src/ml/trainer.py`: K-Means clustering validation and output.
- `src/pipeline.py`: ordered worker orchestration.
- `src/tests/`: unit and integration-boundary tests.
- `docs/README.md`: installation, configuration, usage, design, and cVAE extension guidance.

### Task 1: Establish the installable project and audio ingestion types

**Files:**
- Create: `pyproject.toml`
- Create: `src/data_manip/__init__.py`
- Create: `src/data_manip/models.py`
- Create: `src/data_manip/preprocessor.py`
- Create: `src/tests/__init__.py`
- Test: `src/tests/test_preprocessor.py`

**Interfaces:**
- Produces `AudioSample(path: Path, samples: NDArray[np.float32], sample_rate: int, channels: int, duration_seconds: float, sha256: str)`.
- Produces `AudioPreprocessor(target_samples: int).transform(samples: NDArray[np.float32]) -> NDArray[np.float32]`, preserving channel-first stereo `(2, frames)` inputs.

- [ ] **Step 1: Write the failing preprocessor tests**

```python
def test_transform_normalizes_and_pads() -> None:
    result = AudioPreprocessor(target_samples=5).transform(np.array([[2, -1], [1, -2]], dtype=np.int16))
    np.testing.assert_allclose(result, np.array([[1.0, -0.5, 0, 0, 0], [0.5, -1.0, 0, 0, 0]], dtype=np.float32))

def test_transform_truncates_long_audio() -> None:
    result = AudioPreprocessor(target_samples=2).transform(np.array([0.2, 0.3, 0.4], dtype=np.float32))
    np.testing.assert_allclose(result, np.array([0.2, 0.3], dtype=np.float32))
```

- [ ] **Step 2: Run the preprocessor tests to verify failure**

Run: `pytest src/tests/test_preprocessor.py -v`

Expected: collection failure because the package does not exist.

- [ ] **Step 3: Add package metadata, data types, and the minimal transform implementation**

```python
@dataclass(frozen=True, slots=True)
class AudioSample:
    path: Path
    samples: NDArray[np.float32]
    sample_rate: int
    channels: int
    duration_seconds: float
    sha256: str

class AudioPreprocessor:
    def __init__(self, target_samples: int) -> None: ...
    def transform(self, samples: NDArray[np.generic]) -> NDArray[np.float32]: ...
```

- [ ] **Step 4: Run the preprocessor tests to verify success**

Run: `pytest src/tests/test_preprocessor.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the independently testable project setup**

```bash
git add pyproject.toml src/data_manip src/tests
git commit -m "feat: add audio preprocessing foundation"
```

### Task 2: Implement deterministic WAV discovery and decoding

**Files:**
- Create: `src/data_manip/wav_reader.py`
- Modify: `src/data_manip/__init__.py`
- Test: `src/tests/test_wav_reader.py`

**Interfaces:**
- Consumes `AudioPreprocessor` and `AudioSample` from Task 1.
- Produces `WavReader(preprocessor).discover(input_dir: Path) -> list[Path]` and `.read(path: Path) -> AudioSample`.

- [ ] **Step 1: Write failing WAV reader tests with generated fixture files**

```python
def test_discover_is_recursive_and_sorted(tmp_path: Path) -> None:
    write_wav(tmp_path / "z.wav", [0, 1])
    write_wav(tmp_path / "nested" / "a.wav", [0, 1])
    assert [path.relative_to(tmp_path).as_posix() for path in reader.discover(tmp_path)] == ["nested/a.wav", "z.wav"]

def test_read_downmixes_and_records_hash(tmp_path: Path) -> None:
    path = write_stereo_wav(tmp_path / "sample.wav", [[1, 3], [3, 1]])
    sample = reader.read(path)
    assert sample.channels == 2
    assert sample.samples.shape == (4,)
    assert len(sample.sha256) == 64
```

- [ ] **Step 2: Run the reader tests to verify failure**

Run: `pytest src/tests/test_wav_reader.py -v`

Expected: collection failure because `WavReader` is absent.

- [ ] **Step 3: Implement file discovery, PCM16 header validation, FFmpeg float32 decoding, hashing, and preprocessing**

```python
class WavReader:
    def discover(self, input_dir: Path) -> list[Path]:
        return sorted(path for path in input_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".wav")

    def read(self, path: Path) -> AudioSample:
        sample_rate, channels, frames = read_pcm16_header(path)
        raw_float32 = decode_with_ffmpeg(path)
        stereo = raw_float32.reshape(frames, channels).T
        return AudioSample(...)
```

- [ ] **Step 4: Run the reader tests to verify success**

Run: `pytest src/tests/test_wav_reader.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the reader implementation**

```bash
git add src/data_manip src/tests/test_wav_reader.py
git commit -m "feat: add sequential wav reader"
```

### Task 3: Add PostgreSQL persistence models and repositories

**Files:**
- Create: `src/database/__init__.py`
- Create: `src/database/models.py`
- Create: `src/database/session.py`
- Create: `src/database/repository.py`
- Test: `src/tests/test_repository.py`

**Interfaces:**
- Produces `create_session_factory(database_url: str) -> sessionmaker[Session]` and `initialize_schema(engine: Engine) -> None`.
- Produces `TrainingRepository(session).upsert_audio(sample, status, error=None) -> AudioFile`, `.start_run(config) -> TrainingRun`, `.complete_run(run, artifact_path) -> None`, `.fail_run(run, error) -> None`, and `.save_assignments(run, assignments) -> None`.

- [ ] **Step 1: Write repository tests against a disposable SQLAlchemy database**

```python
def test_upsert_audio_is_idempotent(session: Session, sample: AudioSample) -> None:
    repository = TrainingRepository(session)
    first = repository.upsert_audio(sample, status="ingested")
    second = repository.upsert_audio(sample, status="ingested")
    assert first.id == second.id

def test_assignments_are_attached_to_a_run(session: Session, sample: AudioSample) -> None:
    repository = TrainingRepository(session)
    audio = repository.upsert_audio(sample, status="ingested")
    run = repository.start_run({"latent_dim": 2})
    repository.save_assignments(run, {audio.id: 0})
    assert run.cluster_assignments[0].cluster_id == 0
```

- [ ] **Step 2: Run repository tests to verify failure**

Run: `pytest src/tests/test_repository.py -v`

Expected: collection failure because persistence modules are absent.

- [ ] **Step 3: Define SQLAlchemy mappings and repository transactions**

```python
class TrainingRun(Base):
    __tablename__ = "training_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    status: Mapped[str] = mapped_column(default="running")
    config: Mapped[dict[str, object]] = mapped_column(JSON)

class TrainingRepository:
    def upsert_audio(self, sample: AudioSample, status: str, error: str | None = None) -> AudioFile: ...
    def save_assignments(self, run: TrainingRun, assignments: Mapping[int, int]) -> None: ...
```

- [ ] **Step 4: Run repository tests to verify success**

Run: `pytest src/tests/test_repository.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the database layer**

```bash
git add src/database src/tests/test_repository.py
git commit -m "feat: add training metadata repository"
```

### Task 4: Implement the unconditioned VAE and trainer

**Files:**
- Create: `src/nn/__init__.py`
- Create: `src/nn/model.py`
- Create: `src/nn/trainer.py`
- Test: `src/tests/test_vae.py`

**Interfaces:**
- Produces `VAE(input_dim: int, latent_dim: int, hidden_dim: int)` and `vae_loss(reconstruction, target, mean, log_variance) -> Tensor`.
- Produces `VAETrainer(config).train(samples: NDArray[np.float32]) -> TrainingResult` and `.extract_embeddings(samples) -> NDArray[np.float32]`.

- [ ] **Step 1: Write failing model and trainer tests**

```python
def test_vae_returns_reconstruction_and_latent_statistics() -> None:
    model = VAE(input_dim=8, latent_dim=3, hidden_dim=4)
    reconstruction, mean, log_variance = model(torch.zeros((2, 8)))
    assert reconstruction.shape == (2, 8)
    assert mean.shape == log_variance.shape == (2, 3)

def test_vae_rejects_conditioning_in_baseline() -> None:
    with pytest.raises(ValueError, match="conditioning"):
        VAE(8, 3, 4)(torch.zeros((1, 8)), condition=torch.ones((1, 1)))
```

- [ ] **Step 2: Run VAE tests to verify failure**

Run: `pytest src/tests/test_vae.py -v`

Expected: collection failure because `VAE` is absent.

- [ ] **Step 3: Implement VAE layers, reparameterization, loss, checkpoints, and latent mean extraction**

```python
class VAE(nn.Module):
    def forward(self, inputs: Tensor, condition: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        if condition is not None:
            raise ValueError("conditioning is reserved for the cVAE implementation")
        mean, log_variance = self.encode(inputs)
        return self.decode(self.reparameterize(mean, log_variance)), mean, log_variance
```

- [ ] **Step 4: Run VAE tests to verify success**

Run: `pytest src/tests/test_vae.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the VAE package**

```bash
git add src/nn src/tests/test_vae.py
git commit -m "feat: add vae trainer and embeddings"
```

### Task 5: Implement K-Means clustering

**Files:**
- Create: `src/ml/__init__.py`
- Create: `src/ml/trainer.py`
- Test: `src/tests/test_cluster_trainer.py`

**Interfaces:**
- Produces `ClusterTrainer(clusters: int, random_state: int = 42).fit_predict(embeddings: NDArray[np.float32]) -> NDArray[np.int64]`.

- [ ] **Step 1: Write failing clustering tests**

```python
def test_fit_predict_returns_one_label_per_embedding() -> None:
    labels = ClusterTrainer(clusters=2).fit_predict(np.array([[0, 0], [0.1, 0], [9, 9], [9.1, 9]], dtype=np.float32))
    assert labels.shape == (4,)
    assert len(np.unique(labels)) == 2

def test_fit_predict_rejects_too_few_samples() -> None:
    with pytest.raises(ValueError, match="at least"):
        ClusterTrainer(clusters=2).fit_predict(np.array([[0, 0]], dtype=np.float32))
```

- [ ] **Step 2: Run cluster tests to verify failure**

Run: `pytest src/tests/test_cluster_trainer.py -v`

Expected: collection failure because `ClusterTrainer` is absent.

- [ ] **Step 3: Implement validation and deterministic K-Means execution**

```python
class ClusterTrainer:
    def fit_predict(self, embeddings: NDArray[np.float32]) -> NDArray[np.int64]:
        if embeddings.ndim != 2 or len(embeddings) < self.clusters:
            raise ValueError("embeddings must contain at least as many samples as clusters")
        return KMeans(n_clusters=self.clusters, random_state=self.random_state, n_init="auto").fit_predict(embeddings)
```

- [ ] **Step 4: Run cluster tests to verify success**

Run: `pytest src/tests/test_cluster_trainer.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the ML package**

```bash
git add src/ml src/tests/test_cluster_trainer.py
git commit -m "feat: add latent embedding clustering"
```

### Task 6: Orchestrate the child-process pipeline and document its use

**Files:**
- Create: `src/pipeline.py`
- Create: `main.py`
- Create: `docs/README.md`
- Create: `src/tests/test_pipeline.py`

**Interfaces:**
- Produces `run_pipeline(config: PipelineConfig) -> int`.
- Produces `main(argv: Sequence[str] | None = None) -> int`.

- [ ] **Step 1: Write failing pipeline tests using mocked boundary objects**

```python
def test_pipeline_calls_stages_in_order(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[str] = []
    monkeypatch.setattr("src.pipeline.WavReader", fake_reader(calls))
    monkeypatch.setattr("src.pipeline.VAETrainer", fake_vae(calls))
    monkeypatch.setattr("src.pipeline.ClusterTrainer", fake_clusterer(calls))
    assert run_pipeline(config_for(tmp_path)) == 0
    assert calls == ["discover", "read", "train", "embed", "cluster", "save"]
```

- [ ] **Step 2: Run the pipeline test to verify failure**

Run: `pytest src/tests/test_pipeline.py -v`

Expected: collection failure because the pipeline module is absent.

- [ ] **Step 3: Implement configuration parsing, worker orchestration, status changes, and README instructions**

```python
def main(argv: Sequence[str] | None = None) -> int:
    config = parse_args(argv)
    process = multiprocessing.Process(target=run_pipeline, args=(config,))
    process.start()
    process.join()
    return process.exitcode or 0
```

Document `DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/audio_training` and the command `python main.py train --input-dir data --epochs 10 --clusters 4` in `docs/README.md`.

- [ ] **Step 4: Run pipeline and full-suite verification**

Run: `pytest src/tests -v`

Expected: PASS.

- [ ] **Step 5: Commit the CLI, pipeline, and documentation**

```bash
git add main.py src/pipeline.py src/tests/test_pipeline.py docs/README.md
git commit -m "feat: add audio training pipeline cli"
```

## Plan self-review

- Spec coverage: Tasks 1–2 cover sequential WAV arrays, Task 3 covers PostgreSQL tracking, Task 4 covers the VAE/cVAE hook, Task 5 covers traditional unsupervised ML, and Task 6 covers the separate-process CLI and documentation.
- Placeholder scan: all files, command names, types, and test invocations are explicit.
- Type consistency: `AudioSample` flows from the reader to the repository; preprocessed arrays flow from the reader to `VAETrainer`; embeddings flow to `ClusterTrainer`; cluster IDs are stored by `TrainingRepository`.
