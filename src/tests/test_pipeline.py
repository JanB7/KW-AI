"""Integration-boundary tests for pipeline orchestration and the CLI process."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from data_manip.models import AudioSample


def _sample(path: Path) -> AudioSample:
    return AudioSample(
        path=path,
        samples=np.zeros((2, 4), dtype=np.float32),
        sample_rate=8_000,
        channels=2,
        duration_seconds=0.0005,
        sha256="a" * 64,
    )


def _install_pipeline_fakes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    calls: list[str],
    *,
    bad_path: Path | None = None,
    training_error: Exception | None = None,
    start_error: Exception | None = None,
    upsert_error: Exception | None = None,
) -> None:
    """Replace external boundaries while retaining the real orchestrator."""
    import pipeline

    good_path = tmp_path / "good.wav"

    class Reader:
        def __init__(self, preprocessor: object) -> None:
            assert getattr(preprocessor, "target_samples") == 4

        def discover(self, input_dir: Path) -> list[Path]:
            calls.append("discover")
            return ([bad_path] if bad_path else []) + [good_path]

        def read(self, path: Path) -> AudioSample:
            calls.append(f"read:{path.name}")
            if path == bad_path:
                raise ValueError("invalid PCM")
            return _sample(path)

    class Trainer:
        def __init__(self, config: object) -> None:
            assert getattr(config, "checkpoint_path") == tmp_path / "out" / "vae-7.pt"

        def train(self, samples: np.ndarray) -> SimpleNamespace:
            calls.append("train")
            assert samples.shape == (1, 2, 4)
            if training_error:
                raise training_error
            return SimpleNamespace(
                checkpoint_path=tmp_path / "out" / "vae-7.pt",
                final_loss=0.25,
                epochs=1,
                device="cpu",
            )

        def extract_embeddings(self, samples: np.ndarray) -> np.ndarray:
            calls.append("embed")
            assert samples.shape == (1, 2, 4)
            return np.zeros((1, 2), dtype=np.float32)

    class Clusterer:
        def __init__(self, clusters: int) -> None:
            assert clusters == 1

        def fit_predict(self, embeddings: np.ndarray) -> np.ndarray:
            calls.append("cluster")
            assert embeddings.shape == (1, 2)
            return np.array([3], dtype=np.int64)

    class Repository:
        def __init__(self, session: object) -> None:
            pass

        def start_run(self, config: dict[str, object]) -> SimpleNamespace:
            calls.append("start")
            assert config["frames"] == 4
            assert "database_url" not in config
            if start_error:
                raise start_error
            return SimpleNamespace(id=7)

        def record_ingestion_failure(self, path: Path, error: str) -> None:
            calls.append(f"failure:{path.name}:{error}")

        def upsert_audio(
            self, sample: AudioSample, status: str
        ) -> SimpleNamespace:
            calls.append("upsert")
            assert status == "ingested"
            if upsert_error:
                raise upsert_error
            return SimpleNamespace(id=11)

        def save_model_artifact(
            self,
            run: object,
            checkpoint_path: str,
            metadata: dict[str, object],
        ) -> None:
            calls.append("artifact")
            assert metadata == {
                "epochs": 1,
                "final_loss": 0.25,
                "device": "cpu",
            }

        def save_assignments(
            self, run: object, assignments: dict[int, int]
        ) -> None:
            calls.append("assignments")
            assert assignments == {11: 3}

        def complete_run(self, run: object, artifact_path: str) -> None:
            calls.append("complete")

        def fail_run(self, run: object, error: str) -> None:
            calls.append(f"fail:{error}")

    class Session:
        def __enter__(self) -> "Session":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def rollback(self) -> None:
            calls.append("rollback")

    class Factory:
        kw = {"bind": object()}

        def __call__(self) -> Session:
            return Session()

    monkeypatch.setattr(pipeline, "WavReader", Reader)
    monkeypatch.setattr(pipeline, "VAETrainer", Trainer)
    monkeypatch.setattr(pipeline, "ClusterTrainer", Clusterer)
    monkeypatch.setattr(pipeline, "TrainingRepository", Repository)
    monkeypatch.setattr(pipeline, "create_session_factory", lambda url: Factory())
    monkeypatch.setattr(
        pipeline, "initialize_schema", lambda engine: calls.append("schema")
    )


def _config(tmp_path: Path) -> object:
    from pipeline import PipelineConfig

    return PipelineConfig(
        database_url="postgresql+psycopg://user:password@localhost/audio",
        input_dir=tmp_path,
        output_dir=tmp_path / "out",
        epochs=1,
        batch_size=1,
        latent_dim=2,
        clusters=1,
        frames=4,
    )


def test_pipeline_runs_stereo_training_stages_in_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Removing or reordering a required worker stage breaks the pipeline contract."""
    from pipeline import run_pipeline

    calls: list[str] = []
    _install_pipeline_fakes(monkeypatch, tmp_path, calls)

    assert run_pipeline(_config(tmp_path)) == 0
    assert calls == [
        "schema",
        "start",
        "discover",
        "read:good.wav",
        "upsert",
        "train",
        "artifact",
        "embed",
        "cluster",
        "assignments",
        "complete",
    ]


def test_pipeline_records_bad_wav_and_continues_with_valid_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One invalid source cannot prevent a later valid source from being trained."""
    from pipeline import run_pipeline

    calls: list[str] = []
    bad_path = tmp_path / "bad.wav"
    _install_pipeline_fakes(monkeypatch, tmp_path, calls, bad_path=bad_path)

    assert run_pipeline(_config(tmp_path)) == 0
    assert calls.index("failure:bad.wav:invalid PCM") < calls.index("read:good.wav")
    assert "train" in calls
    assert "complete" in calls


def test_pipeline_marks_run_failed_when_training_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A fatal stage leaves a failed TrainingRun rather than a running record."""
    from pipeline import run_pipeline

    calls: list[str] = []
    _install_pipeline_fakes(
        monkeypatch, tmp_path, calls, training_error=RuntimeError("training broke")
    )

    assert run_pipeline(_config(tmp_path)) == 1
    assert calls[-1] == "fail:training broke"
    assert "complete" not in calls


def test_pipeline_rolls_back_failed_database_write_before_failing_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failed commit is rolled back before the run status can be updated."""
    from pipeline import run_pipeline

    calls: list[str] = []
    _install_pipeline_fakes(
        monkeypatch,
        tmp_path,
        calls,
        upsert_error=RuntimeError("database write failed"),
    )

    assert run_pipeline(_config(tmp_path)) == 1
    assert calls[-2:] == ["rollback", "fail:database write failed"]


def test_pipeline_returns_failure_when_start_run_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A run-record creation error returns a worker failure without a run update."""
    from pipeline import run_pipeline

    calls: list[str] = []
    _install_pipeline_fakes(
        monkeypatch,
        tmp_path,
        calls,
        start_error=RuntimeError("could not start run"),
    )

    assert run_pipeline(_config(tmp_path)) == 1
    assert calls == ["schema", "start", "rollback"]


def test_main_starts_exactly_one_child_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The CLI delegates pipeline work to one multiprocessing child."""
    import cli

    processes: list[object] = []

    class Process:
        exitcode = 0

        def __init__(self, *, target: object, args: tuple[object, ...]) -> None:
            self.target = target
            self.args = args
            self.started = False
            self.joined = False
            processes.append(self)

        def start(self) -> None:
            self.started = True

        def join(self) -> None:
            self.joined = True

    monkeypatch.setattr(cli.multiprocessing, "Process", Process)

    exit_code = cli.main(
        [
            "train",
            "--input-dir",
            str(tmp_path),
            "--database-url",
            "postgresql+psycopg://user:password@localhost/audio",
            "--frames",
            "4",
        ]
    )

    assert exit_code == 0
    assert len(processes) == 1
    assert processes[0].started
    assert processes[0].joined
    assert processes[0].target is cli._run_pipeline_process


def test_main_rejects_missing_database_url_before_spawning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Missing database configuration is rejected in the parent process."""
    import cli

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(
        cli.multiprocessing,
        "Process",
        lambda **kwargs: pytest.fail("invalid configuration spawned a process"),
    )

    with pytest.raises(SystemExit) as error:
        cli.main(["train", "--input-dir", str(tmp_path)])

    assert error.value.code == 2


def test_cvae_loader_decodes_persisted_conditioned_sources_at_48khz(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cVAE bridge joins persisted metadata to full, untrimmed source audio."""
    import pipeline

    monkeypatch.setattr(
        pipeline.WavReader,
        "read_full_48khz",
        lambda path: np.zeros((2, 48_000), dtype=np.float32),
    )
    rows = [
        (
            SimpleNamespace(id=7, path="sensor.wav"),
            SimpleNamespace(condition_values=[0.002, 21.0], defect_type="normal"),
        )
    ]

    sources = pipeline.load_conditioned_sources(rows, ("tof_seconds", "temperature"))

    assert sources[0].source_id == "7"
    assert sources[0].audio.shape == (2, 48_000)
    assert sources[0].condition == {"tof_seconds": 0.002, "temperature": 21.0}
    assert sources[0].label == "normal"


def test_main_starts_one_cvae_child_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The cVAE command uses the same process boundary as baseline training."""
    import cli

    processes: list[object] = []

    class Process:
        exitcode = 0

        def __init__(self, *, target: object, args: tuple[object, ...]) -> None:
            self.target, self.args = target, args
            processes.append(self)

        def start(self) -> None:
            pass

        def join(self) -> None:
            pass

    monkeypatch.setattr(cli.multiprocessing, "Process", Process)

    assert cli.main([
        "cvae-tune", "--database-url", "postgresql+psycopg://u:p@localhost/audio",
        "--output-dir", str(tmp_path), "--condition-names", "tof_seconds,temperature",
    ]) == 0
    assert len(processes) == 1
    assert processes[0].target is cli._run_cvae_pipeline_process
