"""Behavior test for the one-command training interface."""

from pathlib import Path


def test_train_starts_one_physics_cvae_worker(monkeypatch, tmp_path: Path) -> None:
    """The command passes metadata and calibrated physics configuration together."""
    import cli

    processes = []

    class Process:
        exitcode = 0

        def __init__(self, *, target, args):
            self.target, self.args = target, args
            processes.append(self)

        def start(self) -> None:
            pass

        def join(self) -> None:
            pass

    monkeypatch.setattr(cli.multiprocessing, "Process", Process)

    exit_code = cli.main([
        "train", "--input-dir", str(tmp_path),
        "--database-url", "postgresql+psycopg://u:p@localhost/audio",
        "--field-notes-csv", str(tmp_path / "field_notes.csv"),
        "--modes-csv", str(tmp_path / "modes.csv"),
        "--physics-config", str(tmp_path / "physics.json"),
    ])

    assert exit_code == 0
    assert len(processes) == 1
    assert processes[0].target is cli._run_pipeline_process
    assert processes[0].args[0].physics_config.name == "physics.json"
