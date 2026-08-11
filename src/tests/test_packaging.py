"""Installed-distribution tests for the src-layout packaging boundary."""

from pathlib import Path
import os
import subprocess
import sys
import textwrap


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_installed_distribution_imports_and_loads_cli_outside_checkout(
    tmp_path: Path,
) -> None:
    """A wheel-style install must not depend on the checkout being importable."""
    outside_checkout = tmp_path / "outside"
    wheel_root = tmp_path / "wheel"
    outside_checkout.mkdir()
    wheel_root.mkdir()

    build = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from setuptools import build_meta; "
                f"build_meta.build_wheel({str(wheel_root)!r})"
            ),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert build.returncode == 0, build.stderr
    wheel = next(wheel_root.glob("*.whl"))

    check_script = textwrap.dedent(
        f"""
        import importlib
        import importlib.metadata
        import os
        import sys

        checkout = os.path.normcase(os.path.abspath({str(PROJECT_ROOT)!r}))
        checkout_source = os.path.normcase(os.path.join(checkout, "src"))
        installed = os.path.abspath({str(wheel)!r})
        sys.path[:] = [installed] + [
            path
            for path in sys.path
            if os.path.normcase(os.path.abspath(path or os.curdir))
            not in (checkout, checkout_source, os.path.normcase(installed))
        ]

        for module_name in ("data_manip", "database", "nn", "physics", "pipeline"):
            module = importlib.import_module(module_name)
            assert os.path.normcase(module.__file__).startswith(
                os.path.normcase(installed)
            )

        distribution = next(
            distribution
            for distribution in importlib.metadata.distributions(path=[installed])
            if distribution.metadata["Name"] == "audio-vae-training"
        )
        entry_point = next(
            entry_point
            for entry_point in distribution.entry_points
            if entry_point.group == "console_scripts"
            and entry_point.name == "audio-vae-training"
        )
        sys.argv = ["audio-vae-training", "--help"]
        entry_point.load()()
        """
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(wheel)
    check = subprocess.run(
        [sys.executable, "-c", check_script],
        cwd=outside_checkout,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert check.returncode == 0, check.stderr
    assert "train" in check.stdout
