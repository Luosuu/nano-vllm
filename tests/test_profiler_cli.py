"""Unit tests for the profiler CLI argument helpers.

Tests cover:
- add_profiler_args() adds all expected flags
- create_profiler_from_args() creates profiler with correct config
- create_profiler_from_args() returns None when --profiler not set
- create_profiler_from_args() raises when --proton-dir missing
- print_profiler_status() prints output info
- Argument defaults match expected values
- All --proton-* flags parse correctly
"""

import argparse
import importlib
import importlib.machinery
import importlib.util
import os
import sys
import types
from io import StringIO
from unittest.mock import MagicMock

import pytest

# Mock triton and triton.profiler before importing profiler modules.
_triton_mock = types.ModuleType("triton")
_triton_mock.__spec__ = importlib.machinery.ModuleSpec("triton", None)
_proton_mock_module = types.ModuleType("triton.profiler")
_proton_mock_module.__spec__ = importlib.machinery.ModuleSpec("triton.profiler", None)
# Add mock functions that ProtonProfiler.__init__ expects
_proton_mock_module.start = MagicMock(return_value=0)
_proton_mock_module.finalize = MagicMock()
_proton_mock_module.activate = MagicMock()
_proton_mock_module.deactivate = MagicMock()
_proton_mock_module.scope = MagicMock()
_data_mock = MagicMock()
_proton_mock_module.data = _data_mock
_triton_mock.profiler = _proton_mock_module
sys.modules["triton"] = _triton_mock
sys.modules["triton.profiler"] = _proton_mock_module

# Import profiler module directly to avoid nanovllm/__init__.py import chain
_profiler_spec = importlib.util.spec_from_file_location(
    "nanovllm.profiler",
    os.path.join(os.path.dirname(__file__), "..", "nanovllm", "profiler.py"),
)
_profiler_mod = importlib.util.module_from_spec(_profiler_spec)
sys.modules["nanovllm.profiler"] = _profiler_mod
_profiler_spec.loader.exec_module(_profiler_mod)

# Import profiler_cli module directly
_cli_spec = importlib.util.spec_from_file_location(
    "nanovllm.profiler_cli",
    os.path.join(os.path.dirname(__file__), "..", "nanovllm", "profiler_cli.py"),
)
_cli_mod = importlib.util.module_from_spec(_cli_spec)
sys.modules["nanovllm.profiler_cli"] = _cli_mod
_cli_spec.loader.exec_module(_cli_mod)

add_profiler_args = _cli_mod.add_profiler_args
create_profiler_from_args = _cli_mod.create_profiler_from_args
print_profiler_status = _cli_mod.print_profiler_status

ProtonProfiler = _profiler_mod.ProtonProfiler
get_profiler = _profiler_mod.get_profiler
set_profiler = _profiler_mod.set_profiler


@pytest.fixture(autouse=True)
def reset_singleton():
    """Reset the module-level singleton before and after each test."""
    set_profiler(None)
    yield
    set_profiler(None)


def _make_parser() -> argparse.ArgumentParser:
    """Create a fresh parser with profiler args added."""
    parser = argparse.ArgumentParser()
    add_profiler_args(parser)
    return parser


class TestAddProfilerArgs:
    """Tests for add_profiler_args()."""

    def test_adds_profiler_flag(self):
        """--profiler flag is added and accepts 'proton'."""
        parser = _make_parser()
        args = parser.parse_args(["--profiler", "proton"])
        assert args.profiler == "proton"

    def test_profiler_default_none(self):
        """--profiler defaults to None."""
        parser = _make_parser()
        args = parser.parse_args([])
        assert args.profiler is None

    def test_proton_dir_flag(self):
        """--proton-dir flag is parsed correctly."""
        parser = _make_parser()
        args = parser.parse_args(["--proton-dir", "/tmp/output"])
        assert args.proton_dir == "/tmp/output"

    def test_proton_context_default(self):
        """--proton-context defaults to 'shadow'."""
        parser = _make_parser()
        args = parser.parse_args([])
        assert args.proton_context == "shadow"

    def test_proton_context_python(self):
        """--proton-context accepts 'python'."""
        parser = _make_parser()
        args = parser.parse_args(["--proton-context", "python"])
        assert args.proton_context == "python"

    def test_proton_data_default(self):
        """--proton-data defaults to 'tree'."""
        parser = _make_parser()
        args = parser.parse_args([])
        assert args.proton_data == "tree"

    def test_proton_data_trace(self):
        """--proton-data accepts 'trace'."""
        parser = _make_parser()
        args = parser.parse_args(["--proton-data", "trace"])
        assert args.proton_data == "trace"

    def test_proton_backend_default(self):
        """--proton-backend defaults to None (auto)."""
        parser = _make_parser()
        args = parser.parse_args([])
        assert args.proton_backend is None

    def test_proton_backend_cupti(self):
        """--proton-backend accepts 'cupti'."""
        parser = _make_parser()
        args = parser.parse_args(["--proton-backend", "cupti"])
        assert args.proton_backend == "cupti"

    def test_proton_mode_flag(self):
        """--proton-mode accepts arbitrary strings."""
        parser = _make_parser()
        args = parser.parse_args(["--proton-mode", "periodic_flushing"])
        assert args.proton_mode == "periodic_flushing"

    def test_proton_mode_default(self):
        """--proton-mode defaults to None."""
        parser = _make_parser()
        args = parser.parse_args([])
        assert args.proton_mode is None

    def test_proton_hook_default(self):
        """--proton-hook defaults to None."""
        parser = _make_parser()
        args = parser.parse_args([])
        assert args.proton_hook is None

    def test_proton_hook_triton(self):
        """--proton-hook accepts 'triton'."""
        parser = _make_parser()
        args = parser.parse_args(["--proton-hook", "triton"])
        assert args.proton_hook == "triton"

    def test_all_flags_together(self):
        """All flags can be used together."""
        parser = _make_parser()
        args = parser.parse_args([
            "--profiler", "proton",
            "--proton-dir", "/tmp/out",
            "--proton-context", "python",
            "--proton-data", "trace",
            "--proton-backend", "cupti",
            "--proton-mode", "periodic_flushing",
            "--proton-hook", "triton",
        ])
        assert args.profiler == "proton"
        assert args.proton_dir == "/tmp/out"
        assert args.proton_context == "python"
        assert args.proton_data == "trace"
        assert args.proton_backend == "cupti"
        assert args.proton_mode == "periodic_flushing"
        assert args.proton_hook == "triton"


class TestCreateProfilerFromArgs:
    """Tests for create_profiler_from_args()."""

    def test_returns_none_when_no_profiler(self):
        """Returns None when --profiler is not set."""
        parser = _make_parser()
        args = parser.parse_args([])
        result = create_profiler_from_args(args)
        assert result is None

    def test_raises_without_proton_dir(self):
        """Raises ValueError when --profiler proton without --proton-dir."""
        parser = _make_parser()
        args = parser.parse_args(["--profiler", "proton"])
        with pytest.raises(ValueError, match="--proton-dir is required"):
            create_profiler_from_args(args)

    def test_creates_profiler(self, tmp_path):
        """Creates a ProtonProfiler with correct configuration."""
        parser = _make_parser()
        args = parser.parse_args([
            "--profiler", "proton",
            "--proton-dir", str(tmp_path),
        ])
        profiler = create_profiler_from_args(args)
        assert profiler is not None
        assert isinstance(profiler, ProtonProfiler)
        assert profiler._output_dir == str(tmp_path)
        assert profiler._context == "shadow"
        assert profiler._data == "tree"

    def test_creates_profiler_with_all_options(self, tmp_path):
        """Creates profiler with all options set."""
        parser = _make_parser()
        args = parser.parse_args([
            "--profiler", "proton",
            "--proton-dir", str(tmp_path),
            "--proton-context", "python",
            "--proton-data", "trace",
            "--proton-backend", "cupti",
            "--proton-mode", "periodic_flushing",
            "--proton-hook", "triton",
        ])
        profiler = create_profiler_from_args(args)
        assert profiler._context == "python"
        assert profiler._data == "trace"
        assert profiler._backend == "cupti"
        assert profiler._mode == "periodic_flushing"
        assert profiler._hook == "triton"

    def test_sets_global_singleton(self, tmp_path):
        """create_profiler_from_args sets the global singleton."""
        parser = _make_parser()
        args = parser.parse_args([
            "--profiler", "proton",
            "--proton-dir", str(tmp_path),
        ])
        profiler = create_profiler_from_args(args)
        assert get_profiler() is profiler

    def test_no_singleton_when_no_profiler(self):
        """Global singleton stays None when --profiler not set."""
        parser = _make_parser()
        args = parser.parse_args([])
        create_profiler_from_args(args)
        assert get_profiler() is None

    def test_backend_auto_when_none(self, tmp_path):
        """Backend defaults to 'auto' when --proton-backend not specified."""
        parser = _make_parser()
        args = parser.parse_args([
            "--profiler", "proton",
            "--proton-dir", str(tmp_path),
        ])
        profiler = create_profiler_from_args(args)
        assert profiler._backend == "auto"


class TestPrintProfilerStatus:
    """Tests for print_profiler_status()."""

    def test_prints_output_dir(self, tmp_path, capsys):
        """Prints the output directory."""
        profiler = ProtonProfiler(output_dir=str(tmp_path))
        print_profiler_status(profiler)
        captured = capsys.readouterr()
        assert str(tmp_path) in captured.out

    def test_prints_no_files_message(self, tmp_path, capsys):
        """Prints 'no files' message when directory is empty."""
        profiler = ProtonProfiler(output_dir=str(tmp_path))
        print_profiler_status(profiler)
        captured = capsys.readouterr()
        assert "No output files found" in captured.out

    def test_prints_output_files(self, tmp_path, capsys):
        """Prints output file paths when files exist."""
        # Create a fake output file
        fake_file = tmp_path / "proton_rank0.hatchet"
        fake_file.write_text("test")
        profiler = ProtonProfiler(output_dir=str(tmp_path), rank=0)
        print_profiler_status(profiler)
        captured = capsys.readouterr()
        assert "proton_rank0.hatchet" in captured.out
        assert "Output files:" in captured.out


class TestBenchPyCLI:
    """Tests verifying bench.py has correct CLI structure via source inspection."""

    def test_bench_imports_profiler_cli(self):
        """bench.py imports from nanovllm.profiler_cli."""
        bench_path = os.path.join(os.path.dirname(__file__), "..", "bench.py")
        with open(bench_path) as f:
            source = f.read()
        assert "from nanovllm.profiler_cli import" in source

    def test_bench_uses_argparse(self):
        """bench.py uses argparse for CLI argument parsing."""
        bench_path = os.path.join(os.path.dirname(__file__), "..", "bench.py")
        with open(bench_path) as f:
            source = f.read()
        assert "argparse" in source
        assert "parser.parse_args()" in source

    def test_bench_calls_add_profiler_args(self):
        """bench.py calls add_profiler_args to register flags."""
        bench_path = os.path.join(os.path.dirname(__file__), "..", "bench.py")
        with open(bench_path) as f:
            source = f.read()
        assert "add_profiler_args(parser)" in source

    def test_bench_calls_create_profiler(self):
        """bench.py calls create_profiler_from_args."""
        bench_path = os.path.join(os.path.dirname(__file__), "..", "bench.py")
        with open(bench_path) as f:
            source = f.read()
        assert "create_profiler_from_args(args)" in source

    def test_bench_starts_profiler_before_inference(self):
        """bench.py starts profiler before the timed inference."""
        bench_path = os.path.join(os.path.dirname(__file__), "..", "bench.py")
        with open(bench_path) as f:
            source = f.read()
        # profiler.start() should appear before the timed generate() call
        start_pos = source.find("profiler.start()")
        generate_pos = source.find("llm.generate(prompt_token_ids")
        assert start_pos != -1, "profiler.start() not found"
        assert generate_pos != -1, "llm.generate() not found"
        assert start_pos < generate_pos, "profiler.start() should be before generate()"

    def test_bench_stops_profiler_after_inference(self):
        """bench.py stops profiler after inference."""
        bench_path = os.path.join(os.path.dirname(__file__), "..", "bench.py")
        with open(bench_path) as f:
            source = f.read()
        generate_pos = source.find("llm.generate(prompt_token_ids")
        stop_pos = source.find("profiler.stop()")
        assert stop_pos > generate_pos, "profiler.stop() should be after generate()"

    def test_bench_prints_status(self):
        """bench.py prints profiler status after profiling."""
        bench_path = os.path.join(os.path.dirname(__file__), "..", "bench.py")
        with open(bench_path) as f:
            source = f.read()
        assert "print_profiler_status(profiler)" in source

    def test_bench_calls_shutdown(self):
        """bench.py calls profiler.shutdown() after stop."""
        bench_path = os.path.join(os.path.dirname(__file__), "..", "bench.py")
        with open(bench_path) as f:
            source = f.read()
        assert "profiler.shutdown()" in source


class TestExamplePyCLI:
    """Tests verifying example.py has correct CLI structure via source inspection."""

    @pytest.fixture(autouse=True)
    def _load_source(self):
        """Load example.py source once for all tests in this class."""
        example_path = os.path.join(os.path.dirname(__file__), "..", "example.py")
        with open(example_path) as f:
            self.source = f.read()

    def test_imports_profiler_cli(self):
        """example.py imports from nanovllm.profiler_cli."""
        assert "from nanovllm.profiler_cli import" in self.source

    def test_imports_add_profiler_args(self):
        """example.py imports add_profiler_args."""
        assert "add_profiler_args" in self.source

    def test_imports_create_profiler_from_args(self):
        """example.py imports create_profiler_from_args."""
        assert "create_profiler_from_args" in self.source

    def test_imports_print_profiler_status(self):
        """example.py imports print_profiler_status."""
        assert "print_profiler_status" in self.source

    def test_uses_argparse(self):
        """example.py uses argparse for CLI argument parsing."""
        assert "argparse" in self.source
        assert "parser.parse_args()" in self.source

    def test_calls_add_profiler_args(self):
        """example.py calls add_profiler_args to register flags."""
        assert "add_profiler_args(parser)" in self.source

    def test_calls_create_profiler(self):
        """example.py calls create_profiler_from_args."""
        assert "create_profiler_from_args(args)" in self.source

    def test_starts_profiler_before_generate(self):
        """example.py starts profiler before the generate() call."""
        start_pos = self.source.find("profiler.start()")
        generate_pos = self.source.find("llm.generate(")
        assert start_pos != -1, "profiler.start() not found"
        assert generate_pos != -1, "llm.generate() not found"
        assert start_pos < generate_pos, "profiler.start() should be before generate()"

    def test_stops_profiler_after_generate(self):
        """example.py stops profiler after inference."""
        generate_pos = self.source.find("llm.generate(")
        stop_pos = self.source.find("profiler.stop()")
        assert stop_pos > generate_pos, "profiler.stop() should be after generate()"

    def test_calls_shutdown(self):
        """example.py calls profiler.shutdown() after stop."""
        assert "profiler.shutdown()" in self.source

    def test_prints_status(self):
        """example.py prints profiler status after profiling."""
        assert "print_profiler_status(profiler)" in self.source

    def test_profiler_lifecycle_order(self):
        """example.py has correct lifecycle order: start -> generate -> stop -> shutdown -> print."""
        start_pos = self.source.find("profiler.start()")
        generate_pos = self.source.find("llm.generate(")
        stop_pos = self.source.find("profiler.stop()")
        shutdown_pos = self.source.find("profiler.shutdown()")
        print_pos = self.source.find("print_profiler_status(profiler)")
        assert start_pos < generate_pos < stop_pos < shutdown_pos < print_pos
