"""End-to-end profiling validation tests.

Integration tests that simulate the full bench.py / example.py profiling
lifecycle using a mock Proton that writes realistic output files to disk.

Tests cover:
- Tree format (.hatchet) output file creation and content
- Trace format (.chrome_trace) output file creation and content
- Periodic flushing mode with per-phase output files
- Scope annotations present in output (verified via proton.scope() calls)
- Full CLI-to-output pipeline: parse args → create profiler → start → stop → verify
"""

import importlib
import importlib.machinery
import importlib.util
import json
import os
import sys
import types
from contextlib import contextmanager
from unittest.mock import MagicMock, call

import pytest


# ============================================================
# Mock setup — simulates Proton writing output files
# ============================================================

def _build_tree_output(scopes: list[str]) -> str:
    """Build a minimal .hatchet JSON tree with scope names as children.

    Args:
        scopes: List of scope names to include as child frames.

    Returns:
        JSON string representing a Proton tree output.
    """
    children = []
    for scope_name in scopes:
        children.append({
            "frame": {"name": scope_name, "type": "function"},
            "metrics": {"time/ns": 1000},
            "children": [],
        })
    tree = {
        "frame": {"name": "ROOT", "type": "root"},
        "metrics": {"time/ns": 10000},
        "children": children,
    }
    return json.dumps(tree, indent=2)


def _build_trace_output(scopes: list[str]) -> str:
    """Build a minimal .chrome_trace JSON with scope names as events.

    Args:
        scopes: List of scope names to include as trace events.

    Returns:
        JSON string representing a Proton chrome_trace output.
    """
    events = []
    for i, scope_name in enumerate(scopes):
        events.append({
            "name": scope_name,
            "cat": "gpu",
            "ph": "X",
            "ts": i * 1000,
            "dur": 500,
            "pid": 0,
            "tid": 0,
        })
    return json.dumps({"traceEvents": events}, indent=2)


class _MockDataModule:
    """Mock for proton.data sub-module that tracks phase advances.

    Args:
        parent: The parent MockProtonWithFileOutput instance.
    """

    def __init__(self, parent: "MockProtonWithFileOutput"):
        self._parent = parent

    def advance_phase(self, session=None):
        """Advance the phase counter for a session.

        Args:
            session: Session ID whose phase to advance.
        """
        if session in self._parent._sessions:
            self._parent._sessions[session]["phase"] += 1


class MockProtonWithFileOutput:
    """Mock Proton that writes output files on finalize/deactivate.

    Simulates Proton's behavior of creating output files in the specified
    directory when a profiling session is stopped. Tracks phases for
    periodic flushing mode.
    """

    def __init__(self):
        self._sessions = {}  # session_id -> {name, data_format, scopes, phase}
        self._next_id = 0
        self._active_session = None
        self._scopes_recorded = []
        self.data = _MockDataModule(self)

    def start(self, name, *, context="shadow", data="tree", **kwargs):
        """Create and activate a profiling session.

        Args:
            name: Output file path (without extension).
            context: Proton context mode.
            data: Output format — "tree" or "trace".

        Returns:
            Integer session ID.
        """
        session_id = self._next_id
        self._next_id += 1
        self._sessions[session_id] = {
            "name": name,
            "data_format": data,
            "scopes": list(self._scopes_recorded),
            "phase": 0,
        }
        self._active_session = session_id
        self._scopes_recorded.clear()
        return session_id

    def finalize(self, session=None):
        """Finalize session and write output file.

        Args:
            session: Session ID to finalize.
        """
        if session is None or session not in self._sessions:
            return
        info = self._sessions[session]
        info["scopes"].extend(self._scopes_recorded)
        self._scopes_recorded.clear()
        self._write_output(info)

    def activate(self, session=None):
        """Reactivate a deactivated session.

        Args:
            session: Session ID to activate.
        """
        self._active_session = session

    def deactivate(self, session=None, flushing=False):
        """Deactivate a session, optionally flushing data to disk.

        Args:
            session: Session ID to deactivate.
            flushing: If True, write accumulated data to disk.
        """
        if flushing and session in self._sessions:
            info = self._sessions[session]
            info["scopes"].extend(self._scopes_recorded)
            self._scopes_recorded.clear()
            self._write_output(info)
        self._active_session = None

    @contextmanager
    def scope(self, name):
        """Record a scope annotation.

        Args:
            name: The scope name to record.
        """
        self._scopes_recorded.append(name)
        yield

    def _write_output(self, info):
        """Write an output file based on session config.

        Phase-aware: phase 0 writes to base name, phase > 0 writes
        to base.part_{phase} name.

        Args:
            info: Dict with name, data_format, scopes, and phase.
        """
        ext = ".hatchet" if info["data_format"] == "tree" else ".chrome_trace"
        base = info["name"]
        if info["phase"] > 0:
            base = f"{base}.part_{info['phase']}"
        path = base + ext
        os.makedirs(os.path.dirname(path), exist_ok=True)
        scopes = info["scopes"] if info["scopes"] else ["ROOT"]
        if info["data_format"] == "tree":
            content = _build_tree_output(scopes)
        else:
            content = _build_trace_output(scopes)
        with open(path, "w") as f:
            f.write(content)


# ============================================================
# Module loading — same isolation pattern as other test files
# ============================================================

# Create triton mock that delegates to our file-writing mock
_triton_mock = types.ModuleType("triton")
_triton_mock.__spec__ = importlib.machinery.ModuleSpec("triton", None)
_proton_mock_module = types.ModuleType("triton.profiler")
_proton_mock_module.__spec__ = importlib.machinery.ModuleSpec(
    "triton.profiler", None
)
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

ProtonProfiler = _profiler_mod.ProtonProfiler
get_profiler = _profiler_mod.get_profiler
set_profiler = _profiler_mod.set_profiler
proton_scope = _profiler_mod.proton_scope
add_profiler_args = _cli_mod.add_profiler_args
create_profiler_from_args = _cli_mod.create_profiler_from_args
print_profiler_status = _cli_mod.print_profiler_status


@pytest.fixture(autouse=True)
def reset_singleton():
    """Reset the module-level singleton before and after each test."""
    set_profiler(None)
    yield
    set_profiler(None)


def _make_profiler_with_mock(mock_proton, **kwargs):
    """Create a ProtonProfiler and replace _proton with the mock.

    Args:
        mock_proton: MockProtonWithFileOutput instance.
        **kwargs: ProtonProfiler constructor overrides.

    Returns:
        Configured ProtonProfiler with mock backend.
    """
    defaults = {"output_dir": "/tmp/proton_test", "rank": 0}
    defaults.update(kwargs)
    profiler = ProtonProfiler(**defaults)
    profiler._proton = mock_proton
    return profiler


# ============================================================
# Tree format (.hatchet) end-to-end tests
# ============================================================

class TestTreeFormatE2E:
    """End-to-end tests for tree format (.hatchet) output."""

    def test_tree_output_file_created(self, tmp_path):
        """Profiling session with data=tree creates a .hatchet file."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock, output_dir=str(tmp_path), data="tree"
        )
        profiler.start()
        profiler.stop()

        output_file = tmp_path / "proton_rank0.hatchet"
        assert output_file.exists(), f"Expected {output_file} to exist"

    def test_tree_output_file_non_empty(self, tmp_path):
        """Tree output file is non-empty."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock, output_dir=str(tmp_path), data="tree"
        )
        profiler.start()
        profiler.stop()

        output_file = tmp_path / "proton_rank0.hatchet"
        assert output_file.stat().st_size > 0

    def test_tree_output_valid_json(self, tmp_path):
        """Tree output file contains valid JSON."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock, output_dir=str(tmp_path), data="tree"
        )
        profiler.start()
        profiler.stop()

        output_file = tmp_path / "proton_rank0.hatchet"
        data = json.loads(output_file.read_text())
        assert "frame" in data
        assert data["frame"]["name"] == "ROOT"

    def test_tree_output_has_children(self, tmp_path):
        """Tree output has children array (scope entries)."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock, output_dir=str(tmp_path), data="tree"
        )
        set_profiler(profiler)
        profiler.start()
        # Simulate annotated code paths
        with proton_scope("LLMEngine.step/prefill"):
            pass
        with proton_scope("Attention.forward/prefill"):
            pass
        profiler.stop()

        output_file = tmp_path / "proton_rank0.hatchet"
        data = json.loads(output_file.read_text())
        assert "children" in data
        assert len(data["children"]) >= 2

    def test_tree_output_rank_naming(self, tmp_path):
        """Output file uses rank-aware naming."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock, output_dir=str(tmp_path), rank=1, data="tree"
        )
        profiler.start()
        profiler.stop()

        output_file = tmp_path / "proton_rank1.hatchet"
        assert output_file.exists()

    def test_tree_get_status_shows_files(self, tmp_path):
        """get_status() reports .hatchet files after profiling."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock, output_dir=str(tmp_path), data="tree"
        )
        profiler.start()
        profiler.stop()

        status = profiler.get_status()
        assert len(status["output_files"]) == 1
        assert status["output_files"][0].endswith(".hatchet")


# ============================================================
# Trace format (.chrome_trace) end-to-end tests
# ============================================================

class TestTraceFormatE2E:
    """End-to-end tests for trace format (.chrome_trace) output."""

    def test_trace_output_file_created(self, tmp_path):
        """Profiling session with data=trace creates a .chrome_trace file."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock, output_dir=str(tmp_path), data="trace"
        )
        profiler.start()
        profiler.stop()

        output_file = tmp_path / "proton_rank0.chrome_trace"
        assert output_file.exists(), f"Expected {output_file} to exist"

    def test_trace_output_file_non_empty(self, tmp_path):
        """Trace output file is non-empty."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock, output_dir=str(tmp_path), data="trace"
        )
        profiler.start()
        profiler.stop()

        output_file = tmp_path / "proton_rank0.chrome_trace"
        assert output_file.stat().st_size > 0

    def test_trace_output_valid_json(self, tmp_path):
        """Trace output file contains valid JSON with traceEvents."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock, output_dir=str(tmp_path), data="trace"
        )
        profiler.start()
        profiler.stop()

        output_file = tmp_path / "proton_rank0.chrome_trace"
        data = json.loads(output_file.read_text())
        assert "traceEvents" in data

    def test_trace_output_contains_scopes(self, tmp_path):
        """Trace output includes events for annotated scopes."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock, output_dir=str(tmp_path), data="trace"
        )
        set_profiler(profiler)
        profiler.start()
        with proton_scope("Sampler.forward"):
            pass
        with proton_scope("Attention.forward/decode"):
            pass
        profiler.stop()

        output_file = tmp_path / "proton_rank0.chrome_trace"
        data = json.loads(output_file.read_text())
        event_names = [e["name"] for e in data["traceEvents"]]
        assert "Sampler.forward" in event_names
        assert "Attention.forward/decode" in event_names

    def test_trace_get_status_shows_files(self, tmp_path):
        """get_status() reports .chrome_trace files after profiling."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock, output_dir=str(tmp_path), data="trace"
        )
        profiler.start()
        profiler.stop()

        status = profiler.get_status()
        assert len(status["output_files"]) == 1
        assert status["output_files"][0].endswith(".chrome_trace")


# ============================================================
# Periodic flushing with per-phase output files
# ============================================================

class TestPeriodicFlushingE2E:
    """End-to-end tests for periodic flushing mode with phase files."""

    def test_periodic_creates_files_on_deactivate(self, tmp_path):
        """Each stop() in periodic mode creates a phase output file."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock,
            output_dir=str(tmp_path),
            data="tree",
            mode="periodic_flushing",
        )

        # Cycle 1
        profiler.start()
        profiler.stop()
        # Cycle 2
        profiler.start()
        profiler.stop()
        # Cycle 3
        profiler.start()
        profiler.stop()

        profiler.shutdown()

        # Verify files were created
        files = sorted(os.listdir(tmp_path))
        hatchet_files = [f for f in files if f.endswith(".hatchet")]
        assert len(hatchet_files) >= 2, (
            f"Expected at least 2 .hatchet files, got {hatchet_files}"
        )

    def test_periodic_phase_file_naming(self, tmp_path):
        """Periodic mode produces files with .part_N naming convention."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock,
            output_dir=str(tmp_path),
            data="tree",
            mode="periodic_flushing",
        )

        # Run 3 cycles to produce phase files
        for _ in range(3):
            profiler.start()
            profiler.stop()
        profiler.shutdown()

        files = sorted(os.listdir(tmp_path))
        # First cycle writes to proton_rank0.hatchet (phase 0)
        assert "proton_rank0.hatchet" in files
        # Subsequent cycles write to proton_rank0.part_N.hatchet
        part_files = [f for f in files if ".part_" in f]
        assert len(part_files) >= 1

    def test_periodic_files_non_empty(self, tmp_path):
        """All periodic phase files are non-empty."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock,
            output_dir=str(tmp_path),
            data="tree",
            mode="periodic_flushing",
        )

        for _ in range(3):
            profiler.start()
            profiler.stop()
        profiler.shutdown()

        for f in os.listdir(tmp_path):
            filepath = tmp_path / f
            assert filepath.stat().st_size > 0, f"{f} is empty"

    def test_periodic_files_valid_json(self, tmp_path):
        """All periodic phase files contain valid JSON."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock,
            output_dir=str(tmp_path),
            data="tree",
            mode="periodic_flushing",
        )

        for _ in range(3):
            profiler.start()
            profiler.stop()
        profiler.shutdown()

        for f in os.listdir(tmp_path):
            filepath = tmp_path / f
            if filepath.suffix == ".hatchet" or f.endswith(".hatchet"):
                data = json.loads(filepath.read_text())
                assert "frame" in data

    def test_periodic_get_status_tracks_phase(self, tmp_path):
        """get_status() shows correct phase count after periodic cycles."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock,
            output_dir=str(tmp_path),
            data="tree",
            mode="periodic_flushing",
        )

        for _ in range(3):
            profiler.start()
            profiler.stop()

        status = profiler.get_status()
        assert status["current_phase"] == 3
        assert len(status["output_files"]) >= 2

    def test_periodic_get_status_shows_all_files(self, tmp_path):
        """get_status() lists all phase output files."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock,
            output_dir=str(tmp_path),
            data="tree",
            mode="periodic_flushing",
        )

        for _ in range(3):
            profiler.start()
            profiler.stop()
        profiler.shutdown()

        status = profiler.get_status()
        # All listed files should exist and be for rank 0
        for f in status["output_files"]:
            assert os.path.exists(f)
            assert "proton_rank0" in os.path.basename(f)


# ============================================================
# Scope annotation verification in output
# ============================================================

class TestScopeAnnotationsInOutput:
    """Tests verifying scope annotations appear in profiling output."""

    def test_tree_output_contains_engine_scopes(self, tmp_path):
        """Tree output includes engine scope annotations."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock, output_dir=str(tmp_path), data="tree"
        )
        set_profiler(profiler)
        profiler.start()

        # Simulate the scope annotations that bench.py would trigger
        with proton_scope("LLMEngine.step/prefill"):
            with proton_scope("Scheduler.schedule"):
                pass
            with proton_scope("ModelRunner.run_model/eager"):
                with proton_scope("Attention.forward/prefill"):
                    pass
                with proton_scope("Sampler.forward"):
                    pass

        profiler.stop()

        output_file = tmp_path / "proton_rank0.hatchet"
        data = json.loads(output_file.read_text())
        scope_names = [c["frame"]["name"] for c in data["children"]]
        assert "LLMEngine.step/prefill" in scope_names
        assert "Scheduler.schedule" in scope_names
        assert "ModelRunner.run_model/eager" in scope_names
        assert "Attention.forward/prefill" in scope_names
        assert "Sampler.forward" in scope_names

    def test_trace_output_contains_layer_scopes(self, tmp_path):
        """Trace output includes per-layer scope annotations."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock, output_dir=str(tmp_path), data="trace"
        )
        set_profiler(profiler)
        profiler.start()

        # Simulate layer-level annotations
        with proton_scope("Qwen3DecoderLayer.forward"):
            with proton_scope("Qwen3Attention.forward"):
                pass
            with proton_scope("Qwen3MLP.forward"):
                pass
        with proton_scope("VocabParallelEmbedding.forward"):
            pass
        with proton_scope("ParallelLMHead.forward"):
            pass

        profiler.stop()

        output_file = tmp_path / "proton_rank0.chrome_trace"
        data = json.loads(output_file.read_text())
        event_names = [e["name"] for e in data["traceEvents"]]
        assert "Qwen3DecoderLayer.forward" in event_names
        assert "Qwen3Attention.forward" in event_names
        assert "Qwen3MLP.forward" in event_names
        assert "VocabParallelEmbedding.forward" in event_names
        assert "ParallelLMHead.forward" in event_names

    def test_decode_vs_prefill_scopes_distinguished(self, tmp_path):
        """Output distinguishes prefill vs decode attention scopes."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock, output_dir=str(tmp_path), data="tree"
        )
        set_profiler(profiler)
        profiler.start()

        with proton_scope("LLMEngine.step/prefill"):
            with proton_scope("Attention.forward/prefill"):
                pass
        with proton_scope("LLMEngine.step/decode"):
            with proton_scope("Attention.forward/decode"):
                pass

        profiler.stop()

        output_file = tmp_path / "proton_rank0.hatchet"
        data = json.loads(output_file.read_text())
        scope_names = [c["frame"]["name"] for c in data["children"]]
        assert "Attention.forward/prefill" in scope_names
        assert "Attention.forward/decode" in scope_names
        assert "LLMEngine.step/prefill" in scope_names
        assert "LLMEngine.step/decode" in scope_names

    def test_cudagraph_scopes_in_output(self, tmp_path):
        """Output contains CUDA graph related scopes."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock, output_dir=str(tmp_path), data="tree"
        )
        set_profiler(profiler)
        profiler.start()

        with proton_scope("ModelRunner.run_model/cudagraph"):
            pass
        with proton_scope("ModelRunner.capture_cudagraph"):
            pass
        with proton_scope("ModelRunner.warmup_model"):
            pass
        with proton_scope("ModelRunner.allocate_kv_cache"):
            pass

        profiler.stop()

        output_file = tmp_path / "proton_rank0.hatchet"
        data = json.loads(output_file.read_text())
        scope_names = [c["frame"]["name"] for c in data["children"]]
        assert "ModelRunner.run_model/cudagraph" in scope_names
        assert "ModelRunner.capture_cudagraph" in scope_names
        assert "ModelRunner.warmup_model" in scope_names
        assert "ModelRunner.allocate_kv_cache" in scope_names


# ============================================================
# Full CLI-to-output pipeline tests
# ============================================================

class TestCLIPipeline:
    """Tests simulating the full bench.py/example.py pipeline."""

    def test_bench_pipeline_tree_format(self, tmp_path):
        """Simulate bench.py pipeline: CLI → profiler → start → stop → files."""
        import argparse

        parser = argparse.ArgumentParser()
        add_profiler_args(parser)
        args = parser.parse_args([
            "--profiler", "proton",
            "--proton-dir", str(tmp_path),
            "--proton-data", "tree",
        ])

        profiler = create_profiler_from_args(args)
        assert profiler is not None

        # Replace proton with file-writing mock
        mock = MockProtonWithFileOutput()
        profiler._proton = mock

        # Simulate bench.py lifecycle
        profiler.start()
        # (inference would happen here)
        with proton_scope("LLMEngine.step/prefill"):
            pass
        profiler.stop()
        profiler.shutdown()

        # Verify output
        status = profiler.get_status()
        assert len(status["output_files"]) == 1
        assert status["output_files"][0].endswith(".hatchet")
        assert os.path.getsize(status["output_files"][0]) > 0

    def test_bench_pipeline_trace_format(self, tmp_path):
        """Simulate bench.py pipeline with trace format."""
        import argparse

        parser = argparse.ArgumentParser()
        add_profiler_args(parser)
        args = parser.parse_args([
            "--profiler", "proton",
            "--proton-dir", str(tmp_path),
            "--proton-data", "trace",
        ])

        profiler = create_profiler_from_args(args)
        mock = MockProtonWithFileOutput()
        profiler._proton = mock

        profiler.start()
        with proton_scope("Attention.forward/decode"):
            pass
        profiler.stop()
        profiler.shutdown()

        status = profiler.get_status()
        assert len(status["output_files"]) == 1
        assert status["output_files"][0].endswith(".chrome_trace")

        # Verify content includes the scope
        data = json.loads(open(status["output_files"][0]).read())
        event_names = [e["name"] for e in data["traceEvents"]]
        assert "Attention.forward/decode" in event_names

    def test_bench_pipeline_periodic_flushing(self, tmp_path):
        """Simulate bench.py pipeline with periodic flushing mode."""
        import argparse

        parser = argparse.ArgumentParser()
        add_profiler_args(parser)
        args = parser.parse_args([
            "--profiler", "proton",
            "--proton-dir", str(tmp_path),
            "--proton-data", "tree",
            "--proton-mode", "periodic_flushing",
        ])

        profiler = create_profiler_from_args(args)
        mock = MockProtonWithFileOutput()
        profiler._proton = mock

        # Simulate 3 profiling intervals
        for _ in range(3):
            profiler.start()
            with proton_scope("LLMEngine.step/decode"):
                pass
            profiler.stop()

        profiler.shutdown()

        status = profiler.get_status()
        assert status["current_phase"] == 3
        assert len(status["output_files"]) >= 2

        # All output files should be non-empty valid JSON
        for fpath in status["output_files"]:
            assert os.path.getsize(fpath) > 0
            data = json.loads(open(fpath).read())
            assert "frame" in data

    def test_example_pipeline_with_all_options(self, tmp_path):
        """Simulate example.py pipeline with all CLI options."""
        import argparse

        parser = argparse.ArgumentParser()
        add_profiler_args(parser)
        args = parser.parse_args([
            "--profiler", "proton",
            "--proton-dir", str(tmp_path),
            "--proton-context", "python",
            "--proton-data", "trace",
            "--proton-hook", "triton",
        ])

        profiler = create_profiler_from_args(args)
        assert profiler._context == "python"
        assert profiler._data == "trace"
        assert profiler._hook == "triton"

        mock = MockProtonWithFileOutput()
        profiler._proton = mock

        # Simulate example.py lifecycle
        profiler.start()
        with proton_scope("LLMEngine.step/prefill"):
            with proton_scope("Sampler.forward"):
                pass
        profiler.stop()
        profiler.shutdown()

        status = profiler.get_status()
        assert len(status["output_files"]) == 1
        assert status["output_files"][0].endswith(".chrome_trace")

    def test_print_status_shows_files(self, tmp_path, capsys):
        """print_profiler_status prints output file paths."""
        mock = MockProtonWithFileOutput()
        profiler = _make_profiler_with_mock(
            mock, output_dir=str(tmp_path), data="tree"
        )
        profiler.start()
        profiler.stop()

        print_profiler_status(profiler)
        captured = capsys.readouterr()
        assert "proton_rank0.hatchet" in captured.out
        assert "Output files:" in captured.out

    def test_no_profiler_produces_no_files(self, tmp_path):
        """When --profiler is not set, no files are created."""
        import argparse

        parser = argparse.ArgumentParser()
        add_profiler_args(parser)
        args = parser.parse_args([])

        profiler = create_profiler_from_args(args)
        assert profiler is None
        assert len(os.listdir(tmp_path)) == 0


# ============================================================
# Multi-rank output tests
# ============================================================

class TestMultiRankOutput:
    """Tests verifying per-rank output file naming."""

    def test_two_ranks_produce_separate_files(self, tmp_path):
        """Two profilers with different ranks produce rank-specific files."""
        mock0 = MockProtonWithFileOutput()
        mock1 = MockProtonWithFileOutput()

        profiler0 = _make_profiler_with_mock(
            mock0, output_dir=str(tmp_path), rank=0, data="tree"
        )
        profiler1 = _make_profiler_with_mock(
            mock1, output_dir=str(tmp_path), rank=1, data="tree"
        )

        profiler0.start()
        profiler0.stop()
        profiler1.start()
        profiler1.stop()

        assert (tmp_path / "proton_rank0.hatchet").exists()
        assert (tmp_path / "proton_rank1.hatchet").exists()

    def test_rank_status_filters_correctly(self, tmp_path):
        """Each rank's get_status() only reports its own files."""
        mock0 = MockProtonWithFileOutput()
        mock1 = MockProtonWithFileOutput()

        profiler0 = _make_profiler_with_mock(
            mock0, output_dir=str(tmp_path), rank=0, data="tree"
        )
        profiler1 = _make_profiler_with_mock(
            mock1, output_dir=str(tmp_path), rank=1, data="tree"
        )

        profiler0.start()
        profiler0.stop()
        profiler1.start()
        profiler1.stop()

        status0 = profiler0.get_status()
        status1 = profiler1.get_status()
        assert len(status0["output_files"]) == 1
        assert "proton_rank0" in status0["output_files"][0]
        assert len(status1["output_files"]) == 1
        assert "proton_rank1" in status1["output_files"][0]
