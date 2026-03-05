"""Unit tests for the ProtonProfiler module.

Tests cover:
- Initialization and config validation
- Start/stop lifecycle (normal and periodic modes)
- Singleton get_profiler/set_profiler access
- proton_scope context manager (active and no-op cases)
- get_status() return values
- Rank-aware output naming
"""

import importlib
import os
import sys
import types
from unittest.mock import MagicMock, patch

import pytest

# Mock triton and triton.profiler before importing profiler module.
# We need a proper module-like mock so transformers' import introspection works.
_triton_mock = types.ModuleType("triton")
_triton_mock.__spec__ = importlib.machinery.ModuleSpec("triton", None)
_proton_mock = types.ModuleType("triton.profiler")
_proton_mock.__spec__ = importlib.machinery.ModuleSpec("triton.profiler", None)
_triton_mock.profiler = _proton_mock
sys.modules["triton"] = _triton_mock
sys.modules["triton.profiler"] = _proton_mock

# Import profiler module directly to avoid triggering nanovllm/__init__.py
# which pulls in the full engine stack (transformers, torch, etc.)
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "nanovllm.profiler",
    os.path.join(os.path.dirname(__file__), "..", "nanovllm", "profiler.py"),
)
_profiler_mod = importlib.util.module_from_spec(_spec)
sys.modules["nanovllm.profiler"] = _profiler_mod
_spec.loader.exec_module(_profiler_mod)

ProtonProfiler = _profiler_mod.ProtonProfiler
get_profiler = _profiler_mod.get_profiler
set_profiler = _profiler_mod.set_profiler
proton_scope = _profiler_mod.proton_scope


@pytest.fixture(autouse=True)
def reset_singleton():
    """Reset the module-level singleton before and after each test."""
    set_profiler(None)
    yield
    set_profiler(None)


@pytest.fixture
def mock_proton():
    """Return a fresh MagicMock for triton.profiler and reset call counts."""
    mock = MagicMock()
    mock.start.return_value = 42  # session ID
    mock.data = MagicMock()
    return mock


def _make_profiler(mock_proton, **kwargs):
    """Create a ProtonProfiler and replace _proton with mock."""
    defaults = {"output_dir": "/tmp/proton_test", "rank": 0}
    defaults.update(kwargs)
    profiler = ProtonProfiler(**defaults)
    profiler._proton = mock_proton
    return profiler


# ============================================================
# Initialization tests
# ============================================================

class TestInitialization:
    """Tests for ProtonProfiler construction and config."""

    def test_default_config(self, mock_proton):
        """Default config uses shadow context, tree data, auto backend."""
        p = _make_profiler(mock_proton)
        assert p._context == "shadow"
        assert p._data == "tree"
        assert p._backend == "auto"
        assert p._hook is None
        assert p._mode is None
        assert not p._periodic_mode

    def test_custom_config(self, mock_proton):
        """Custom config values are stored correctly."""
        p = _make_profiler(
            mock_proton,
            context="python",
            data="trace",
            backend="cupti",
            hook="triton",
            mode="periodic_flushing",
        )
        assert p._context == "python"
        assert p._data == "trace"
        assert p._backend == "cupti"
        assert p._hook == "triton"
        assert p._mode == "periodic_flushing"
        assert p._periodic_mode

    def test_periodic_mode_with_format_suffix(self, mock_proton):
        """Mode string with format suffix is detected as periodic."""
        p = _make_profiler(mock_proton, mode="periodic_flushing:format=hatchet")
        assert p._periodic_mode

    def test_non_periodic_mode(self, mock_proton):
        """Non-periodic mode strings are not detected as periodic."""
        p = _make_profiler(mock_proton, mode="default")
        assert not p._periodic_mode

    def test_initial_state(self, mock_proton):
        """Profiler starts inactive with no session."""
        p = _make_profiler(mock_proton)
        assert not p._active
        assert p._session_id is None
        assert p._current_phase == 0


# ============================================================
# Start/Stop lifecycle tests (normal mode)
# ============================================================

class TestNormalLifecycle:
    """Tests for normal (non-periodic) start/stop lifecycle."""

    def test_start_creates_session(self, mock_proton):
        """start() calls proton.start() and sets active."""
        p = _make_profiler(mock_proton)
        p.start()
        assert p._active
        assert p._session_id == 42
        mock_proton.start.assert_called_once()

    def test_start_passes_config(self, mock_proton):
        """start() passes context, data, hook to proton.start()."""
        p = _make_profiler(mock_proton, context="python", data="trace", hook="triton")
        p.start()
        call_kwargs = mock_proton.start.call_args[1]
        assert call_kwargs["context"] == "python"
        assert call_kwargs["data"] == "trace"
        assert call_kwargs["hook"] == "triton"

    def test_start_omits_auto_backend(self, mock_proton):
        """backend="auto" is not passed to proton.start()."""
        p = _make_profiler(mock_proton, backend="auto")
        p.start()
        call_kwargs = mock_proton.start.call_args[1]
        assert "backend" not in call_kwargs

    def test_start_passes_explicit_backend(self, mock_proton):
        """Non-auto backend is passed to proton.start()."""
        p = _make_profiler(mock_proton, backend="cupti")
        p.start()
        call_kwargs = mock_proton.start.call_args[1]
        assert call_kwargs["backend"] == "cupti"

    def test_stop_finalizes_session(self, mock_proton):
        """stop() calls proton.finalize() in normal mode."""
        p = _make_profiler(mock_proton)
        p.start()
        p.stop()
        mock_proton.finalize.assert_called_once_with(session=42)
        assert not p._active
        assert p._session_id is None

    def test_start_idempotent_when_active(self, mock_proton):
        """Calling start() while active does nothing."""
        p = _make_profiler(mock_proton)
        p.start()
        p.start()  # should be no-op
        assert mock_proton.start.call_count == 1

    def test_stop_idempotent_when_inactive(self, mock_proton):
        """Calling stop() while inactive does nothing."""
        p = _make_profiler(mock_proton)
        p.stop()  # should be no-op
        mock_proton.finalize.assert_not_called()

    def test_start_stop_cycle(self, mock_proton):
        """Can do multiple start/stop cycles in normal mode."""
        p = _make_profiler(mock_proton)
        mock_proton.start.side_effect = [42, 43]
        p.start()
        p.stop()
        p.start()
        p.stop()
        assert mock_proton.start.call_count == 2
        assert mock_proton.finalize.call_count == 2

    def test_shutdown_stops_if_active(self, mock_proton):
        """shutdown() calls stop() if profiler is active."""
        p = _make_profiler(mock_proton)
        p.start()
        p.shutdown()
        assert not p._active
        mock_proton.finalize.assert_called_once()


# ============================================================
# Start/Stop lifecycle tests (periodic mode)
# ============================================================

class TestPeriodicLifecycle:
    """Tests for periodic flushing start/stop lifecycle."""

    def test_first_start_creates_session(self, mock_proton):
        """First start() in periodic mode creates session."""
        p = _make_profiler(mock_proton, mode="periodic_flushing")
        p.start()
        mock_proton.start.assert_called_once()
        assert p._session_created
        assert p._active

    def test_subsequent_start_activates(self, mock_proton):
        """Second start() in periodic mode calls activate(), not start()."""
        p = _make_profiler(mock_proton, mode="periodic_flushing")
        p.start()
        p.stop()
        p.start()
        assert mock_proton.start.call_count == 1  # only first call
        mock_proton.activate.assert_called_once_with(session=42)

    def test_stop_deactivates_with_flushing(self, mock_proton):
        """stop() in periodic mode calls deactivate(flushing=True)."""
        p = _make_profiler(mock_proton, mode="periodic_flushing")
        p.start()
        p.stop()
        mock_proton.deactivate.assert_called_once_with(session=42, flushing=True)

    def test_stop_advances_phase(self, mock_proton):
        """stop() in periodic mode advances phase."""
        p = _make_profiler(mock_proton, mode="periodic_flushing")
        p.start()
        p.stop()
        mock_proton.data.advance_phase.assert_called_once_with(session=42)
        assert p._current_phase == 1

    def test_multi_cycle_phase_tracking(self, mock_proton):
        """Multiple cycles advance phase correctly."""
        p = _make_profiler(mock_proton, mode="periodic_flushing")
        for i in range(3):
            p.start()
            p.stop()
        assert p._current_phase == 3
        assert mock_proton.data.advance_phase.call_count == 3

    def test_shutdown_finalizes_periodic(self, mock_proton):
        """shutdown() in periodic mode calls finalize() on the session."""
        p = _make_profiler(mock_proton, mode="periodic_flushing")
        p.start()
        p.stop()
        p.shutdown()
        mock_proton.finalize.assert_called_once_with(session=42)
        assert not p._session_created
        assert p._session_id is None

    def test_shutdown_stops_then_finalizes(self, mock_proton):
        """shutdown() while active stops first, then finalizes."""
        p = _make_profiler(mock_proton, mode="periodic_flushing")
        p.start()
        p.shutdown()  # should stop + finalize
        mock_proton.deactivate.assert_called_once()
        mock_proton.finalize.assert_called_once()


# ============================================================
# Singleton access tests
# ============================================================

class TestSingleton:
    """Tests for module-level get_profiler/set_profiler."""

    def test_default_is_none(self):
        """Default singleton is None."""
        assert get_profiler() is None

    def test_set_and_get(self, mock_proton):
        """set_profiler stores and get_profiler retrieves."""
        p = _make_profiler(mock_proton)
        set_profiler(p)
        assert get_profiler() is p

    def test_set_none(self, mock_proton):
        """Can clear singleton by setting None."""
        p = _make_profiler(mock_proton)
        set_profiler(p)
        set_profiler(None)
        assert get_profiler() is None


# ============================================================
# proton_scope tests
# ============================================================

class TestProtonScope:
    """Tests for the proton_scope context manager."""

    def test_noop_when_no_profiler(self):
        """proton_scope is a no-op when no profiler is set."""
        with proton_scope("test"):
            pass  # should not raise

    def test_noop_when_inactive(self, mock_proton):
        """proton_scope is a no-op when profiler is not active."""
        p = _make_profiler(mock_proton)
        set_profiler(p)
        with proton_scope("test"):
            pass
        mock_proton.scope.assert_not_called()

    def test_calls_proton_scope_when_active(self, mock_proton):
        """proton_scope delegates to proton.scope() when profiler is active."""
        p = _make_profiler(mock_proton)
        set_profiler(p)
        p.start()
        with proton_scope("my_scope"):
            pass
        mock_proton.scope.assert_called_once_with("my_scope")


# ============================================================
# get_status tests
# ============================================================

class TestGetStatus:
    """Tests for get_status() return values."""

    def test_initial_status(self, mock_proton):
        """Initial status shows inactive, phase 0, empty files."""
        p = _make_profiler(mock_proton, output_dir="/tmp/out")
        status = p.get_status()
        assert status == {
            "active": False,
            "current_phase": 0,
            "output_dir": "/tmp/out",
            "output_files": [],
        }

    def test_active_status(self, mock_proton):
        """Status shows active=True while profiling."""
        p = _make_profiler(mock_proton)
        p.start()
        assert p.get_status()["active"] is True

    def test_phase_status_after_cycles(self, mock_proton):
        """Phase increments after periodic stop cycles."""
        p = _make_profiler(mock_proton, mode="periodic_flushing")
        p.start()
        p.stop()
        p.start()
        p.stop()
        assert p.get_status()["current_phase"] == 2


# ============================================================
# Output naming tests
# ============================================================

class TestOutputNaming:
    """Tests for rank-aware output file naming."""

    def test_rank0_name(self, mock_proton):
        """Rank 0 output file uses proton_rank0 prefix."""
        p = _make_profiler(mock_proton, output_dir="/tmp/out", rank=0)
        assert p._output_name() == "/tmp/out/proton_rank0"

    def test_rank1_name(self, mock_proton):
        """Rank 1 output file uses proton_rank1 prefix."""
        p = _make_profiler(mock_proton, output_dir="/tmp/out", rank=1)
        assert p._output_name() == "/tmp/out/proton_rank1"

    def test_periodic_phase0_no_suffix(self, mock_proton):
        """Phase 0 in periodic mode has no .part_ suffix."""
        p = _make_profiler(mock_proton, output_dir="/tmp/out", mode="periodic_flushing")
        assert p._output_name() == "/tmp/out/proton_rank0"

    def test_periodic_phase1_has_suffix(self, mock_proton):
        """Phase > 0 in periodic mode includes .part_{phase} suffix."""
        p = _make_profiler(mock_proton, output_dir="/tmp/out", mode="periodic_flushing")
        p.start()
        p.stop()  # advances to phase 1
        assert p._output_name() == "/tmp/out/proton_rank0.part_1"

    def test_output_name_passed_to_proton_start(self, mock_proton):
        """proton.start() receives the rank-aware output name."""
        p = _make_profiler(mock_proton, output_dir="/tmp/out", rank=3)
        p.start()
        call_args = mock_proton.start.call_args
        assert call_args[0][0] == "/tmp/out/proton_rank3"


# ============================================================
# Periodic flushing sequence tests (US-002)
# ============================================================

class TestPeriodicFlushingSequence:
    """Tests for multi-cycle periodic flushing call sequences."""

    def test_three_cycle_call_sequence(self, mock_proton):
        """Verify exact call sequence over 3 start/stop cycles."""
        p = _make_profiler(mock_proton, mode="periodic_flushing")

        # Cycle 1: start creates session
        p.start()
        assert mock_proton.start.call_count == 1
        assert mock_proton.activate.call_count == 0
        p.stop()
        assert mock_proton.deactivate.call_count == 1
        assert mock_proton.data.advance_phase.call_count == 1

        # Cycle 2: start reactivates
        p.start()
        assert mock_proton.start.call_count == 1  # no new session
        assert mock_proton.activate.call_count == 1
        p.stop()
        assert mock_proton.deactivate.call_count == 2
        assert mock_proton.data.advance_phase.call_count == 2

        # Cycle 3: start reactivates again
        p.start()
        assert mock_proton.activate.call_count == 2
        p.stop()
        assert mock_proton.deactivate.call_count == 3
        assert mock_proton.data.advance_phase.call_count == 3

        # Session still alive — finalize not called yet
        mock_proton.finalize.assert_not_called()
        assert p._current_phase == 3

    def test_all_deactivate_calls_have_flushing_true(self, mock_proton):
        """Every deactivate() call must pass flushing=True."""
        p = _make_profiler(mock_proton, mode="periodic_flushing")
        for _ in range(5):
            p.start()
            p.stop()
        for call in mock_proton.deactivate.call_args_list:
            assert call[1]["flushing"] is True

    def test_session_id_persists_across_cycles(self, mock_proton):
        """Session ID stays the same across all cycles."""
        p = _make_profiler(mock_proton, mode="periodic_flushing")
        p.start()
        sid = p._session_id
        p.stop()
        p.start()
        assert p._session_id == sid
        p.stop()
        assert p._session_id == sid

    def test_activate_uses_correct_session_id(self, mock_proton):
        """activate() is called with the session ID from start()."""
        mock_proton.start.return_value = 99
        p = _make_profiler(mock_proton, mode="periodic_flushing")
        p.start()
        p.stop()
        p.start()
        mock_proton.activate.assert_called_with(session=99)

    def test_non_periodic_no_activate_or_deactivate(self, mock_proton):
        """Normal mode never calls activate() or deactivate()."""
        mock_proton.start.side_effect = [42, 43]
        p = _make_profiler(mock_proton)
        p.start()
        p.stop()
        p.start()
        p.stop()
        mock_proton.activate.assert_not_called()
        mock_proton.deactivate.assert_not_called()
        assert mock_proton.finalize.call_count == 2

    def test_shutdown_after_cycles_finalizes_once(self, mock_proton):
        """shutdown() after multiple cycles calls finalize() exactly once."""
        p = _make_profiler(mock_proton, mode="periodic_flushing")
        p.start()
        p.stop()
        p.start()
        p.stop()
        p.shutdown()
        mock_proton.finalize.assert_called_once_with(session=42)

    def test_shutdown_while_active_stops_then_finalizes(self, mock_proton):
        """shutdown() while active: deactivate + advance_phase + finalize."""
        p = _make_profiler(mock_proton, mode="periodic_flushing")
        p.start()
        p.shutdown()
        # stop() called first
        mock_proton.deactivate.assert_called_once()
        mock_proton.data.advance_phase.assert_called_once()
        # then finalize
        mock_proton.finalize.assert_called_once_with(session=42)
        assert not p._active
        assert not p._session_created

    def test_double_shutdown_is_safe(self, mock_proton):
        """Calling shutdown() twice does not raise or double-finalize."""
        p = _make_profiler(mock_proton, mode="periodic_flushing")
        p.start()
        p.stop()
        p.shutdown()
        p.shutdown()  # second call should be no-op
        mock_proton.finalize.assert_called_once()


# ============================================================
# Phase tracking and output file scanning tests (US-002)
# ============================================================

class TestPhaseTracking:
    """Tests for phase tracking and output file scanning."""

    def test_phase_starts_at_zero(self, mock_proton):
        """Initial phase is 0."""
        p = _make_profiler(mock_proton, mode="periodic_flushing")
        assert p._current_phase == 0

    def test_phase_increments_on_stop(self, mock_proton):
        """Phase increments by 1 on each stop() in periodic mode."""
        p = _make_profiler(mock_proton, mode="periodic_flushing")
        for expected in range(1, 4):
            p.start()
            p.stop()
            assert p._current_phase == expected

    def test_phase_unchanged_in_normal_mode(self, mock_proton):
        """Phase stays at 0 in normal mode."""
        mock_proton.start.side_effect = [42, 43]
        p = _make_profiler(mock_proton)
        p.start()
        p.stop()
        assert p._current_phase == 0

    def test_get_status_phase_after_cycles(self, mock_proton):
        """get_status() reports correct phase after multiple cycles."""
        p = _make_profiler(mock_proton, mode="periodic_flushing")
        for _ in range(3):
            p.start()
            p.stop()
        status = p.get_status()
        assert status["current_phase"] == 3

    def test_scan_output_files_empty_dir(self, mock_proton, tmp_path):
        """_scan_output_files() returns empty list for empty directory."""
        p = _make_profiler(mock_proton, output_dir=str(tmp_path))
        assert p._scan_output_files() == []

    def test_scan_output_files_nonexistent_dir(self, mock_proton):
        """_scan_output_files() returns empty list for nonexistent directory."""
        p = _make_profiler(mock_proton, output_dir="/nonexistent/dir")
        assert p._scan_output_files() == []

    def test_scan_output_files_filters_by_rank(self, mock_proton, tmp_path):
        """_scan_output_files() only returns files for this rank."""
        # Create files for rank 0 and rank 1
        (tmp_path / "proton_rank0.hatchet").write_text("data")
        (tmp_path / "proton_rank0.part_1.hatchet").write_text("data")
        (tmp_path / "proton_rank1.hatchet").write_text("data")
        (tmp_path / "other_file.txt").write_text("data")

        p = _make_profiler(mock_proton, output_dir=str(tmp_path), rank=0)
        files = p._scan_output_files()
        assert len(files) == 2
        assert all("proton_rank0" in f for f in files)

    def test_scan_output_files_sorted(self, mock_proton, tmp_path):
        """_scan_output_files() returns files in sorted order."""
        (tmp_path / "proton_rank0.part_2.hatchet").write_text("data")
        (tmp_path / "proton_rank0.hatchet").write_text("data")
        (tmp_path / "proton_rank0.part_1.hatchet").write_text("data")

        p = _make_profiler(mock_proton, output_dir=str(tmp_path), rank=0)
        files = p._scan_output_files()
        filenames = [os.path.basename(f) for f in files]
        assert filenames == [
            "proton_rank0.hatchet",
            "proton_rank0.part_1.hatchet",
            "proton_rank0.part_2.hatchet",
        ]

    def test_get_status_includes_scanned_files(self, mock_proton, tmp_path):
        """get_status() output_files comes from scanning the output directory."""
        (tmp_path / "proton_rank0.hatchet").write_text("data")
        p = _make_profiler(mock_proton, output_dir=str(tmp_path), rank=0)
        status = p.get_status()
        assert len(status["output_files"]) == 1
        assert "proton_rank0.hatchet" in status["output_files"][0]
