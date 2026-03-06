"""Proton profiler module for nano-vllm.

Provides GPU kernel-level profiling via Triton's Proton profiler.
Fully independent from vLLM — no vLLM imports or dependencies.
"""

import os
from contextlib import contextmanager
from typing import Literal

# Module-level singleton for global profiler access
_profiler: "ProtonProfiler | None" = None


def get_profiler() -> "ProtonProfiler | None":
    """Return the global ProtonProfiler instance, or None if not set."""
    return _profiler


def set_profiler(profiler: "ProtonProfiler | None") -> None:
    """Set the global ProtonProfiler instance."""
    global _profiler
    _profiler = profiler


@contextmanager
def proton_scope(name: str):
    """Context manager that wraps proton.scope() when profiler is active.

    When no profiler is set (None), this is a no-op with zero overhead.
    """
    profiler = get_profiler()
    if profiler is None or not profiler.is_active():
        yield
        return
    with profiler._proton.scope(name):
        yield


class ProtonProfiler:
    """Proton profiler with start/stop lifecycle and configurable output.

    Args:
        output_dir: Directory for profiler output files.
        rank: GPU rank for multi-GPU setups. Used in output file naming.
        context: Proton context mode — "shadow" (GPU only) or "python" (full stacks).
        data: Output format — "tree" (.hatchet) or "trace" (.chrome_trace).
        backend: GPU backend — "cupti", "roctracer", "instrumentation", or "auto".
        hook: Kernel hook — "triton" or None.
        mode: Profiling mode string. Use "periodic_flushing" for multi-interval sessions.
    """

    def __init__(
        self,
        output_dir: str,
        rank: int = 0,
        context: Literal["shadow", "python"] = "shadow",
        data: Literal["tree", "trace"] = "tree",
        backend: Literal["cupti", "roctracer", "instrumentation", "auto"] = "auto",
        hook: Literal["triton"] | None = None,
        mode: str | None = None,
    ):
        # Lazy import — fails clearly if Proton is unavailable
        import triton.profiler as proton

        self._proton = proton
        self._output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self._rank = rank
        self._context = context
        self._data = data
        self._backend = backend
        self._hook = hook
        self._mode = mode

        # Session state
        self._session_id: int | None = None
        self._active = False
        self._periodic_mode = mode is not None and mode.startswith("periodic_flushing")
        self._session_created = False
        self._current_phase = 0

    def _output_name(self) -> str:
        """Build the output file name (without extension) for this rank.

        For periodic mode with phases > 0, includes a .part_{phase} suffix.
        Extension is added by Proton based on the data format.
        """
        base = f"{self._output_dir}/proton_rank{self._rank}"
        if self._periodic_mode and self._current_phase > 0:
            return f"{base}.part_{self._current_phase}"
        return base

    def _create_session(self) -> int:
        """Create a new Proton session with the configured parameters.

        Returns:
            The session ID from proton.start().
        """
        kwargs = {
            "context": self._context,
            "data": self._data,
        }
        if self._backend and self._backend != "auto":
            kwargs["backend"] = self._backend
        if self._mode:
            kwargs["mode"] = self._mode
        if self._hook:
            kwargs["hook"] = self._hook

        session_id = self._proton.start(self._output_name(), **kwargs)
        return session_id

    def start(self) -> None:
        """Start profiling.

        In periodic mode: creates session on first call, reactivates on subsequent calls.
        In normal mode: creates a new session each time.
        """
        if self._active:
            return

        if self._periodic_mode:
            if not self._session_created:
                # First start — create the persistent session
                self._session_id = self._create_session()
                self._session_created = True
            else:
                # Subsequent starts — reactivate the existing session
                self._proton.activate(session=self._session_id)
        else:
            self._session_id = self._create_session()

        self._active = True

    def stop(self) -> None:
        """Stop profiling.

        In periodic mode: deactivates with flushing and advances phase.
        In normal mode: finalizes the session.
        """
        if not self._active:
            return

        if self._periodic_mode:
            self._proton.deactivate(session=self._session_id, flushing=True)
            self._proton.data.advance_phase(session=self._session_id)
            self._current_phase += 1
        else:
            self._proton.finalize(session=self._session_id)
            self._session_id = None

        self._active = False

    def shutdown(self) -> None:
        """Shut down the profiler and finalize any persistent sessions.

        In periodic mode: finalizes the persistent session.
        In normal mode: stops if still active.
        """
        if self._active:
            self.stop()

        if self._periodic_mode and self._session_created:
            self._proton.finalize(session=self._session_id)
            self._session_id = None
            self._session_created = False

    def is_active(self) -> bool:
        """Return whether profiling is currently active."""
        return self._active

    def _scan_output_files(self) -> list[str]:
        """Scan the output directory for files produced by this rank.

        Filters by the "proton_rank{N}" prefix so multi-rank setups
        only report files belonging to this rank.

        Returns:
            Sorted list of output file paths for this rank.
        """
        prefix = f"proton_rank{self._rank}"
        if not os.path.isdir(self._output_dir):
            return []
        files = [
            os.path.join(self._output_dir, f)
            for f in sorted(os.listdir(self._output_dir))
            if f.startswith(prefix)
        ]
        return files

    def get_status(self) -> dict:
        """Return current profiler status as a plain dict.

        Scans the output directory for files produced by this rank.

        Returns:
            Dict with keys: active, current_phase, output_dir, output_files.
        """
        return {
            "active": self._active,
            "current_phase": self._current_phase,
            "output_dir": self._output_dir,
            "output_files": self._scan_output_files(),
        }
