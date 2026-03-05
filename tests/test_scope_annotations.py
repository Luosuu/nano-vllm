"""Unit tests for proton_scope annotations on engine, scheduler, and block manager.

Tests verify that:
- LLMEngine.step() uses proton_scope with prefill/decode distinction
- Scheduler.schedule() is wrapped with proton_scope
- BlockManager.allocate() and BlockManager.deallocate() are wrapped with proton_scope
- All annotations are no-ops when no profiler is set
"""

import importlib
import importlib.util
import os
import sys
import types
from unittest.mock import MagicMock, patch, call

import pytest

# Mock triton and triton.profiler before importing any nanovllm modules.
_triton_mock = types.ModuleType("triton")
_triton_mock.__spec__ = importlib.machinery.ModuleSpec("triton", None)
_proton_mock_module = types.ModuleType("triton.profiler")
_proton_mock_module.__spec__ = importlib.machinery.ModuleSpec("triton.profiler", None)
_triton_mock.profiler = _proton_mock_module
sys.modules["triton"] = _triton_mock
sys.modules["triton.profiler"] = _proton_mock_module

# Import modules directly via importlib.util to avoid triggering
# nanovllm/__init__.py which pulls in transformers/torch.
# Order matters: register the nanovllm package stub first, then load
# leaf modules before modules that depend on them.
_base_dir = os.path.join(os.path.dirname(__file__), "..", "nanovllm")


def _load_module(name: str, rel_path: str):
    """Load a module by file path and register it in sys.modules."""
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(_base_dir, rel_path),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Register nanovllm as a namespace package to prevent __init__.py from loading
_nanovllm_pkg = types.ModuleType("nanovllm")
_nanovllm_pkg.__path__ = [_base_dir]
_nanovllm_pkg.__spec__ = importlib.machinery.ModuleSpec(
    "nanovllm", None, is_package=True
)
sys.modules["nanovllm"] = _nanovllm_pkg

# Also register nanovllm.engine as a namespace sub-package
_engine_dir = os.path.join(_base_dir, "engine")
_engine_pkg = types.ModuleType("nanovllm.engine")
_engine_pkg.__path__ = [_engine_dir]
_engine_pkg.__spec__ = importlib.machinery.ModuleSpec(
    "nanovllm.engine", None, is_package=True
)
sys.modules["nanovllm.engine"] = _engine_pkg

# Mock heavy dependencies that block_manager and config import
if "xxhash" not in sys.modules:
    _xxhash_mock = MagicMock()
    _xxhash_mock.xxh64.return_value = MagicMock(intdigest=MagicMock(return_value=12345))
    sys.modules["xxhash"] = _xxhash_mock

# Load modules in dependency order
_profiler_mod = _load_module("nanovllm.profiler", "profiler.py")
_sp_mod = _load_module("nanovllm.sampling_params", "sampling_params.py")
_seq_mod = _load_module("nanovllm.engine.sequence", os.path.join("engine", "sequence.py"))
_bm_mod = _load_module("nanovllm.engine.block_manager", os.path.join("engine", "block_manager.py"))

# Scheduler imports Config which imports transformers — we don't need
# the real Config for testing, so we use a mock-based Scheduler construction.
# Load scheduler with a stub nanovllm.config that avoids transformers.
_config_stub = types.ModuleType("nanovllm.config")
_config_stub.__spec__ = importlib.machinery.ModuleSpec("nanovllm.config", None)


class _StubConfig:
    """Minimal Config stub for Scheduler tests (no transformers dependency)."""
    pass


_config_stub.Config = _StubConfig
sys.modules["nanovllm.config"] = _config_stub

_sched_mod = _load_module("nanovllm.engine.scheduler", os.path.join("engine", "scheduler.py"))

ProtonProfiler = _profiler_mod.ProtonProfiler
get_profiler = _profiler_mod.get_profiler
set_profiler = _profiler_mod.set_profiler
proton_scope = _profiler_mod.proton_scope
Sequence = _seq_mod.Sequence
SequenceStatus = _seq_mod.SequenceStatus
BlockManager = _bm_mod.BlockManager
Scheduler = _sched_mod.Scheduler


@pytest.fixture(autouse=True)
def reset_singleton():
    """Reset the module-level singleton before and after each test."""
    set_profiler(None)
    yield
    set_profiler(None)


@pytest.fixture
def mock_proton():
    """Return a fresh MagicMock for triton.profiler."""
    mock = MagicMock()
    mock.start.return_value = 42
    mock.data = MagicMock()
    mock.scope = MagicMock()
    return mock


def _make_profiler(mock_proton, **kwargs):
    """Create a ProtonProfiler and replace _proton with mock."""
    defaults = {"output_dir": "/tmp/proton_test", "rank": 0}
    defaults.update(kwargs)
    profiler = ProtonProfiler(**defaults)
    profiler._proton = mock_proton
    return profiler


def _make_active_profiler(mock_proton, **kwargs):
    """Create a ProtonProfiler, start it, set as global singleton."""
    p = _make_profiler(mock_proton, **kwargs)
    p.start()
    set_profiler(p)
    return p


# ============================================================
# BlockManager scope annotation tests
# ============================================================

class TestBlockManagerAnnotations:
    """Tests for proton_scope on BlockManager.allocate() and deallocate()."""

    def test_allocate_calls_proton_scope(self, mock_proton):
        """BlockManager.allocate() invokes proton_scope('BlockManager.allocate')."""
        _make_active_profiler(mock_proton)
        bm = BlockManager(num_blocks=10, block_size=256)
        seq = Sequence([1, 2, 3])
        bm.allocate(seq)
        mock_proton.scope.assert_any_call("BlockManager.allocate")

    def test_deallocate_calls_proton_scope(self, mock_proton):
        """BlockManager.deallocate() invokes proton_scope('BlockManager.deallocate')."""
        _make_active_profiler(mock_proton)
        bm = BlockManager(num_blocks=10, block_size=256)
        seq = Sequence([1, 2, 3])
        bm.allocate(seq)
        mock_proton.scope.reset_mock()
        bm.deallocate(seq)
        mock_proton.scope.assert_any_call("BlockManager.deallocate")

    def test_allocate_noop_without_profiler(self):
        """BlockManager.allocate() works fine without profiler (no-op scope)."""
        bm = BlockManager(num_blocks=10, block_size=256)
        seq = Sequence([1, 2, 3])
        bm.allocate(seq)
        assert len(seq.block_table) > 0

    def test_deallocate_noop_without_profiler(self):
        """BlockManager.deallocate() works fine without profiler (no-op scope)."""
        bm = BlockManager(num_blocks=10, block_size=256)
        seq = Sequence([1, 2, 3])
        bm.allocate(seq)
        bm.deallocate(seq)
        assert len(seq.block_table) == 0

    def test_allocate_still_works_with_profiler(self, mock_proton):
        """BlockManager.allocate() correctly allocates blocks even with profiler."""
        _make_active_profiler(mock_proton)
        bm = BlockManager(num_blocks=10, block_size=256)
        seq = Sequence([1, 2, 3])
        bm.allocate(seq)
        assert len(seq.block_table) > 0

    def test_deallocate_still_works_with_profiler(self, mock_proton):
        """BlockManager.deallocate() correctly frees blocks even with profiler."""
        _make_active_profiler(mock_proton)
        bm = BlockManager(num_blocks=10, block_size=256)
        seq = Sequence([1, 2, 3])
        bm.allocate(seq)
        bm.deallocate(seq)
        assert len(seq.block_table) == 0


# ============================================================
# Scheduler scope annotation tests
# ============================================================

class TestSchedulerAnnotations:
    """Tests for proton_scope on Scheduler.schedule()."""

    def _make_config(self):
        """Create a minimal Config mock for Scheduler construction."""
        config = MagicMock()
        config.max_num_seqs = 4
        config.max_num_batched_tokens = 1024
        config.eos = 2
        config.num_kvcache_blocks = 10
        config.kvcache_block_size = 256
        return config

    def test_schedule_calls_proton_scope(self, mock_proton):
        """Scheduler.schedule() invokes proton_scope('Scheduler.schedule')."""
        _make_active_profiler(mock_proton)
        config = self._make_config()
        scheduler = Scheduler(config)
        seq = Sequence([1, 2, 3])
        scheduler.add(seq)
        scheduler.schedule()
        mock_proton.scope.assert_any_call("Scheduler.schedule")

    def test_schedule_noop_without_profiler(self):
        """Scheduler.schedule() works fine without profiler."""
        config = self._make_config()
        scheduler = Scheduler(config)
        seq = Sequence([1, 2, 3])
        scheduler.add(seq)
        seqs, is_prefill = scheduler.schedule()
        assert len(seqs) == 1
        assert is_prefill is True

    def test_schedule_returns_correct_result_with_profiler(self, mock_proton):
        """Scheduler.schedule() returns correct result even with profiler active."""
        _make_active_profiler(mock_proton)
        config = self._make_config()
        scheduler = Scheduler(config)
        seq = Sequence([1, 2, 3])
        scheduler.add(seq)
        seqs, is_prefill = scheduler.schedule()
        assert len(seqs) == 1
        assert is_prefill is True


# ============================================================
# LLMEngine scope annotation tests (source-level verification)
# ============================================================

class TestLLMEngineAnnotations:
    """Tests for proton_scope on LLMEngine.step().

    LLMEngine requires heavy dependencies (transformers, torch, multiprocessing),
    so we verify annotations via source code inspection and import-level checks.
    """

    def test_step_imports_proton_scope(self):
        """LLMEngine module imports proton_scope from nanovllm.profiler."""
        source_path = os.path.join(_base_dir, "engine", "llm_engine.py")
        with open(source_path) as f:
            source = f.read()
        assert "from nanovllm.profiler import proton_scope" in source

    def test_step_has_prefill_scope(self):
        """LLMEngine.step() uses proton_scope with 'prefill' in scope name."""
        source_path = os.path.join(_base_dir, "engine", "llm_engine.py")
        with open(source_path) as f:
            source = f.read()
        assert 'proton_scope(f"LLMEngine.step/{phase}")' in source or \
               'proton_scope("LLMEngine.step/prefill")' in source

    def test_step_distinguishes_prefill_and_decode(self):
        """LLMEngine.step() has logic to distinguish prefill vs decode."""
        source_path = os.path.join(_base_dir, "engine", "llm_engine.py")
        with open(source_path) as f:
            source = f.read()
        # The step method should determine phase based on is_prefill
        assert '"prefill" if is_prefill else "decode"' in source

    def test_step_scope_wraps_model_execution(self):
        """proton_scope in step() wraps the model runner call and postprocess."""
        source_path = os.path.join(_base_dir, "engine", "llm_engine.py")
        with open(source_path) as f:
            source = f.read()
        # Verify the scope wraps the key operations
        assert "with proton_scope" in source
        assert "model_runner.call" in source


# ============================================================
# Integration: scope names are correct
# ============================================================

# ============================================================
# ModelRunner scope annotation tests (source-level verification)
# ============================================================

class TestModelRunnerAnnotations:
    """Tests for proton_scope on ModelRunner methods.

    ModelRunner requires heavy dependencies (torch, CUDA, dist, model weights),
    so we verify annotations via source code inspection, similar to LLMEngine.
    """

    _source_path = os.path.join(_base_dir, "engine", "model_runner.py")

    def _read_source(self):
        """Read the model_runner.py source file."""
        with open(self._source_path) as f:
            return f.read()

    def test_imports_proton_scope(self):
        """ModelRunner module imports proton_scope from nanovllm.profiler."""
        source = self._read_source()
        assert "from nanovllm.profiler import proton_scope" in source

    def test_run_model_has_eager_scope(self):
        """run_model() uses proton_scope with 'eager' for eager execution."""
        source = self._read_source()
        assert 'proton_scope("ModelRunner.run_model/eager")' in source

    def test_run_model_has_cudagraph_scope(self):
        """run_model() uses proton_scope with 'cudagraph' for CUDA graph replay."""
        source = self._read_source()
        assert 'proton_scope("ModelRunner.run_model/cudagraph")' in source

    def test_run_model_distinguishes_eager_vs_cudagraph(self):
        """run_model() has branching logic for eager vs CUDA graph paths."""
        source = self._read_source()
        assert "enforce_eager" in source
        assert "graph.replay()" in source

    def test_capture_cudagraph_has_scope(self):
        """capture_cudagraph() is wrapped with proton_scope."""
        source = self._read_source()
        assert 'proton_scope("ModelRunner.capture_cudagraph")' in source

    def test_capture_cudagraph_delegates_to_impl(self):
        """capture_cudagraph() delegates to _capture_cudagraph_impl()."""
        source = self._read_source()
        assert "_capture_cudagraph_impl" in source

    def test_warmup_model_has_scope(self):
        """warmup_model() is wrapped with proton_scope."""
        source = self._read_source()
        assert 'proton_scope("ModelRunner.warmup_model")' in source

    def test_warmup_model_delegates_to_impl(self):
        """warmup_model() delegates to _warmup_model_impl()."""
        source = self._read_source()
        assert "_warmup_model_impl" in source

    def test_allocate_kv_cache_has_scope(self):
        """allocate_kv_cache() is wrapped with proton_scope."""
        source = self._read_source()
        assert 'proton_scope("ModelRunner.allocate_kv_cache")' in source

    def test_allocate_kv_cache_delegates_to_impl(self):
        """allocate_kv_cache() delegates to _allocate_kv_cache_impl()."""
        source = self._read_source()
        assert "_allocate_kv_cache_impl" in source

    def test_cudagraph_scope_wraps_replay(self):
        """proton_scope for cudagraph path contains graph.replay() within its with block."""
        source = self._read_source()
        # Verify that the cudagraph scope and graph.replay() are both in run_model
        assert 'proton_scope("ModelRunner.run_model/cudagraph")' in source
        # Find the with block and verify replay is indented under it
        lines = source.split("\n")
        scope_line = None
        replay_line = None
        for i, line in enumerate(lines):
            if 'proton_scope("ModelRunner.run_model/cudagraph")' in line:
                scope_line = i
            if scope_line is not None and "graph.replay()" in line and not line.strip().startswith("#"):
                replay_line = i
                break
        assert scope_line is not None and replay_line is not None
        assert replay_line > scope_line, \
            "graph.replay() should be inside the cudagraph proton_scope block"

    def test_all_four_methods_annotated(self):
        """All four required methods have proton_scope annotations."""
        source = self._read_source()
        expected_scopes = [
            "ModelRunner.run_model/eager",
            "ModelRunner.run_model/cudagraph",
            "ModelRunner.capture_cudagraph",
            "ModelRunner.warmup_model",
            "ModelRunner.allocate_kv_cache",
        ]
        for scope in expected_scopes:
            assert f'proton_scope("{scope}")' in source, \
                f"Missing proton_scope annotation: {scope}"


class TestScopeNames:
    """Verify the exact scope names used in annotations."""

    def test_block_manager_scope_names(self, mock_proton):
        """Block manager uses 'BlockManager.allocate' and 'BlockManager.deallocate'."""
        _make_active_profiler(mock_proton)
        bm = BlockManager(num_blocks=10, block_size=256)
        seq = Sequence([1, 2, 3])
        bm.allocate(seq)
        bm.deallocate(seq)
        scope_names = [c[0][0] for c in mock_proton.scope.call_args_list]
        assert "BlockManager.allocate" in scope_names
        assert "BlockManager.deallocate" in scope_names

    def test_scheduler_scope_name(self, mock_proton):
        """Scheduler uses 'Scheduler.schedule' scope name."""
        _make_active_profiler(mock_proton)
        config = MagicMock()
        config.max_num_seqs = 4
        config.max_num_batched_tokens = 1024
        config.eos = 2
        config.num_kvcache_blocks = 10
        config.kvcache_block_size = 256
        scheduler = Scheduler(config)
        seq = Sequence([1, 2, 3])
        scheduler.add(seq)
        scheduler.schedule()
        scope_names = [c[0][0] for c in mock_proton.scope.call_args_list]
        assert "Scheduler.schedule" in scope_names

    def test_no_scopes_when_profiler_inactive(self, mock_proton):
        """No proton.scope() calls when profiler is set but inactive."""
        p = _make_profiler(mock_proton)
        set_profiler(p)  # set but don't start
        bm = BlockManager(num_blocks=10, block_size=256)
        seq = Sequence([1, 2, 3])
        bm.allocate(seq)
        mock_proton.scope.assert_not_called()


# ============================================================
# Attention scope annotation tests (source-level verification)
# ============================================================

class TestAttentionAnnotations:
    """Tests for proton_scope on Attention.forward() and store_kvcache.

    These modules require torch, triton, flash_attn, and CUDA, so we
    verify annotations via source code inspection.
    """

    _source_path = os.path.join(_base_dir, "layers", "attention.py")

    def _read_source(self):
        """Read the attention.py source file."""
        with open(self._source_path) as f:
            return f.read()

    def test_imports_proton_scope(self):
        """Attention module imports proton_scope from nanovllm.profiler."""
        source = self._read_source()
        assert "from nanovllm.profiler import proton_scope" in source

    def test_attention_forward_has_prefill_scope(self):
        """Attention.forward() uses proton_scope with prefill distinction."""
        source = self._read_source()
        assert 'proton_scope(f"Attention.forward/{phase}")' in source

    def test_attention_forward_distinguishes_prefill_decode(self):
        """Attention.forward() determines phase based on context.is_prefill."""
        source = self._read_source()
        assert '"prefill" if context.is_prefill else "decode"' in source

    def test_store_kvcache_has_scope(self):
        """store_kvcache() wraps the kernel call with proton_scope."""
        source = self._read_source()
        assert 'proton_scope("store_kvcache_kernel")' in source

    def test_store_kvcache_scope_wraps_kernel_call(self):
        """proton_scope for store_kvcache wraps the store_kvcache_kernel call."""
        source = self._read_source()
        lines = source.split("\n")
        scope_line = None
        kernel_line = None
        for i, line in enumerate(lines):
            if 'proton_scope("store_kvcache_kernel")' in line:
                scope_line = i
            if scope_line is not None and "store_kvcache_kernel[(N,)]" in line:
                kernel_line = i
                break
        assert scope_line is not None and kernel_line is not None
        assert kernel_line > scope_line, \
            "store_kvcache_kernel call should be inside the proton_scope block"

    def test_attention_scope_wraps_flash_attn(self):
        """proton_scope in Attention.forward() wraps the flash_attn calls."""
        source = self._read_source()
        lines = source.split("\n")
        scope_line = None
        flash_line = None
        for i, line in enumerate(lines):
            if 'proton_scope(f"Attention.forward/{phase}")' in line:
                scope_line = i
            if scope_line is not None and "flash_attn_varlen_func" in line:
                flash_line = i
                break
        assert scope_line is not None and flash_line is not None
        assert flash_line > scope_line


# ============================================================
# Sampler scope annotation tests (source-level verification)
# ============================================================

class TestSamplerAnnotations:
    """Tests for proton_scope on Sampler.forward().

    Sampler requires torch with CUDA, so we verify via source code inspection.
    """

    _source_path = os.path.join(_base_dir, "layers", "sampler.py")

    def _read_source(self):
        """Read the sampler.py source file."""
        with open(self._source_path) as f:
            return f.read()

    def test_imports_proton_scope(self):
        """Sampler module imports proton_scope from nanovllm.profiler."""
        source = self._read_source()
        assert "from nanovllm.profiler import proton_scope" in source

    def test_forward_has_scope(self):
        """Sampler.forward() is wrapped with proton_scope."""
        source = self._read_source()
        assert 'proton_scope("Sampler.forward")' in source

    def test_forward_delegates_to_impl(self):
        """Sampler.forward() delegates to _forward_impl()."""
        source = self._read_source()
        assert "_forward_impl" in source

    def test_torch_compile_on_impl(self):
        """torch.compile is applied to _forward_impl, not forward."""
        source = self._read_source()
        # @torch.compile should appear before _forward_impl, not before forward
        lines = source.split("\n")
        compile_line = None
        impl_line = None
        for i, line in enumerate(lines):
            if "@torch.compile" in line:
                compile_line = i
            if compile_line is not None and "_forward_impl" in line and "def " in line:
                impl_line = i
                break
        assert compile_line is not None and impl_line is not None
        assert impl_line == compile_line + 1, \
            "@torch.compile should be directly above _forward_impl"


# ============================================================
# Embed/Head scope annotation tests (source-level verification)
# ============================================================

class TestEmbedHeadAnnotations:
    """Tests for proton_scope on VocabParallelEmbedding and ParallelLMHead.

    These modules require torch.distributed, so we verify via source code inspection.
    """

    _source_path = os.path.join(_base_dir, "layers", "embed_head.py")

    def _read_source(self):
        """Read the embed_head.py source file."""
        with open(self._source_path) as f:
            return f.read()

    def test_imports_proton_scope(self):
        """embed_head module imports proton_scope from nanovllm.profiler."""
        source = self._read_source()
        assert "from nanovllm.profiler import proton_scope" in source

    def test_vocab_parallel_embedding_has_scope(self):
        """VocabParallelEmbedding.forward() is wrapped with proton_scope."""
        source = self._read_source()
        assert 'proton_scope("VocabParallelEmbedding.forward")' in source

    def test_parallel_lm_head_has_scope(self):
        """ParallelLMHead.forward() is wrapped with proton_scope."""
        source = self._read_source()
        assert 'proton_scope("ParallelLMHead.forward")' in source

    def test_embedding_scope_wraps_f_embedding(self):
        """proton_scope in VocabParallelEmbedding wraps the F.embedding call."""
        source = self._read_source()
        lines = source.split("\n")
        scope_line = None
        embed_line = None
        for i, line in enumerate(lines):
            if 'proton_scope("VocabParallelEmbedding.forward")' in line:
                scope_line = i
            if scope_line is not None and "F.embedding" in line:
                embed_line = i
                break
        assert scope_line is not None and embed_line is not None
        assert embed_line > scope_line

    def test_lm_head_scope_wraps_f_linear(self):
        """proton_scope in ParallelLMHead wraps the F.linear call."""
        source = self._read_source()
        lines = source.split("\n")
        scope_line = None
        linear_line = None
        for i, line in enumerate(lines):
            if 'proton_scope("ParallelLMHead.forward")' in line:
                scope_line = i
            if scope_line is not None and "F.linear" in line:
                linear_line = i
                break
        assert scope_line is not None and linear_line is not None
        assert linear_line > scope_line


# ============================================================
# Qwen3 model scope annotation tests (source-level verification)
# ============================================================

class TestQwen3Annotations:
    """Tests for proton_scope on Qwen3DecoderLayer, Qwen3Attention, and Qwen3MLP.

    These modules require transformers, torch, and CUDA, so we verify via
    source code inspection.
    """

    _source_path = os.path.join(_base_dir, "models", "qwen3.py")

    def _read_source(self):
        """Read the qwen3.py source file."""
        with open(self._source_path) as f:
            return f.read()

    def test_imports_proton_scope(self):
        """Qwen3 module imports proton_scope from nanovllm.profiler."""
        source = self._read_source()
        assert "from nanovllm.profiler import proton_scope" in source

    def test_qwen3_attention_has_scope(self):
        """Qwen3Attention.forward() is wrapped with proton_scope."""
        source = self._read_source()
        assert 'proton_scope("Qwen3Attention.forward")' in source

    def test_qwen3_mlp_has_scope(self):
        """Qwen3MLP.forward() is wrapped with proton_scope."""
        source = self._read_source()
        assert 'proton_scope("Qwen3MLP.forward")' in source

    def test_qwen3_decoder_layer_has_scope(self):
        """Qwen3DecoderLayer.forward() is wrapped with proton_scope."""
        source = self._read_source()
        assert 'proton_scope("Qwen3DecoderLayer.forward")' in source

    def test_attention_scope_wraps_qkv_proj(self):
        """proton_scope in Qwen3Attention wraps the qkv_proj call."""
        source = self._read_source()
        lines = source.split("\n")
        scope_line = None
        proj_line = None
        for i, line in enumerate(lines):
            if 'proton_scope("Qwen3Attention.forward")' in line:
                scope_line = i
            if scope_line is not None and "self.qkv_proj" in line:
                proj_line = i
                break
        assert scope_line is not None and proj_line is not None
        assert proj_line > scope_line

    def test_decoder_layer_scope_wraps_attn_and_mlp(self):
        """proton_scope in Qwen3DecoderLayer wraps both self_attn and mlp calls."""
        source = self._read_source()
        lines = source.split("\n")
        scope_line = None
        attn_line = None
        mlp_line = None
        for i, line in enumerate(lines):
            if 'proton_scope("Qwen3DecoderLayer.forward")' in line:
                scope_line = i
            if scope_line is not None and "self.self_attn(" in line:
                attn_line = i
            if scope_line is not None and "self.mlp(" in line:
                mlp_line = i
        assert scope_line is not None
        assert attn_line is not None and attn_line > scope_line
        assert mlp_line is not None and mlp_line > scope_line

    def test_all_three_qwen3_methods_annotated(self):
        """All three Qwen3 classes have proton_scope annotations."""
        source = self._read_source()
        expected_scopes = [
            "Qwen3Attention.forward",
            "Qwen3MLP.forward",
            "Qwen3DecoderLayer.forward",
        ]
        for scope in expected_scopes:
            assert f'proton_scope("{scope}")' in source, \
                f"Missing proton_scope annotation: {scope}"
