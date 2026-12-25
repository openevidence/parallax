"""Tests for demand-driven tight-VRAM runner parking and lazy reload (v0.25.0)."""
from __future__ import annotations

import numpy as np
import torch

from parallax import engine as eng


def test_get_gpu_csr_parks_runner_only_when_vram_tight_and_retries(monkeypatch):
    """When build_block_seed_csr_cuda returns None or raises OOM due to resident encoder
    weights, get_gpu_csr calls models.park_runner() ONCE and retries on GPU; when VRAM
    already fits, park_runner() is NEVER called."""
    parked = [False]
    park_calls = [0]

    class _MockModels:
        def park_runner(self) -> bool:
            park_calls[0] += 1
            if not parked[0]:
                parked[0] = True
                return True
            return False

    class _MockBlock:
        total_aa = 1000
        is_legacy_v1 = False
        _csr_cpu = None
        _gpu_csr = None
        _gpu_csr_tried = False
        _gpu_csr_dev = None
        def get_gpu_dp(self, dev, *, models=None):
            return {"t_aa": None}

    monkeypatch.setattr(eng, "_HAS_CUDA_PREF", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda idx: (10 * 1024**3 if parked[0] else 5 * 1024**3, 12 * 1024**3))

    monkeypatch.setattr(eng, "build_block_seed_csr_cuda", lambda tg, bud, **kw: {"ok": True})
    b1 = _MockBlock(); m1 = _MockModels()
    out1 = eng.ParallaxBlock.get_gpu_csr(b1, "cuda:0", store={"t_aa": None}, models=m1)
    assert out1 == {"ok": True} and park_calls[0] == 0 and not parked[0]

    def _budget_csr(tg, bud, **kw):
        return {"ok": "after_budget_park"} if bud >= 6 * 1024**3 else None
    monkeypatch.setattr(eng, "build_block_seed_csr_cuda", _budget_csr)
    b2 = _MockBlock(); m2 = _MockModels()
    out2 = eng.ParallaxBlock.get_gpu_csr(b2, "cuda:0", store={"t_aa": None}, models=m2)
    assert out2 == {"ok": "after_budget_park"} and park_calls[0] == 1 and parked[0]

    parked[0] = False; park_calls[0] = 0
    def _oom_csr(tg, bud, **kw):
        if not parked[0]:
            raise torch.cuda.OutOfMemoryError("Simulated 12 GiB cap OOM")
        return {"ok": "after_oom_park"}
    monkeypatch.setattr(eng, "build_block_seed_csr_cuda", _oom_csr)
    b3 = _MockBlock(); m3 = _MockModels()
    out3 = eng.ParallaxBlock.get_gpu_csr(b3, "cuda:0", store={"t_aa": None}, models=m3)
    assert out3 == {"ok": "after_oom_park"} and park_calls[0] == 1 and parked[0]


def test_upload_store_parks_runner_on_tight_vram_or_oom(monkeypatch):
    """_upload_store parks runner on tight mem_get_info or OOM and retries cleanly."""
    parked = [False]
    park_calls = [0]

    class _MockModels:
        def park_runner(self) -> bool:
            park_calls[0] += 1
            if not parked[0]:
                parked[0] = True
                return True
            return False

    import parallax.dp as dpmod
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda idx: (8 * 1024**3 if parked[0] else 1 * 1024**3, 12 * 1024**3))
    monkeypatch.setattr(dpmod, "_get_cuda_l2_sm", lambda idx: (64 * 1024**2, 1))
    monkeypatch.setattr(eng._stream, "upload", lambda a, dev, bud: a)

    cols = {"t_aa": np.zeros(16, dtype=np.uint8)}
    out = eng.ParallaxBlock._upload_store("cuda:0", cols, models=_MockModels())
    assert out is not None and park_calls[0] == 1 and parked[0]


def test_park_runner_never_drops_non_reloadable_mock_runner():
    """ParallaxModels.park_runner() refuses to drop non-FastESM3DiRunner objects."""
    m = object.__new__(eng.ParallaxModels)
    m.runner = type("_Custom", (), {"_is_cuda": True})()
    assert m.park_runner() is False
    assert m.runner is not None


def test_selected_arrays_forwards_models_for_proactive_tight_vram_parking():
    """selected_arrays forwards models= to get_gpu_dp and _upload_store so proactive parking runs on 7-8 GiB GPUs."""
    from parallax._execution import selected_arrays

    seen = []
    class _FakeBlk:
        n_targets = 4
        _gpu_dp = None
        t_offsets = np.array([0, 3, 6, 9, 12], dtype=np.int64)
        t_aa = np.zeros(12, dtype=np.uint8)
        t_3di = np.zeros(12, dtype=np.uint8)
        t_rvq = np.zeros(12, dtype=np.uint16)
        t_bias = np.zeros(12, dtype=np.uint8)
        def _target_views(self): return {"t_offsets": self.t_offsets}
        def get_gpu_dp(self, dev, *, models=None):
            seen.append(("get_gpu_dp", models)); return {"ok": True}
        def _upload_store(self, dev, packed, *, models=None):
            seen.append(("_upload_store", models)); return {"ok": True}

    sentinel = object()
    selected_arrays(_FakeBlk(), torch.device("cpu"), None, models=sentinel)
    selected_arrays(_FakeBlk(), torch.device("cpu"), np.array([0, 2]), models=sentinel)
    assert seen == [("get_gpu_dp", sentinel), ("_upload_store", sentinel)]
