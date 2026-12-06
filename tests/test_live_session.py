"""LiveSession threading and async-swap tests.

Threading cases use FakeRunner (no pipeline A); one integration case drives the
real MockRunner prepare/apply split with the sample garment.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from app import serve


class _Cfg(dict):
    pass


class _Display:
    def __init__(self) -> None:
        self.last_image = np.zeros((8, 8, 3), dtype=np.uint8)


class FakeRunner:
    """Minimal MockRunner surface used by LiveSession."""

    def __init__(self) -> None:
        self.frame_id = 0
        self.display = _Display()
        self.components: dict = {}
        self.prepared = 0
        self.applied = 0
        self.asset_version = 0
        self.prepare_started = threading.Event()
        self.release_prepare = threading.Event()

    def step(self) -> None:
        time.sleep(0.001)
        self.frame_id += 1
        self.display.last_image = np.full(
            (8, 8, 3), self.frame_id % 255, dtype=np.uint8
        )

    def status_payload(self) -> dict:
        return {
            "ready": True,
            "frame_id": self.frame_id,
            "asset": {"id": "fake", "version": self.asset_version},
        }

    def prepare_garment(self, image: np.ndarray):
        self.prepare_started.set()
        self.release_prepare.wait(timeout=2.0)
        self.prepared += 1
        return (image,)

    def apply_garment(self, prepared) -> dict:
        self.applied += 1
        self.asset_version += 1
        return {"asset_id": "fake", "version": self.asset_version}

    def swap_garment(self, image: np.ndarray) -> dict:  # fallback path
        self.applied += 1
        self.asset_version += 1
        return {"asset_id": "fake", "version": self.asset_version}


def _session(runner: FakeRunner) -> serve.LiveSession:
    session = serve.LiveSession(
        _Cfg(),
        np.zeros((8, 8, 3), dtype=np.uint8),
        target_fps=200.0,
        runner=runner,
    )
    return session


def _wait_for(predicate, timeout: float = 2.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def test_producer_advances_and_status_has_serve_block():
    runner = FakeRunner()
    session = _session(runner)
    session.start()
    try:
        assert _wait_for(lambda: session.frames >= 3)
        payload = session.status()
        assert payload["serve"]["frames"] >= 3
        assert payload["serve"]["swapping"] is False
    finally:
        session.stop()


def test_swap_builds_off_thread_and_installs_under_lock():
    runner = FakeRunner()
    session = _session(runner)
    session.start()
    try:
        assert _wait_for(lambda: session.frames >= 2)
        thread = threading.Thread(target=session.swap, args=(np.ones((4, 4, 3)),))
        thread.start()
        assert runner.prepare_started.wait(timeout=1.0)
        assert session.swapping is True
        frames_before = session.frames
        time.sleep(0.05)
        # The producer keeps stepping the old asset while pipeline A builds.
        assert session.frames > frames_before
        runner.release_prepare.set()
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert runner.prepared == 1
        assert runner.applied == 1
        assert session.swapping is False
    finally:
        runner.release_prepare.set()
        session.stop()


def test_latest_jpeg_is_cached_by_frame_id(monkeypatch):
    runner = FakeRunner()
    session = _session(runner)
    calls = {"n": 0}

    def fake_encode(_image):
        calls["n"] += 1
        return b"jpeg"

    monkeypatch.setattr(serve, "_encode_jpeg", fake_encode)
    assert session.latest_jpeg() == b"jpeg"
    assert session.latest_jpeg() == b"jpeg"
    assert calls["n"] == 1
    runner.frame_id = 1
    assert session.latest_jpeg() == b"jpeg"
    assert calls["n"] == 2


def test_swap_failure_records_error_and_clears_busy():
    class FailingRunner(FakeRunner):
        def prepare_garment(self, image):
            raise RuntimeError("pipeline A rejected")

    session = _session(FailingRunner())
    with pytest.raises(RuntimeError):
        session.swap(np.zeros((4, 4, 3), dtype=np.uint8))
    assert session.swapping is False
    assert "swap:" in (session.last_error or "")


def test_mock_runner_prepare_is_pure_and_apply_installs_new_state(
    mock_cfg, garment_image, tmp_path
):
    from app.main import MockRunner

    runner = MockRunner(
        mock_cfg,
        garment_image=garment_image,
        log_path=tmp_path / "run.jsonl",
        headless=True,
        enable_keyframes=False,
        enable_calibration=False,
    )
    runner.step()
    old_asset = runner.asset
    prepared = runner.prepare_garment(garment_image)
    # prepare_garment must not touch the running asset.
    assert runner.asset is old_asset
    assert 3 <= len(prepared) <= 4

    summary = runner.apply_garment(prepared)
    assert runner.asset is not old_asset
    assert summary["asset_id"] == runner.asset.asset_id
    assert runner.components["PhysicsSolver"] is runner.physics
    if len(prepared) == 4 and prepared[3] is not None:
        # A backend with lock-free preparation installed its prebuilt solver.
        assert runner.physics is prepared[3][0]
