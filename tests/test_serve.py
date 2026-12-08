"""app/serve.py HTTP surface: Flask test client, no sockets or background thread."""
from __future__ import annotations

import io
import json

import numpy as np
import pytest
from PIL import Image

from app import serve


class _Cfg(dict):
    """Minimal Config stand-in: create_app only calls .get(dotted_key)."""


class FakeSession:
    def __init__(self, jpeg: bytes | None = b"\xff\xd8fake-jpeg") -> None:
        self.cfg = _Cfg(
            {
                "mode": "mock",
                "physics.solver": "stub_xpbd",
                "render.backend": "stub",
                "asset.geometry": "pattern",
                "keyframe.backend": "stub",
                "calibration.grad_backend": "fd",
                "serve.max_streams": 2,
            }
        )
        self.jpeg = jpeg
        self.swapped: list[np.ndarray] = []
        self.period = 1.0 / 30.0

    def status(self) -> dict:
        return {"ready": True, "frame_id": 7, "serve": {"swapping": False}}

    def frame_id(self) -> int:
        return 7

    def latest_jpeg(self) -> bytes | None:
        return self.jpeg

    def swap(self, image: np.ndarray) -> dict:
        self.swapped.append(np.asarray(image))
        return {
            "asset_id": "g_test",
            "version": 0,
            "g1_pass": True,
            "mesh": {"n_vertices": 624, "n_faces": 1248},
        }

    def active_backends(self) -> dict[str, str]:
        return {"physics": "FakePhysics", "geometry": "FakeGeometry"}

    def fallbacks(self) -> list[dict[str, str]]:
        return [{"component": "Warp", "error": "ImportError: no warp"}]


def _png(width: int = 64, height: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (30, 60, 90)).save(buf, format="PNG")
    return buf.getvalue()


def _bmp(width: int = 64, height: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (30, 60, 90)).save(buf, format="BMP")
    return buf.getvalue()


def _client(session: FakeSession):
    app = serve.create_app(session)
    app.config.update(TESTING=True)
    return app.test_client()


@pytest.fixture()
def client_and_session():
    session = FakeSession()
    return _client(session), session


def test_index_serves_the_single_page_shell(client_and_session):
    client, _ = client_and_session
    response = client.get("/")
    assert response.status_code == 200
    assert "实时布料试穿" in response.get_data(as_text=True)


def test_config_reports_configured_and_active_backends(client_and_session):
    client, _ = client_and_session
    payload = client.get("/api/config").get_json()
    assert payload["physics"] == "stub_xpbd"
    assert payload["active"]["physics"] == "FakePhysics"
    assert payload["dev_only"] is True


def test_status_is_the_session_payload(client_and_session):
    client, _ = client_and_session
    payload = client.get("/api/status").get_json()
    assert payload["ready"] is True
    assert payload["frame_id"] == 7


def test_doctor_reports_active_backends_and_fallback_reasons(client_and_session):
    client, _ = client_and_session
    payload = client.get("/api/doctor").get_json()
    assert payload["selected"]["active"]["physics"] == "FakePhysics"
    assert payload["selected"]["fallbacks"] == [
        {"component": "Warp", "error": "ImportError: no warp"}
    ]


def test_frame_jpeg_and_503_before_the_first_frame():
    session = FakeSession()
    assert _client(session).get("/api/frame.jpg").status_code == 200

    empty = FakeSession(jpeg=None)
    assert _client(empty).get("/api/frame.jpg").status_code == 503


def test_upload_without_a_part_is_400(client_and_session):
    client, _ = client_and_session
    response = client.post("/api/garment", data={}, content_type="multipart/form-data")
    assert response.status_code == 400


def test_upload_rejects_non_image_content_type(client_and_session):
    client, _ = client_and_session
    response = client.post(
        "/api/garment",
        data={"image": (io.BytesIO(b"not-an-image"), "note.txt", "text/plain")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 415


def test_upload_rejects_unsupported_decoded_format(client_and_session):
    client, _ = client_and_session
    response = client.post(
        "/api/garment",
        data={"image": (io.BytesIO(_bmp()), "g.bmp", "image/bmp")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 415


def test_upload_rejects_tiny_images(client_and_session):
    client, _ = client_and_session
    response = client.post(
        "/api/garment",
        data={"image": (io.BytesIO(_png(16, 16)), "g.png", "image/png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400


def test_upload_rejects_images_over_the_pixel_budget(client_and_session, monkeypatch):
    client, _ = client_and_session
    monkeypatch.setattr(serve, "MAX_UPLOAD_PIXELS", 100)
    response = client.post(
        "/api/garment",
        data={"image": (io.BytesIO(_png(64, 64)), "g.png", "image/png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 413


def test_upload_rebuilds_the_asset_and_returns_its_summary(client_and_session):
    client, session = client_and_session
    response = client.post(
        "/api/garment",
        data={"image": (io.BytesIO(_png(64, 64)), "g.png", "image/png")},
        content_type="multipart/form-data",
    )
    payload = response.get_json()
    assert response.status_code == 200
    assert payload["ok"] is True
    assert payload["asset"]["asset_id"] == "g_test"
    assert len(session.swapped) == 1
    assert session.swapped[0].shape == (64, 64, 3)


def test_parse_args_matches_main_defaults_and_accepts_backend_flags():
    args = serve.parse_args([])
    # None, not "mock": configs/real.yaml must not be silently overridden.
    assert args.mode is None
    args = serve.parse_args(
        [
            "--mode", "real",
            "--keyframe-backend", "fashn",
            "--grad-backend", "warp",
            "--self-collision",
            "--allow-remote",
        ]
    )
    assert args.mode == "real"
    assert args.keyframe_backend == "fashn"
    assert args.grad_backend == "warp"
    assert args.self_collision is True
    assert args.allow_remote is True


def test_stream_concurrency_cap_releases_slots_on_disconnect():
    session = FakeSession()
    client = _client(session)
    first = client.get("/stream", buffered=False)
    second = client.get("/stream", buffered=False)
    assert first.status_code == 200
    assert second.status_code == 200
    assert client.get("/stream", buffered=False).status_code == 503

    # Start both generators, then close them: the WSGI iterator's close runs
    # gen().finally and returns both slots to the semaphore.
    next(iter(first.response))
    next(iter(second.response))
    first.close()
    second.close()
    assert client.get("/stream", buffered=False).status_code == 200


def test_loopback_detection_accepts_loopback_and_rejects_lan_binds():
    assert serve._is_loopback("127.0.0.1")
    assert serve._is_loopback("::1")
    assert serve._is_loopback("localhost")
    assert not serve._is_loopback("0.0.0.0")
    assert not serve._is_loopback("192.168.1.10")


def test_default_config_declares_serve_limits():
    from tryon.config import load_config

    cfg = load_config("mock", "rtx4090")
    assert int(cfg.get("serve.max_streams")) >= 1
    assert str(cfg.get("serve.log_path")).endswith("serve.jsonl")


@pytest.mark.parametrize("flags", [[], ["--allow-remote"], ["--serve-token", "test-token"]])
def test_remote_start_requires_opt_in_and_token(monkeypatch, flags):
    monkeypatch.delenv("TRYON_SERVE_TOKEN", raising=False)

    def unexpected_build(*args, **kwargs):
        pytest.fail("startup must reject the bind before building the runner")

    monkeypatch.setattr(serve, "build_app", unexpected_build)
    assert serve.main(["--host", "0.0.0.0", *flags]) == 2


def test_remote_start_authenticates_ui_upload_diagnostics_and_stream(monkeypatch):
    from flask import Flask

    monkeypatch.setenv("TRYON_SERVE_TOKEN", "test-token")
    session = FakeSession()
    events = []
    session.start = lambda: events.append("start")
    session.stop = lambda: events.append("stop")

    def build(args, *, token):
        return serve.create_app(session, host=args.host, token=token), session

    def run(app, *, host, **kwargs):
        assert host == "0.0.0.0"
        client = app.test_client()
        for path in ("/", "/api/config", "/api/doctor", "/stream"):
            assert client.get(path).status_code == 401
        assert client.post("/api/garment").status_code == 401
        assert client.get("/healthz").status_code == 204
        assert client.get("/api/config", auth=("tryon", "wrong")).status_code == 401
        response = client.get("/api/config", auth=("tryon", "test-token"))
        assert response.status_code == 200
        assert response.get_json()["dev_only"] is False
        assert client.get("/", auth=("tryon", "test-token")).status_code == 200

    monkeypatch.setattr(serve, "build_app", build)
    monkeypatch.setattr(Flask, "run", run)
    assert serve.main(["--host", "0.0.0.0", "--allow-remote"]) == 0
    assert events == ["start", "stop"]


def test_doctor_cache_ignores_stdout_and_reports_live_selection(client_and_session, monkeypatch, capsys):
    from app import cli

    client, session = client_and_session
    lookups = []
    original = cli.find_spec

    def noisy_find_spec(module):
        print("unrelated stdout")
        lookups.append(module)
        return original(module)

    cli._dependency_probes.cache_clear()
    monkeypatch.setattr(cli, "find_spec", noisy_find_spec)
    try:
        first = client.get("/api/doctor").get_json()
        session.cfg["physics.solver"] = "warp"
        second = client.get("/api/doctor").get_json()
        assert len(lookups) == len(set(lookups)) == 6
        assert "unrelated stdout" in capsys.readouterr().out
        assert first["capabilities"] == second["capabilities"]
        assert "smplx" not in second["capabilities"]["pipeline_B_perception"]
        assert second["selected"]["physics"] == "warp"
        assert second["selected"]["active"] == session.active_backends()
        assert second["selected"]["fallbacks"] == session.fallbacks()
        assert cli.main(["doctor", "--mode", "mock"]) == 0
        cli_report = json.loads(capsys.readouterr().out)
        assert cli_report["capabilities"] == first["capabilities"]
        assert cli_report["selected"]["mode"] == first["selected"]["mode"]
    finally:
        cli._dependency_probes.cache_clear()
