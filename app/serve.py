"""Web product shell: live try-on stream + status API + garment swap.

IMPL: app/serve.py

This is the product form described in PRODUCT.md: a browser-first surface that
serves the running 30 fps loop as an MJPEG stream, exposes machine-readable
status, and lets a user try another garment without restarting.

Security boundary: the default loopback preview allows anonymous access.
Non-loopback binds require explicit opt-in and HTTP Basic authentication.
Deploy with TLS and access controls at a reverse proxy (see docker/DEPLOYMENT.md).

Why a web shell first: it needs no app-store review, runs on the same machine
that owns the GPU, and can be embedded in a merchant's product page as an
<iframe>. A native app / mini-program would only re-wrap the same endpoints.

Run:
    python -m app.serve --port 8000
    python -m app.serve --physics-solver warp --render-backend opencv

Endpoints:
    GET  /                 -> single-page UI
    GET  /stream           -> multipart/x-mixed-replace MJPEG
    GET  /api/status       -> JSON status (framing / material / physics / timing)
    GET  /api/frame.jpg    -> one JPEG (screenshot / fallback)
    POST /api/garment      -> multipart image upload, rebuilds pipeline A
    GET  /api/doctor       -> capability report (same data as `cli doctor`)
"""
from __future__ import annotations

import argparse
import io
import ipaddress
import os
import secrets
import sys
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Protocol

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tryon.logging import log_event, setup_logging  # noqa: E402

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
# Decoded pixel budget: a 12 MB JPEG can still expand to hundreds of MB in RAM.
# 24 MP is above any phone/DSLR garment photo used for texture capture.
MAX_UPLOAD_PIXELS = 24_000_000

class SimulationSession(Protocol):
    """Runner contract used by the web producer and its readers."""

    frame_id: int
    display: Any
    components: dict[str, Any]

    def step(self) -> None: ...
    def status_payload(self) -> dict[str, Any]: ...
    def prepare_garment(self, image: np.ndarray) -> Any: ...
    def apply_garment(self, prepared: Any) -> dict[str, Any]: ...


class LiveSession:
    """Single producer thread advancing the runner; readers get the last frame."""

    def __init__(
        self,
        cfg,
        garment_image: np.ndarray,
        target_fps: float = 30.0,
        runner: SimulationSession | None = None,
    ) -> None:
        self.cfg = cfg
        if runner is None:
            from app.main import MockRunner

            runner = MockRunner(
                cfg,
                garment_image=garment_image,
                log_path=Path(cfg.get("serve.log_path", REPO_ROOT / "var/logs/serve.jsonl")),
                headless=True,
                enable_keyframes=True,
                enable_calibration=True,
            )
        self.runner = runner
        self.period = 1.0 / max(target_fps, 1.0)
        self._lock = threading.RLock()
        self._jpeg_lock = threading.Lock()
        self._swap_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="tryon-live", daemon=True)
        self.frames = 0
        self._jpeg: bytes | None = None
        self._jpeg_id = -1
        self.swapping = False
        self.last_error: str | None = None
        self.last_error_at: float | None = None

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            log_event("E_SERVE_STOP", "producer thread did not stop within 2s")

    def _record_error(self, where: str, exc: BaseException) -> None:
        self.last_error = f"{where}: {type(exc).__name__}: {exc}"
        self.last_error_at = time.time()

    def _loop(self) -> None:
        setup_logging()
        next_t = time.perf_counter()
        while not self._stop.is_set():
            try:
                with self._lock:
                    self.runner.step()
                    self.frames += 1
            except Exception as exc:  # noqa: BLE001 - keep the stream alive
                # A silent sleep made "stuck" indistinguishable from "degraded".
                self._record_error("loop", exc)
                log_event("E_SERVE_LOOP", f"{type(exc).__name__}: {exc}")
                time.sleep(0.05)
                # Do not count the failed iteration against the schedule.
                next_t = time.perf_counter()
                continue
            next_t += self.period
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.perf_counter()

    # -- readers ---------------------------------------------------------
    def latest_jpeg(self) -> bytes | None:
        # Snapshot under the runner lock, but encode outside it: JPEG encoding
        # is the slowest reader path and used to stall the physics thread.
        with self._lock:
            frame_id = self.runner.frame_id
            image = getattr(self.runner.display, "last_image", None)
        if image is None:
            return None
        # Display frames are freshly allocated each iteration, so the copy can
        # happen outside the runner lock (it was the remaining 1080p stall).
        image = np.array(image, copy=True)
        with self._jpeg_lock:
            if self._jpeg is not None and frame_id <= self._jpeg_id:
                return self._jpeg
            self._jpeg = _encode_jpeg(image)
            self._jpeg_id = frame_id
            return self._jpeg

    def status(self) -> dict[str, Any]:
        with self._lock:
            payload = self.runner.status_payload()
            payload["serve"] = {
                "frames": self.frames,
                "swapping": self.swapping,
                "last_error": self.last_error,
                "last_error_at": self.last_error_at,
            }
            return payload

    def frame_id(self) -> int:
        with self._lock:
            return int(self.runner.frame_id)

    def active_backends(self) -> dict[str, str]:
        """Class names actually instantiated (stub fallbacks included)."""
        from tryon.factory import active_backends

        with self._lock:
            return active_backends(self.runner.components)

    def fallbacks(self) -> list[dict[str, str]]:
        """Backends that failed to construct, with the reason they were stubbed."""
        with self._lock:
            return [dict(item) for item in self.runner.components.get("_fallbacks", [])]

    def swap(self, image: np.ndarray) -> dict[str, Any]:
        """Rebuild pipeline A off the physics thread, then install under lock.

        The producer keeps stepping the old asset while the new one is built;
        only the install (physics reset) is serialized, so the stream never
        freezes for the duration of segmentation/geometry/repair.
        """
        with self._swap_lock:
            with self._lock:
                self.swapping = True
                self.last_error = None
            try:
                prepared = self.runner.prepare_garment(image)
                with self._lock:
                    result = self.runner.apply_garment(prepared)
                # Force the next reader to encode the new garment.
                with self._jpeg_lock:
                    self._jpeg = None
                    self._jpeg_id = -1
                return result
            except Exception as exc:
                self._record_error("swap", exc)
                raise
            finally:
                with self._lock:
                    self.swapping = False


def _encode_jpeg(image: np.ndarray) -> bytes:
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    try:
        import cv2

        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            return buf.tobytes()
    except Exception:
        pass
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(arr).save(out, format="JPEG", quality=82)
    return out.getvalue()


def create_app(session: LiveSession, *, host: str = "127.0.0.1", token: str | None = None):
    from flask import Flask, Response, jsonify, request, send_from_directory

    loopback = _is_loopback(host)
    if not loopback and not token:
        raise ValueError("non-loopback serving requires a token")
    app = Flask(__name__)

    @app.before_request
    def authenticate():
        if not token or request.endpoint == "health":
            return None
        auth = request.authorization
        if (auth and auth.type == "basic" and auth.username == "tryon"
                and secrets.compare_digest((auth.password or "").encode("utf-8"), token.encode("utf-8"))):
            return None
        return Response(status=401, headers={"WWW-Authenticate": 'Basic realm="tryon", charset="UTF-8"'})

    @app.get("/healthz")
    def health():
        return Response(status=204)

    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    max_streams = max(1, int(session.cfg.get("serve.max_streams")))
    stream_slots = threading.BoundedSemaphore(max_streams)

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/config")
    def api_config():
        return jsonify(
            {
                "mode": session.cfg.get("mode"),
                "physics": session.cfg.get("physics.solver"),
                "render": session.cfg.get("render.backend"),
                "geometry": session.cfg.get("asset.geometry"),
                "keyframe": session.cfg.get("keyframe.backend"),
                # Configured values above can fall back to stubs at construction
                # time; this is what the running session actually uses.
                "active": session.active_backends(),
                "dev_only": loopback or not token,
            }
        )

    @app.get("/api/status")
    def api_status():
        return jsonify(session.status())

    @app.get("/api/frame.jpg")
    def api_frame():
        blob = session.latest_jpeg()
        if blob is None:
            return Response(status=503)
        return Response(blob, mimetype="image/jpeg")

    @app.get("/stream")
    def stream():
        if not stream_slots.acquire(blocking=False):
            return Response(
                "too many concurrent streams", status=503, mimetype="text/plain"
            )

        def gen():
            period = float(getattr(session, "period", 1.0 / 30.0))
            last_frame = -1
            try:
                while True:
                    frame_id = session.frame_id()
                    if frame_id != last_frame:
                        blob = session.latest_jpeg()
                        if blob is not None:
                            yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(
                                len(blob)
                            ).encode() + b"\r\n\r\n" + blob + b"\r\n"
                            last_frame = frame_id
                    time.sleep(period)
            finally:
                release_slot()

        released = False

        def release_slot():
            nonlocal released
            if not released:
                released = True
                stream_slots.release()

        try:
            response = Response(
                gen(), mimetype="multipart/x-mixed-replace; boundary=frame"
            )
        except Exception:
            release_slot()
            raise
        # If the client disconnects before the generator is first iterated,
        # Werkzeug may never call gen()/its finally; finalize the Response too.
        weakref.finalize(response, release_slot)
        return response

    @app.post("/api/garment")
    def api_garment():
        from PIL import Image

        f = request.files.get("image")
        if f is None:
            return jsonify({"ok": False, "error": "no image part"}), 400
        mime = str(f.mimetype or "")
        # Browsers occasionally send octet-stream for a valid image; the real
        # gate is the decoded Pillow format below.
        if mime and not mime.startswith("image/") and mime != "application/octet-stream":
            return jsonify({"ok": False, "error": f"unsupported content type: {mime}"}), 415
        try:
            pil = Image.open(f.stream)
            if str(pil.format or "").upper() not in {"PNG", "JPEG", "WEBP"}:
                return jsonify(
                    {"ok": False, "error": f"unsupported image format: {pil.format}"}
                ), 415
            width, height = pil.size
            if width * height > MAX_UPLOAD_PIXELS:
                return jsonify(
                    {
                        "ok": False,
                        "error": f"image too large: {width}x{height} "
                                 f"(limit {MAX_UPLOAD_PIXELS} pixels)",
                    }
                ), 413
            img = np.asarray(pil.convert("RGB"), dtype=np.uint8)
        except Image.DecompressionBombError:
            return jsonify({"ok": False, "error": "image exceeds the pixel limit"}), 413
        except Exception as exc:  # noqa: BLE001 - user input boundary
            return jsonify({"ok": False, "error": f"decode failed: {exc}"}), 400
        if img.shape[0] < 32 or img.shape[1] < 32:
            return jsonify({"ok": False, "error": "image smaller than 32px"}), 400
        try:
            result = session.swap(img)
        except Exception as exc:  # noqa: BLE001 - pipeline A may reject the image
            code = getattr(exc, "code", type(exc).__name__)
            return jsonify({"ok": False, "error": str(exc), "code": code}), 422
        return jsonify({"ok": True, "asset": result})

    @app.get("/api/doctor")
    def api_doctor():
        from app.cli import doctor_payload

        return jsonify(doctor_payload(
            session.cfg, active=session.active_backends(), fallbacks=session.fallbacks()
        ))

    @app.get("/assets/samples/<path:name>")
    def assets(name):
        return send_from_directory(REPO_ROOT / "assets" / "samples", name)

    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Web product shell for the try-on loop")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--allow-remote",
        action="store_true",
        help="allow a non-loopback bind with authentication",
    )
    p.add_argument("--serve-token", help="HTTP Basic password; prefer TRYON_SERVE_TOKEN in the environment")
    # None (not "mock") so configs/real.yaml and configs/hybrid.yaml are not
    # silently overridden; this mirrors app.main.parse_args.
    p.add_argument("--mode", default=None, choices=["mock", "real", "hybrid"])
    p.add_argument("--hardware", default=None)
    p.add_argument("--config-dir", default=None)
    p.add_argument("--garment", default=str(REPO_ROOT / "assets" / "samples" / "garment.png"))
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=540)
    p.add_argument("--physics-solver", default=None,
                   choices=["stub_xpbd", "warp", "newton_vbd", "diffcloth"])
    p.add_argument("--render-backend", default=None, choices=["stub", "opencv", "3dgs", "gaussian"])
    p.add_argument("--geometry", default=None,
                   choices=["stub", "silhouette", "pattern", "sewformer", "instantmesh", "garmentrec"])
    p.add_argument("--keyframe-backend", default=None,
                   choices=["stub", "fashn", "fashn_vton_1_5", "catvton", "leffa", "omnitry"],
                   help="generation backend; requires --mode real|hybrid to take effect")
    p.add_argument("--grad-backend", default=None, choices=["fd", "warp"])
    p.add_argument("--self-collision", action="store_true",
                   help="enable vertex-level self-collision in the Warp solver")
    p.add_argument("--mesh-resolution", nargs=2, type=int, default=None, metavar=("AROUND", "HEIGHT"))
    return p.parse_args(argv)


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    token = args.serve_token if args.serve_token is not None else os.environ.get("TRYON_SERVE_TOKEN")
    if not _is_loopback(args.host) and (not args.allow_remote or not token):
        print(
            "[serve] non-loopback binds require --allow-remote and "
            "--serve-token or TRYON_SERVE_TOKEN",
            file=sys.stderr,
        )
        return 2
    if not _is_loopback(args.host):
        print("[serve] Use a TLS reverse proxy for remote access.", file=sys.stderr)

    app, session = build_app(args, token=token)
    cfg = session.cfg
    print(f"[serve] http://{args.host}:{args.port}  ({cfg.get('physics.solver')} · "
          f"{cfg.get('render.backend')} · {cfg.get('asset.geometry')})")
    session.start()
    try:
        app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    finally:
        session.stop()
    return 0


def build_app(args: argparse.Namespace, *, token: str | None):
    from app.main import load_garment_image
    from tryon.config import load_config

    cfg = load_config(args.mode, args.hardware, config_dir=args.config_dir)
    cfg.set("camera.width", int(args.width))
    cfg.set("camera.height", int(args.height))
    if args.physics_solver:
        cfg.set("physics.solver", args.physics_solver)
    if args.render_backend:
        cfg.set("render.backend", args.render_backend)
    if args.geometry:
        cfg.set("asset.geometry", args.geometry)
    if args.keyframe_backend:
        cfg.set("keyframe.backend", args.keyframe_backend)
    if args.grad_backend:
        cfg.set("calibration.grad_backend", args.grad_backend)
    if args.self_collision:
        cfg.set("physics.self_collision", True)
    if args.mesh_resolution:
        cfg.set("asset.mesh_resolution", [int(args.mesh_resolution[0]), int(args.mesh_resolution[1])])

    garment = load_garment_image(args.garment, cfg)
    session = LiveSession(cfg, garment, target_fps=float(args.fps))
    return create_app(session, host=args.host, token=token), session


def create_wsgi_app():
    """Factory for the single-worker Gunicorn example."""
    token = os.environ.get("TRYON_SERVE_TOKEN")
    if not token:
        raise RuntimeError("WSGI serving requires TRYON_SERVE_TOKEN")
    args = parse_args([])
    app, session = build_app(args, token=token)
    app.extensions["tryon_session"] = session
    return app


if __name__ == "__main__":
    raise SystemExit(main())
