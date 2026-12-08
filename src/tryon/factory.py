"""Factory: ``build(cfg) -> dict[str, object]`` keyed by Protocol name.

IMPL: src/tryon/factory.py
Mock mode uses stubs. Real mode probes optional dependencies; missing ones
fall back to the stub with ``E_ADAPTER_FALLBACK`` (SPEC §8).
"""
from __future__ import annotations

from typing import Any

from .config import Config
from .asset.asset_builder import AssetBuilder
from .asset.drape import DrapeAligner
from .asset.material_prior import MaterialPrior
from .asset.mesh_repair import MeshRepairer
from .asset.registry import AssetRegistry
from .asset.segment import Segmenter
from .asset.geometry import GeometryEstimator, SilhouetteGeometryEstimator
from .asset.stubs import StubGeometryEstimator, StubSegmenter
from .calibration.collector import TrajectoryCollector
from .calibration.gates import CalibrationGate
from .calibration.identifier import SystemIdentifier
from .display import Compositor, HeadlessDisplay, HUD, WindowDisplay
from .keyframe.trigger import KeyframeTrigger
from .keyframe.tryon import FashnTryOn, StubKeyframeTryOn
from .logging import log_event
from .perception.body import BodyTracker, MediaPipeBodyTracker
from .perception.camera import RealCamera
from .perception.contact import ContactExtractor
from .perception.framing import FramingGate
from .perception.hands import HandTracker, MediaPipeHandTracker
from .perception.stubs import StubBodyTracker, StubCamera, StubHandTracker
from .physics.solver import DiffClothSolver, PhysicsSolver
from .physics.warp_solver import WarpSolver
from .policy.license_gate import LicenseGate
from .render.cv2_render import OpenCVMeshRenderer
from .render.gaussian import GaussianSplatRenderer
from .render.mesh_render import PILMeshRenderer


_FALLBACKS: list[dict[str, str]] = []


def _try(primary, stub, label: str, *args, **kwargs):
    """Instantiate an optional backend, falling back to the stub on failure.

    A missing dependency raises ImportError, but backends also fail for
    runtime reasons: no CUDA device or a driver mismatch for Warp, a stripped
    OpenCV build, MediaPipe's legacy Solutions API disappearing, or a bad
    credential. Catching only ImportError/NotImplementedError turned those
    into hard crashes mid-initialisation (SPEC §8 wants E_ADAPTER_FALLBACK).
    Any exception during construction is therefore treated as "backend
    unavailable", logged with its type, recorded for status reporting, and
    the stub is used instead.
    """
    try:
        return primary(*args, **kwargs)
    except NotImplementedError as exc:
        _record_fallback(label, exc)
    except Exception as exc:  # noqa: BLE001 - adapter boundary, by design
        _record_fallback(label, exc)
    return stub(*args, **kwargs)


def _record_fallback(label: str, exc: BaseException) -> None:
    detail = f"{type(exc).__name__}: {exc}"
    log_event("E_ADAPTER_FALLBACK", f"{label}: {detail}")
    _FALLBACKS.append({"component": label, "error": detail})


_BACKEND_COMPONENTS = {
    "physics": "PhysicsSolver",
    "render": "Renderer",
    "geometry": "GeometryEstimator",
    "body": "BodyTracker",
    "hand": "HandTracker",
    "segmenter": "Segmenter",
    "camera": "Camera",
    "display": "Display",
    "keyframe": "KeyframeTryOn",
}


def active_backends(components: dict[str, Any]) -> dict[str, str]:
    """Class names actually instantiated (including stubs after fallback)."""
    return {
        name: type(components[key]).__name__
        for name, key in _BACKEND_COMPONENTS.items()
        if key in components
    }


def _newton_solver(cfg: Config):
    from .physics.newton_solver import NewtonVBDSolver

    return NewtonVBDSolver(cfg)


def _select_backends(cfg: Config, real: bool) -> dict[str, Any]:
    # Keep optional imports behind their constructors. Each row describes the
    # config key, default choice, fallback, and eligible primaries.
    from .asset.pattern import PatternGeometryEstimator

    geometry = {"pattern": PatternGeometryEstimator, "silhouette": SilhouetteGeometryEstimator}
    physics = {"warp": WarpSolver, "newton_vbd": _newton_solver, "newton": _newton_solver}
    render = {"opencv": OpenCVMeshRenderer}
    if real:
        physics["diffcloth"] = DiffClothSolver
        render.update({"3dgs": GaussianSplatRenderer, "gaussian": GaussianSplatRenderer})
    choices = {
        "Segmenter": (None, None, StubSegmenter, {}, Segmenter if real else None),
        "GeometryEstimator": (
            "asset.geometry", "stub", StubGeometryEstimator,
            {} if real else geometry, GeometryEstimator if real else None,
        ),
        "Camera": (None, None, StubCamera, {}, RealCamera if real else None),
        "HandTracker": (
            "perception.hand_backend", "mediapipe", StubHandTracker,
            {"mediapipe": MediaPipeHandTracker} if real else {}, HandTracker if real else None,
        ),
        "BodyTracker": (
            "perception.body_backend", "mediapipe", StubBodyTracker,
            {"mediapipe": MediaPipeBodyTracker} if real else {}, BodyTracker if real else None,
        ),
        "PhysicsSolver": ("physics.solver", "stub_xpbd", PhysicsSolver, physics, None),
        "Renderer": ("render.backend", "stub", PILMeshRenderer, render, None),
        "KeyframeTryOn": (
            "keyframe.backend", "stub", StubKeyframeTryOn,
            {"fashn": FashnTryOn, "fashn_vton_1_5": FashnTryOn} if real else {}, None,
        ),
    }
    selected = {}
    for label, (key, default, stub, options, primary) in choices.items():
        if key is not None:
            primary = options.get(str(cfg.get(key, default)), primary)
        selected[label] = _try(primary, stub, label, cfg) if primary else stub(cfg)
    return selected


def build(cfg: Config) -> dict[str, Any]:
    _FALLBACKS.clear()
    mode = str(cfg.get("mode", "mock"))
    gate = LicenseGate(cfg)
    gate.assert_startup_allowed(cfg)
    selected = _select_backends(cfg, mode in {"real", "hybrid"})
    segmenter = selected["Segmenter"]
    geometry = selected["GeometryEstimator"]

    repairer = MeshRepairer(cfg)
    drape = DrapeAligner(cfg)
    prior = MaterialPrior(cfg)
    registry = AssetRegistry(cfg)
    asset_builder = AssetBuilder(cfg, segmenter, geometry, repairer, drape, prior, registry)

    camera = selected["Camera"]
    body_tracker = selected["BodyTracker"]
    hand_tracker = selected["HandTracker"]
    framing = FramingGate(cfg)
    contact = ContactExtractor(cfg)
    # A real webcam paired with synthetic trackers is a silent mismatch: the
    # scripted skeleton would be projected onto real footage. Surface it.
    if isinstance(camera, RealCamera) and isinstance(body_tracker, StubBodyTracker):
        log_event(
            "E_ADAPTER_FALLBACK",
            "camera is real but BodyTracker is a stub: install the perception "
            "extra (Python 3.10-3.12) for meaningful framing/physics",
        )
        _FALLBACKS.append(
            {
                "component": "BodyTracker",
                "error": "camera is real but BodyTracker is a stub",
            }
        )

    trigger = KeyframeTrigger(cfg)
    compositor = Compositor(cfg)
    hud = HUD(cfg)
    display = WindowDisplay(cfg) if mode == "real" else HeadlessDisplay(cfg)

    # Calibration --------------------------------------------------------
    collector = TrajectoryCollector(cfg)
    identifier = SystemIdentifier(cfg)
    calib_gate = CalibrationGate(cfg)

    return {
        "Segmenter": segmenter,
        "GeometryEstimator": geometry,
        "MeshRepairer": repairer,
        "DrapeAligner": drape,
        "MaterialPrior": prior,
        "AssetBuilder": asset_builder,
        "Camera": camera,
        "BodyTracker": body_tracker,
        "FramingGate": framing,
        "HandTracker": hand_tracker,
        "ContactExtractor": contact,
        "PhysicsSolver": selected["PhysicsSolver"],
        "Renderer": selected["Renderer"],
        "KeyframeTrigger": trigger,
        "KeyframeTryOn": selected["KeyframeTryOn"],
        "Compositor": compositor,
        "HUD": hud,
        "Display": display,
        "TrajectoryCollector": collector,
        "SystemIdentifier": identifier,
        "CalibrationGate": calib_gate,
        "LicenseGate": gate,
        "AssetRegistry": registry,
        "_fallbacks": [dict(item) for item in _FALLBACKS],
    }


__all__ = ["build", "active_backends"]
