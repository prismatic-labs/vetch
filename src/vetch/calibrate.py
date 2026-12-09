"""Calibration module for hardware-level energy measurement.

This module provides tools to measure actual power draw during inference
to improve upon Tier 3 (Proxy) estimates.

Supports:
- NVIDIA GPUs via pynvml (pip install nvidia-ml-py)
- Apple Silicon via powermetrics (vetch.calibrate_metal; requires sudo)
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vetch._security import _ensure_owner_dir, _restrict_owner_only, describe_error

logger = logging.getLogger(__name__)

# Track if warning has been issued
_EXPERIMENTAL_WARNING_ISSUED = False


def _warn_experimental() -> None:
    """Issue experimental warning once."""
    global _EXPERIMENTAL_WARNING_ISSUED
    if not _EXPERIMENTAL_WARNING_ISSUED:
        _EXPERIMENTAL_WARNING_ISSUED = True
        warnings.warn(
            "vetch.calibrate is experimental. API may change. "
            "NVIDIA path requires: pip install nvidia-ml-py",
            FutureWarning,
            stacklevel=3,
        )

# Directory for saved hardware calibrations
CALIBRATION_DIR = Path.home() / ".vetch" / "calibrations"


@dataclass
class CalibrationResult:
    """Result of a model calibration run."""

    model: str
    provider: str
    wh_per_1k_input: float | None
    wh_per_1k_output: float | None
    tier: int
    samples: int
    gpu_name: str | None = None

    # VLM fields — populated by calibrate_apple_silicon(); None for text-only models
    wh_per_image: float | None = None
    visual_tokens_per_image: int | None = None
    intercept_wh: float | None = None

    # False when quality gates blocked ~/.vetch active install (detail JSON may still exist)
    active: bool = True
    rejection_reasons: list[str] | None = None
    # "community" = bundled data/calibrations.json prior (not machine-measured)
    origin: str = "local"

    # Identity dims carried for the v1 store (see calibration_store).
    serving_engine: str | None = None
    precision: str | None = None
    # Deprecated alias for serving_engine (older call sites / records).
    backend: str | None = None
    # How the calibration resolved for the current event: exact / curated / proxy
    # (see calibration_store.resolve). Populated at load time, not persisted.
    energy_confidence: str | None = None


def is_gpu_available() -> bool:
    """Check if NVIDIA GPU and management library are available."""
    try:
        import pynvml
        pynvml.nvmlInit()
        return True
    except (ImportError, Exception):
        return False


def get_gpu_error() -> str:
    """Get descriptive error why GPU is not available."""
    try:
        import pynvml
        pynvml.nvmlInit()
        return "Unknown error"
    except ImportError:
        return "pynvml not installed (pip install nvidia-ml-py)"
    except Exception as e:
        return describe_error(e)


class GPUMonitor:
    """Context manager for monitoring GPU power draw."""

    def __init__(self, device_id: int = 0):
        self.device_id = device_id
        self._handle = None
        self._start_energy_mj = 0.0

    def __enter__(self) -> GPUMonitor:
        import pynvml
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        import pynvml
        pynvml.nvmlShutdown()

    def get_gpu_info(self) -> dict[str, Any]:
        import pynvml
        name = pynvml.nvmlDeviceGetName(self._handle)
        mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
        driver = pynvml.nvmlSystemGetDriverVersion()
        return {
            "name": name.decode("utf-8") if isinstance(name, bytes) else name,
            "memory_total_mb": mem.total // (1024 * 1024),
            "driver_version": driver.decode("utf-8") if isinstance(driver, bytes) else driver,
        }

    def get_power_w(self) -> float:
        """Get current power usage in Watts."""
        import pynvml
        # Returns milliwatts
        return float(pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0)

    def get_total_energy_mj(self) -> float | None:
        """Cumulative energy since driver reload, in millijoules.

        Uses ``nvmlDeviceGetTotalEnergyConsumption`` — a monotonic hardware
        counter (Volta+). Reading it before/after a workload gives the exact
        energy consumed, no power sampling needed. Returns None when the device
        or driver does not support the counter (fall back to power integration).
        """
        import pynvml
        if not hasattr(pynvml, "nvmlDeviceGetTotalEnergyConsumption"):
            # The BINDING lacks the call, so the hardware was never asked. Two
            # packages publish a module named `pynvml`: nvidia-ml-py, which is
            # maintained, and nvidia-ml-py3, an abandoned 2019 fork without this
            # function. Whichever installs last wins, so a working environment
            # can be silently downgraded by an unrelated dependency.
            self._counter_unavailable_reason = (
                "the installed pynvml has no nvmlDeviceGetTotalEnergyConsumption. "
                "This is a packaging problem, not a hardware limit: run "
                "`pip uninstall nvidia-ml-py3 && pip install -U nvidia-ml-py`. "
                "Without it, energy is integrated from power samples, which is "
                "coarser and applies a 2s minimum duration to every run"
            )
            return None
        try:
            return float(pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))
        except Exception:
            # NVML_ERROR_NOT_SUPPORTED on older GPUs / virtualized passthrough.
            self._counter_unavailable_reason = (
                "the driver or device does not support the total-energy counter "
                "(expected below Volta, and on some virtualized passthrough)"
            )
            return None

    def counter_unavailable_reason(self) -> str | None:
        """Why the energy counter is unavailable, or None if it is available."""
        return getattr(self, "_counter_unavailable_reason", None)

    def energy_counter_available(self) -> bool:
        """True if the device exposes the total-energy counter."""
        return self.get_total_energy_mj() is not None

    def device_count(self) -> int:
        """Number of NVML-visible GPUs on the host (1 on a single-GPU rental)."""
        import pynvml
        try:
            return int(pynvml.nvmlDeviceGetCount())
        except Exception:
            return 1

    def get_power_limit_w(self) -> float | None:
        """Enforced power limit in Watts, or None if unavailable.

        Decisive provenance: an H100 capped at 350W vs 700W yields entirely
        different coefficients, so a calibration is unreproducible without it.
        """
        import pynvml
        try:
            return float(pynvml.nvmlDeviceGetEnforcedPowerLimit(self._handle)) / 1000.0
        except Exception:
            return None

    def get_clocks(self) -> dict[str, int | None]:
        """SM/memory clocks in MHz (current, max, and the set applications clock).

        Boost clocks vary energy run-to-run; recording them lets a reviewer see
        whether a run was near max/boosting, and comparing the applications clock
        to the max hints at whether the operator locked clocks for reproducibility.
        """
        import pynvml

        def _q(fn: Any, *args: Any) -> int | None:
            try:
                return int(fn(self._handle, *args))
            except Exception:
                return None

        return {
            "sm_clock_mhz": _q(pynvml.nvmlDeviceGetClockInfo, pynvml.NVML_CLOCK_SM),
            "sm_max_clock_mhz": _q(pynvml.nvmlDeviceGetMaxClockInfo, pynvml.NVML_CLOCK_SM),
            "mem_clock_mhz": _q(pynvml.nvmlDeviceGetClockInfo, pynvml.NVML_CLOCK_MEM),
            "applications_sm_clock_mhz": _q(
                pynvml.nvmlDeviceGetApplicationsClock, pynvml.NVML_CLOCK_SM
            ),
        }

    def get_utilization_pct(self) -> int | None:
        """GPU busy percentage, or None if unknown.

        The decisive contention signal. A container cannot see a co-tenant's
        PIDs, so compute_process_count reports 1 while a neighbour saturates the
        card; utilization is measured on the device itself and does not care who
        owns the work. Observed on a rented H100: process count 1, utilization
        100%, board power at the 700 W cap while our own server was stopped.
        """
        import pynvml
        try:
            return int(pynvml.nvmlDeviceGetUtilizationRates(self._handle).gpu)
        except Exception:
            return None

    def compute_process_count(self) -> int | None:
        """Count of compute processes running on this device, or None if unknown.

        Used to flag whole-device contamination: the energy counter is
        board-level, so a co-tenant process on a shared/MIG instance would
        inflate every reading. On a dedicated box this is just the serving
        process (e.g. Ollama).
        """
        import pynvml
        try:
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(self._handle)
            return len(procs)
        except Exception:
            return None


def _nvidia_calibration_rejection_reasons(
    *,
    iterations: int,
    total_wh: float,
    total_weighted_tokens: int,
    wh_per_1k_input: float,
    wh_per_1k_output: float,
    sample_wh_per_weighted_token: list[float],
) -> list[str]:
    """Return reasons a heuristic NVIDIA calibration should not be installed."""
    reasons: list[str] = []
    if iterations < 3:
        reasons.append(f"iterations={iterations} < 3 minimum")
    if total_weighted_tokens <= 0:
        reasons.append("workload produced no weighted tokens")
    if not math.isfinite(total_wh) or total_wh <= 0:
        reasons.append(f"total_wh={total_wh:.8f} is not positive")
    for name, value in (
        ("wh_per_1k_input", wh_per_1k_input),
        ("wh_per_1k_output", wh_per_1k_output),
    ):
        if not math.isfinite(value) or value <= 0:
            reasons.append(f"{name}={value:.8f} is not positive")

    usable_samples = [v for v in sample_wh_per_weighted_token if math.isfinite(v) and v > 0]
    if len(usable_samples) != len(sample_wh_per_weighted_token):
        reasons.append("one or more calibration samples had non-positive energy/token")
    if len(usable_samples) >= 3:
        mean = sum(usable_samples) / len(usable_samples)
        variance = sum((v - mean) ** 2 for v in usable_samples) / len(usable_samples)
        cv = math.sqrt(variance) / mean if mean > 0 else float("inf")
        if cv > 2.0:
            reasons.append(f"run-to-run energy variance too high (cv={cv:.2f})")

    return reasons


def calibrate_model(
    provider: str,
    model: str,
    workload: Callable[[], tuple[int, int]],
    iterations: int = 5
) -> CalibrationResult:
    """Measure power draw for a specific model/workload.

    Args:
        provider: Inference provider (e.g. 'ollama', 'vllm')
        model: Model name
        workload: Function that runs an LLM call and returns (input_tokens, output_tokens)
        iterations: Number of samples to take

    Returns:
        CalibrationResult
    """
    _warn_experimental()
    if not is_gpu_available():
        raise RuntimeError(f"GPU not available: {get_gpu_error()}")

    with GPUMonitor() as monitor:
        gpu_info = monitor.get_gpu_info()

        total_wh = 0.0
        total_in = 0
        total_out = 0
        sample_wh_per_weighted_token: list[float] = []

        # Warmup
        workload()

        for _ in range(iterations):
            start_time = time.perf_counter()

            # Simple sampling in a tight loop isn't perfect, but
            # good enough for Alpha. Better to use energy counters if supported.
            # We'll use a thread or async in Beta.
            in_tokens, out_tokens = workload()

            duration = time.perf_counter() - start_time
            # Get final sample (heuristic)
            power_w = monitor.get_power_w()

            # wh = Watts * Hours
            wh = power_w * (duration / 3600.0)
            weighted_tokens = in_tokens + (out_tokens * 3)
            sample_wh_per_weighted_token.append(
                wh / weighted_tokens if weighted_tokens > 0 else 0.0
            )

            total_wh += wh
            total_in += in_tokens
            total_out += out_tokens

        # Simple split based on our 1:3 ratio for now
        # Beta will use separate input/output intensive workloads
        total_weighted_tokens = total_in + (total_out * 3)
        wh_per_token = total_wh / total_weighted_tokens if total_weighted_tokens > 0 else 0.0
        wh_per_1k_input = wh_per_token * 1000
        wh_per_1k_output = wh_per_token * 3000
        rejection_reasons = _nvidia_calibration_rejection_reasons(
            iterations=iterations,
            total_wh=total_wh,
            total_weighted_tokens=total_weighted_tokens,
            wh_per_1k_input=wh_per_1k_input,
            wh_per_1k_output=wh_per_1k_output,
            sample_wh_per_weighted_token=sample_wh_per_weighted_token,
        )
        if rejection_reasons:
            joined = "; ".join(rejection_reasons)
            raise RuntimeError(f"Calibration quality issues detected; not saving: {joined}")

        res = CalibrationResult(
            model=model,
            provider=provider,
            wh_per_1k_input=wh_per_1k_input,
            wh_per_1k_output=wh_per_1k_output,
            tier=1,  # Tier 1: single-sample heuristic; Tier 0 requires energy-counter methodology
            samples=iterations,
            gpu_name=gpu_info["name"]
        )

        save_calibration(res)
        return res


# Two parts, a separator, and ".json" stay inside one directory entry (NAME_MAX 255).
_MAX_FILENAME_PART = 80


def _safe_filename_part(value: str) -> str:
    """One path component for a calibration filename.

    Ollama tags (``:``) and namespaced models (``org/model``) stay one component.
    Parent refs (``..``), absolute paths, and NUL do too. A long component is
    shortened so the filename fits in the directory.
    """
    safe = value.replace("\x00", "").replace("\\", "/")
    while ".." in safe:
        safe = safe.replace("..", "_")
    safe = safe.replace("/", "_").replace(":", "_")
    safe = safe.strip("._-") or "unknown"
    if len(safe) <= _MAX_FILENAME_PART:
        return safe
    digest = hashlib.sha256(safe.encode()).hexdigest()[:8]
    head = safe[: _MAX_FILENAME_PART - 9].rstrip("._-") or "unknown"
    return f"{head}-{digest}"


# Back-compat alias.
_safe_model_filename = _safe_filename_part


def _calibration_json_path(provider: str, model: str) -> Path:
    """Path of a legacy calibration file inside ``CALIBRATION_DIR``."""
    name = f"{_safe_filename_part(provider)}_{_safe_filename_part(model)}.json"
    path = CALIBRATION_DIR / name
    if path.parent != CALIBRATION_DIR or path.name != name:
        raise ValueError("calibration file is outside its directory")
    return path


def _write_owner_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` at mode 0600."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    with os.fdopen(os.open(os.fspath(path), flags, 0o600), "w") as handle:
        handle.write(text)
    _restrict_owner_only(path, 0o600)


def save_calibration(res: CalibrationResult) -> None:
    """Save a CalibrationResult to ~/.vetch/calibrations/."""
    _ensure_owner_dir(CALIBRATION_DIR)
    path = _calibration_json_path(res.provider, res.model)

    hw_label = res.gpu_name or "hardware"
    data: dict[str, Any] = {
        "wh_per_1k_input": res.wh_per_1k_input,
        "wh_per_1k_output": res.wh_per_1k_output,
        "tier": res.tier,
        "samples": res.samples,
        "basis": f"Hardware calibration on {hw_label} ({res.samples} samples)",
        "timestamp": time.time(),
        "active": res.active,
    }
    if res.wh_per_image is not None:
        data["wh_per_image"] = res.wh_per_image
    if res.visual_tokens_per_image is not None:
        data["visual_tokens_per_image"] = res.visual_tokens_per_image
    if res.intercept_wh is not None:
        data["intercept_wh"] = res.intercept_wh
    if res.gpu_name is not None:
        data["gpu_name"] = res.gpu_name

    _write_owner_text(path, json.dumps(data, indent=2))

    # Invalidate calculation.py's in-process cache so the next inference call
    # picks up the new calibration without requiring a process restart.
    try:
        from vetch.calculation import _clear_calibration_cache
        _clear_calibration_cache()
    except Exception:  # noqa: BLE001
        pass


# Keep private alias for backward compatibility with any direct callers
_save_calibration = save_calibration


def calibration_model_variants(model: str) -> list[str]:
    """Model name variants for ~/.vetch calibration file lookup (order matters)."""
    variants: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        if name and name not in seen:
            seen.add(name)
            variants.append(name)

    _add(model)
    if ":" in model:
        base, tag = model.rsplit(":", 1)
        if tag == "latest":
            _add(base)
        else:
            _add(f"{base}:latest")
    else:
        _add(f"{model}:latest")
    return variants


def _load_calibration_file(provider: str, model: str) -> CalibrationResult | None:
    path = _calibration_json_path(provider, model)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        wh_in = data.get("wh_per_1k_input")
        wh_out = data.get("wh_per_1k_output")
        return CalibrationResult(
            model=model,
            provider=provider,
            wh_per_1k_input=None if wh_in is None else float(wh_in),
            wh_per_1k_output=None if wh_out is None else float(wh_out),
            tier=int(data.get("tier", 0)),
            samples=int(data.get("samples", 0)),
            gpu_name=data.get("gpu_name"),
            wh_per_image=data.get("wh_per_image"),
            visual_tokens_per_image=data.get("visual_tokens_per_image"),
            intercept_wh=data.get("intercept_wh"),
            active=bool(data.get("active", True)),
        )
    except (KeyError, ValueError, json.JSONDecodeError):
        return None


def load_calibration(
    provider: str,
    model: str,
    hints: Any | None = None,
) -> CalibrationResult | None:
    """Load the best saved CalibrationResult for (provider, model), or None.

    Delegates to :func:`vetch.calibration_store.resolve`, which reads both the
    versioned v1 records and legacy flat files, prefers an unambiguous
    same-provider match, and tier-caps ambiguous or cross-provider reuse so a
    borrowed coefficient is never silently trusted at its measured tier.

    ``hints`` is an optional :class:`~vetch.calibration_store.ResolveHints` (or
    compatible object) that can disambiguate among identities when the serving
    stack is known at inference time.
    """
    from vetch.calibration_store import resolve

    return resolve(provider, model, hints=hints)


def format_calibration_result(res: CalibrationResult) -> str:
    hw = res.gpu_name or "Apple Silicon"
    wh_in = "null" if res.wh_per_1k_input is None else f"{res.wh_per_1k_input:.4f}"
    wh_out = "null" if res.wh_per_1k_output is None else f"{res.wh_per_1k_output:.4f}"
    lines = [
        f"Calibration Complete for {res.model} ({res.provider})",
        f"Hardware: {hw}",
        "----------------------------------------",
        f"Energy (Input):  {wh_in} Wh/1k tokens",
        f"Energy (Output): {wh_out} Wh/1k tokens",
    ]
    if res.wh_per_image is not None:
        lines.append(f"Energy (Image):  {res.wh_per_image:.6f} Wh/image")
    tier_labels = {
        0: "Tier 0 (Measured)",
        1: "Tier 1 (Heuristic hardware estimate)",
        2: "Tier 2 (Research)",
        3: "Tier 3 (Estimated)",
    }
    lines.append(f"Confidence:      {tier_labels.get(res.tier, f'Tier {res.tier}')}")
    if res.tier == 1:
        lines.append(
            "  Method:        Single NVML power sample; 1:3 in/out split — not Tier 0."
        )
    return "\n".join(lines) + "\n"
