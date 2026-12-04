"""Collect the selected device and runtime identity from a profiling replay."""

from __future__ import annotations

import json
import platform
from pathlib import Path


def write_profile_environment(destination: Path, *, extra: dict | None = None) -> None:
    import torch
    import triton

    selected = torch.cuda.current_device()
    device = torch.cuda.get_device_properties(selected)
    target = triton.runtime.driver.active.get_current_target()
    metadata = {
        "device": {
            "arch": str(target.arch),
            "compute_units": device.multi_processor_count,
            "name": device.name,
            "index": selected,
            "warp_size": target.warp_size,
        },
        "runtime": {
            "backend": target.backend,
            "hip": torch.version.hip,
            "os": platform.system(),
            "os_release": platform.release(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "triton": triton.__version__,
        },
    }
    if extra:
        metadata["extra"] = extra
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
