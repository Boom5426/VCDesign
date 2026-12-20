#!/usr/bin/env python3
"""Entry point of the strict-fp32 robustness run (amendment to the PRESAGE masked preregistration).

    python fp32_entry.py <arguments of presage_nscc.py>     for example: train ..., check-gat ...
    python fp32_entry.py --probe                            the strict setting, probe only
    python fp32_entry.py --probe --default                  the container default, probe only (the control)

It sets strict fp32 matrix products before anything is trained, asserts the settings, runs a matmul probe
against float64 on the device, prints both to the log, and then runs the frozen ``presage_nscc.main()``
unchanged. The probe error is near 1e-3 under TF32 products and near 1e-7 under strict fp32.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROBE_LIMIT = 1e-5


def state(torch) -> dict:
    return {"env_override": os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def probe(torch) -> float:
    """Relative error of a 2048 x 2048 fp32 product against float64."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(2048, 2048, device="cuda", generator=generator)
    b = torch.randn(2048, 2048, device="cuda", generator=generator)
    exact = a.double() @ b.double()
    return float(((a @ b).double() - exact).norm() / exact.norm())


def main() -> int:
    arguments = sys.argv[1:]
    default = "--default" in arguments
    if not default:
        os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
    import torch
    if not default:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    report = state(torch)
    if torch.cuda.is_available():
        report["probe_relative_error"] = probe(torch)
    label = "CONTAINER DEFAULT" if default else "STRICT FP32"
    print(f"{label}: {json.dumps(report)}", flush=True)
    if default:
        return 0
    assert report["env_override"] == "0", report
    assert report["matmul_allow_tf32"] is False and report["cudnn_allow_tf32"] is False, report
    assert report["float32_matmul_precision"] == "highest", report
    if "probe_relative_error" in report:
        assert report["probe_relative_error"] < PROBE_LIMIT, f"matmuls still round like TF32: {report}"
    if arguments[:1] == ["--probe"]:
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import presage_nscc                                     # the frozen module, unchanged
    sys.argv = ["presage_nscc.py"] + arguments
    return presage_nscc.main()


if __name__ == "__main__":
    raise SystemExit(main())
