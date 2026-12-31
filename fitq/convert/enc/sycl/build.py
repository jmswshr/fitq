# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Prebuild the Intel XPU SYCL trellis encoder extensions for the active Python environment."""
from __future__ import annotations

import argparse

from . import SYCL_KERNELS, build_dir, is_xpu_available, kernel_hash, load_sycl


def main(argv=None):
    ap = argparse.ArgumentParser(description="Prebuild FITQ Intel XPU SYCL encoder extensions")
    ap.add_argument(
        "--kernel",
        action="append",
        choices=sorted(SYCL_KERNELS),
        default=None,
        help="Specific kernel(s) to build (default: all FITQ SYCL encoder extensions)",
    )
    args = ap.parse_args(argv)
    if not is_xpu_available():
        raise SystemExit("Building the FITQ SYCL extensions requires an available Intel XPU device.")

    names = args.kernel if args.kernel else list(SYCL_KERNELS)
    for name in names:
        load_sycl(name)
        print(f"built {name} (sycl): sha256 {kernel_hash(name)[:16]} -> {build_dir(name)}", flush=True)


if __name__ == "__main__":
    main()
