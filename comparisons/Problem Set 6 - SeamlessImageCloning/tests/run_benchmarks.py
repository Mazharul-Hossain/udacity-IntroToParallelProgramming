#!/usr/bin/env python3
"""Validated host/resident timings for the fixed 800-iteration cloning problem."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess


import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark_build import framework_build_metadata


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=["mac", "hpc"], required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-mlx", action="store_true")
    parser.add_argument("--width", type=int, default=65)
    parser.add_argument("--height", type=int, default=49)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if (min(args.width, args.height, *args.batches, args.rounds, args.warmups, args.repeats) < 1
            or max(args.batches) > 64 or len(set(args.batches)) != len(args.batches)
            or args.width * args.height * max(args.batches) > 4000000
            or max(args.rounds, args.warmups, args.repeats) > 100):
        parser.error("Invalid dimensions, batch counts or repetitions")
    build = args.build.resolve()
    cells = [("cpu", "host")]
    backends = ["mlx_ops", "mlx_metal"] if args.platform == "mac" else ["cuda"] + (["mlx_ops"] if args.include_mlx else [])
    for name in backends:
        cells.extend([(name, "host"), (name, "resident")])
    executables = {name: build / ("clone_" + name) for name, _ in cells}
    for exe in executables.values():
        if not exe.is_file():
            raise RuntimeError("Missing executable: " + str(exe))
    results = args.output or root.parents[1] / ".local-reports" / "comparisons" / root.name / "results" / (
        args.platform + "-batch-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    results.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MLX_ENABLE_TF32="0")
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(), "hostname": platform.node(),
        "platform": platform.platform(), "job_id": os.environ.get("SLURM_JOB_ID"),
        "width": args.width, "height": args.height, "batches": args.batches, "iterations": 800,
        "rounds": args.rounds, "warmups": args.warmups, "repeats": args.repeats, "seed": "3446+frame",
        "host_scope": "Input upload/setup, mask and gradient preparation, 800 Jacobi iterations, readback and cleanup.",
        "resident_scope": "Device source/destination retained; fresh solve including mask/gradient setup and completion. Readback/final cleanup excluded. MLX creates intermediate arrays; CUDA reuses buffers.",
        "validation": "RGB within 1 at strict interior; all other pixels and alpha exact; checked after every sample.",
        "limitations": "CPU is serial, CUDA and MLX batch on GPU. Metal and ops share MLX preparation. Each MLX iteration is evaluated to bound graph depth; CUDA enqueues all iterations. Clocks/host load uncontrolled.",
        "executable_sha256": {name: digest(exe) for name, exe in executables.items()},
    }
    metadata.update(framework_build_metadata(build))
    (results / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    commands = {"cxx": ["c++", "--version"], "fortran": ["gfortran", "--version"]}
    if args.platform == "mac":
        commands.update(packages=["brew", "list", "--versions", "mlx", "mlx-c", "opencv"],
                        machine=["system_profiler", "SPHardwareDataType", "SPDisplaysDataType", "-json"])
    else:
        commands.update(gpu=["nvidia-smi", "-q"], cuda=["nvcc", "--version"], cpu=["lscpu"])
    for label, cmd in commands.items():
        text = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
        (results / (label + "-info.txt")).write_text(text)
    sources = [root / "CMakeLists.txt"]
    for folder in ["common", "cpu", "cuda", "mlx_ops", "mlx_metal", "tests", "data"]:
        sources.extend(p for p in (root / folder).iterdir() if p.is_file())
    (results / "source.sha256").write_text("".join(digest(p) + "  " + str(p.relative_to(root)) + "\n" for p in sorted(sources)))
    rows = []
    for round_index in range(args.rounds):
        batches = args.batches if round_index % 2 == 0 else list(reversed(args.batches))
        for batch in batches:
            first = (round_index + args.batches.index(batch)) % len(cells)
            for name, scope in cells[first:] + cells[:first]:
                cmd = [str(executables[name]), "--benchmark", str(args.width), str(args.height), str(batch),
                       scope, str(args.warmups), str(args.repeats), "800"]
                completed = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
                log = results / f"{name}-{scope}-b{batch}-r{round_index+1}.log"
                log.write_text(completed.stdout + completed.stderr)
                completed.check_returncode()
                result = json.loads(next(line[len("CLONE_JSON "):] for line in completed.stdout.splitlines() if line.startswith("CLONE_JSON ")))
                if ((result["backend"], result["scope"], result["batch"], result["width"], result["height"], result["iterations"])
                        != (name, scope, batch, args.width, args.height, 800)
                        or result["correctness"] != "within_1_rgb_exact_boundary_alpha"
                        or len(result["samples_ms"]) != args.repeats
                        or not all(math.isfinite(v) and v > 0 for v in result["samples_ms"])
                        or abs(statistics.median(result["samples_ms"]) - result["median_ms"]) > 1e-6):
                    raise RuntimeError("Invalid benchmark record: " + str(log))
                rows.append(dict(backend=name, scope=scope, batch=batch, round=round_index+1, result=result, command=cmd))
                (results / "rounds.json").write_text(json.dumps(rows, indent=2) + "\n")
            print(f"round {round_index+1}, batch {batch}: all output checks passed", flush=True)
    summary = []
    for batch in args.batches:
        for name, scope in cells:
            chosen = [r for r in rows if (r["batch"], r["backend"], r["scope"]) == (batch, name, scope)]
            samples = [v for r in chosen for v in r["result"]["samples_ms"]]
            median = statistics.median(samples)
            summary.append(dict(batch=batch, backend=name, scope=scope, samples=len(samples), median_ms=median,
                                images_per_second=1000 * batch / median,
                                per_round_medians_ms=[r["result"]["median_ms"] for r in chosen]))
    (results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(results)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
