"""Runs a matrix of bench_tt.py cases one process at a time and appends results to <out>/results.jsonl.

Usage: run_matrix.py MATRIX.json OUT_DIR SHA
Each case: {"tag", "model", "height", "width", "frames"?, "steps", "guidance"?, "modules"?, "requests"?,
"modes"?, "save_seeds"?, "tt_extra"?, "omni_extra"?}. A case whose tag already has a PSNR line is skipped.
Modes default to eager, eager2, compile, tt. eager2 is a second eager process for the run-to-run noise.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

PYTHON = os.environ.get("PY", sys.executable)


def psnr(ref: np.ndarray, other: np.ndarray) -> float:
    ref = ref.astype(np.float64)
    other = other.astype(np.float64)
    if ref.shape != other.shape:
        return float("nan")
    mse = np.mean((ref - other) ** 2)
    peak = float(ref.max() - ref.min()) or 1.0
    return float("inf") if mse == 0 else float(10 * np.log10(peak**2 / mse))


def main() -> None:
    matrix, out, sha = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), sys.argv[3]
    out.mkdir(parents=True, exist_ok=True)
    results = out / "results.jsonl"
    done = set()
    if results.exists():
        done = {json.loads(line)["tag"] for line in results.read_text().splitlines() if '"psnr"' in line}
    for case in matrix:
        tag = case["tag"]
        if tag in done:
            continue
        case_dir = out / tag
        case_dir.mkdir(exist_ok=True)
        modes = case.get("modes", ["eager", "eager2", "compile", "tt"])
        for mode in modes:
            log = case_dir / f"{mode}.log"
            cmd = [
                PYTHON,
                str(Path(__file__).with_name("bench_tt.py")),
                "--mode",
                "eager" if mode == "eager2" else mode,
                "--model",
                case["model"],
                "--height",
                str(case["height"]),
                "--width",
                str(case["width"]),
                "--steps",
                str(case["steps"]),
                "--requests",
                str(case.get("requests", 4)),
                "--log",
                str(log),
                "--out",
                str(case_dir / mode),
                "--sha",
                sha,
                "--tag",
                tag,
                "--tt-extra",
                json.dumps(case.get("tt_extra", {})),
                "--omni-extra",
                json.dumps(case.get("omni_extra", {})),
                "--save-seeds",
                case.get("save_seeds", ""),
            ]
            for key, flag in (("frames", "--frames"), ("guidance", "--guidance"), ("prompt", "--prompt"), ("sizes", "--sizes")):
                if key in case:
                    cmd += [flag, str(case[key])]
            if case.get("modules"):
                cmd += ["--modules", json.dumps(case["modules"])]
            env = dict(os.environ, TORCH_TWEAK_CACHE_DIR=str(case_dir / "tt-cache"))
            with log.open("w") as handle:
                code = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env).returncode
            result = next(
                (
                    json.loads(line.split("[bench] RESULT ", 1)[1])
                    for line in log.read_text(errors="replace").splitlines()
                    if "[bench] RESULT " in line
                ),
                None,
            )
            record = {"tag": tag, "mode": mode, "exit": code, "result": result}
            if mode == "tt":
                text = log.read_text(errors="replace")
                record["selected"] = [
                    line.split("Selected ", 1)[1][:160] for line in text.splitlines() if "✅ Selected " in line
                ]
                candidates, current = [], None
                for line in text.splitlines():
                    if "🤖 backend: " in line:
                        current = line.split("🤖 backend: ", 1)[1].strip()[:80]
                    elif current and "profiled - throughput: " in line:
                        candidates.append([current, line.split("throughput: ", 1)[1].split(" ")[0]])
                    elif current and "backend failed" in line:
                        candidates.append([current, "failed: " + line.split("backend failed: ", 1)[1][:80]])
                record["candidates"] = candidates
            with results.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
        scores = {}
        for ref_path in sorted(case_dir.glob("eager_seed*.npy")):
            seed = ref_path.stem.split("_seed")[1]
            ref = np.load(ref_path)
            scores[seed] = {
                mode: psnr(ref, np.load(case_dir / f"{mode}_seed{seed}.npy"))
                for mode in modes
                if mode != "eager" and (case_dir / f"{mode}_seed{seed}.npy").exists()
            }
        with results.open("a") as handle:
            handle.write(json.dumps({"tag": tag, "psnr": scores}) + "\n")
        print(json.dumps({"tag": tag, "psnr": scores}), flush=True)


if __name__ == "__main__":
    main()
