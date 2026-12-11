"""Runs a matrix of bench_tt.py cases one process at a time and appends results to <out>/results.jsonl.

Usage: run_matrix.py MATRIX.json OUT_DIR SHA [--timeout-min 180] [--stall-min 30]
Each case: {"tag", "model", "height", "width", "frames"?, "steps", "guidance"?, "modules"?, "requests"?,
"modes"?, "save_seeds"?, "tt_extra"?, "omni_extra"?, "timeout_min"?}. A case whose tag already has a PSNR line
is skipped. Modes default to eager, eager2, compile, tt. eager2 is a second eager process for the run-to-run
noise.

compile_graph adds diffusion_use_graph to compile; its record carries the graph state that the stage log
reports. compile_full compiles the whole transformer for one shape (diffusion_compile_granularity="full",
diffusion_compile_dynamic=False). --modes runs only the listed modes and skips the (case, mode) pairs already
recorded; its PSNR line compares them with the saved eager outputs.

A process that runs longer than --timeout-min, or the case's timeout_min, or whose log does not grow for
--stall-min, is stopped. Its Python stacks go to <mode>.stack.txt and its record gets a "timeout" field.
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

GRAPH_MODES = ("compile_graph",)

PYTHON = os.environ.get("PY", sys.executable)


def psnr(ref: np.ndarray, other: np.ndarray) -> float:
    ref = ref.astype(np.float64)
    other = other.astype(np.float64)
    if ref.shape != other.shape:
        return float("nan")
    mse = np.mean((ref - other) ** 2)
    peak = float(ref.max() - ref.min()) or 1.0
    return float("inf") if mse == 0 else float(10 * np.log10(peak**2 / mse))


def group_pids(pgid: int) -> list[int]:
    pids = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(fields[2]) == pgid:
            pids.append(int(stat.parent.name))
    return sorted(pids)


def dump_stacks(pgid: int, path: Path) -> None:
    """Writes py-spy stacks of every process in the group.

    With kernel.yama.ptrace_scope 1, py-spy can trace only its own descendants, so worker stacks need root.
    """
    py_spy = shutil.which("py-spy")
    with path.open("w") as handle:
        if py_spy is None:
            handle.write("py-spy is not installed\n")
            return
        for pid in group_pids(pgid):
            handle.write(f"=== pid {pid}\n")
            handle.flush()
            try:
                subprocess.run(
                    [py_spy, "dump", "--pid", str(pid)],
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    timeout=60,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                handle.write("py-spy did not finish in 60 s\n")


def stop_group(proc: subprocess.Popen, grace_s: float = 30) -> bool:
    """Stops the process group of proc. Returns False when a process survives SIGKILL, as in a driver wait."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline and group_pids(proc.pid):
            time.sleep(1)
        if not group_pids(proc.pid):
            break
    proc.poll()
    return not group_pids(proc.pid)


def run_with_limits(
    cmd: list[str],
    log: Path,
    env: dict,
    total_s: float,
    stall_s: float,
    poll_s: float = 10,
) -> tuple[int | None, str | None, bool]:
    """Runs cmd in its own process group with stdout in log. Returns the exit code, the timeout reason, and
    whether every process of the group is gone."""
    with log.open("w") as handle:
        proc = subprocess.Popen(
            cmd,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    start = last_growth = time.monotonic()
    last_size = 0
    while proc.poll() is None:
        time.sleep(poll_s)
        now = time.monotonic()
        size = log.stat().st_size
        if size != last_size:
            last_size, last_growth = size, now
        if now - start > total_s:
            reason = f"ran longer than {total_s / 60:g} min"
        elif now - last_growth > stall_s:
            reason = f"log did not grow for {stall_s / 60:g} min"
        else:
            continue
        dump_stacks(proc.pid, log.with_suffix(".stack.txt"))
        gone = stop_group(proc)
        with log.open("a") as handle:
            handle.write(f"[run_matrix] stopped: {reason}\n")
        return proc.returncode, reason, gone
    stop_group(proc, grace_s=5)
    return proc.returncode, None, True


def graph_state(text: str) -> dict:
    """What diffusion_use_graph did, from the stage log of one process."""
    captures = len(re.findall(r" graph captured for ", text))
    unsupported = re.search(r"diffusion_use_graph=True is ignored: (\S+) does not support denoise graphs", text)
    refused = re.search(r"diffusion_use_graph ignored because (.+)", text)
    failed = re.search(r" graph capture failed", text)
    disabled = re.search(r" graphs disabled: (.+)", text)
    if unsupported:
        status, reason = "unsupported", f"{unsupported[1]} does not support denoise graphs"
    elif refused:
        status, reason = "refused", refused[1].strip()
    elif failed:
        status, reason = "capture failed", None
    elif disabled:
        status, reason = "disabled", disabled[1].strip()
    elif captures:
        status, reason = "captured", None
    else:
        status, reason = "no graph log", None
    return {"status": status, "reason": reason, "captures": captures}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("sha")
    parser.add_argument("--timeout-min", type=float, default=180)
    parser.add_argument("--stall-min", type=float, default=30)
    parser.add_argument("--modes", default="", help="Comma-separated modes to run instead of each case's modes")
    args = parser.parse_args()
    matrix, out, sha = json.loads(args.matrix.read_text()), args.out, args.sha
    out.mkdir(parents=True, exist_ok=True)
    results = out / "results.jsonl"
    lines = [json.loads(line) for line in results.read_text().splitlines()] if results.exists() else []
    done = {line["tag"] for line in lines if "psnr" in line}
    recorded = {(line["tag"], line["mode"]) for line in lines if "mode" in line}
    only_modes = [mode for mode in args.modes.split(",") if mode]
    for case in matrix:
        tag = case["tag"]
        if only_modes:
            modes = [mode for mode in only_modes if (tag, mode) not in recorded]
        elif tag in done:
            continue
        else:
            modes = case.get("modes", ["eager", "eager2", "compile", "tt"])
        if not modes:
            continue
        case_dir = out / tag
        case_dir.mkdir(exist_ok=True)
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
            for key, flag in (
                ("frames", "--frames"),
                ("guidance", "--guidance"),
                ("prompt", "--prompt"),
                ("sizes", "--sizes"),
            ):
                if key in case:
                    cmd += [flag, str(case[key])]
            if case.get("modules"):
                cmd += ["--modules", json.dumps(case["modules"])]
            env = dict(os.environ, TORCH_TWEAK_CACHE_DIR=str(case_dir / "tt-cache"))
            total_s = 60 * case.get("timeout_min", args.timeout_min)
            code, timeout, gone = run_with_limits(cmd, log, env, total_s, 60 * args.stall_min)
            result = next(
                (
                    json.loads(line.split("[bench] RESULT ", 1)[1])
                    for line in log.read_text(errors="replace").splitlines()
                    if "[bench] RESULT " in line
                ),
                None,
            )
            record = {"tag": tag, "mode": mode, "exit": code, "result": result}
            if timeout:
                record["timeout"] = timeout
            if mode in GRAPH_MODES:
                record["graph"] = graph_state(log.read_text(errors="replace"))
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
                        candidates.append(
                            [
                                current,
                                "failed: " + line.split("backend failed: ", 1)[1][:80],
                            ]
                        )
                record["candidates"] = candidates
            with results.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            if not gone:
                sys.exit(
                    f"{tag} {mode}: a process survived SIGKILL and may hold the GPU; check dmesg before the next run"
                )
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
