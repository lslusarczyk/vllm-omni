"""Times Omni requests in one mode (eager, compile, tt, compile_graph, or compile_full) and saves every output for PSNR.

Usage: bench_tt.py --mode tt --model M --height H --width W [--frames F] --steps S --log LOG --out PREFIX
Request i uses seed 42 + i. In tt mode the script waits after request 1 until the worker log in LOG reports
that Torch Tweak has no shape waiting, so later requests measure the tuned backend and not the tune.
"""

import argparse
import json
import logging
import re
import threading
import time
from pathlib import Path

import numpy as np
import torch
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput

TUNED = re.compile(r"Torch Tweak tuned a shape of (\S+) in ([\d.]+) s\. (\d+) shapes wait")
STOPPED = re.compile(r"Torch Tweak stops tuning")


def frames_of(result) -> np.ndarray:
    if isinstance(result, list):
        result = result[0]
    images = result.images if isinstance(result, OmniRequestOutput) else result
    if not images and isinstance(result, OmniRequestOutput) and result.request_output is not None:
        images = result.request_output.images
    item = images[0] if isinstance(images, list) and len(images) == 1 else images
    if isinstance(item, dict):
        item = item.get("frames") if item.get("frames") is not None else item.get("video")
    if isinstance(item, torch.Tensor):
        return item.detach().float().cpu().numpy()
    if isinstance(item, list):
        return np.stack([np.asarray(frame, dtype=np.float32) for frame in item])
    return np.asarray(item, dtype=np.float32)


def wait_for_tune(log: Path, modules: int, timeout: float) -> list[tuple[str, float]]:
    """Waits until every tuned module reports 0 waiting shapes, a module stops, or `timeout` passes."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        text = log.read_text(errors="replace")
        tunes = [(m[1], float(m[2]), int(m[3])) for m in TUNED.finditer(text)]
        done = {name for name, _, waiting in tunes if waiting == 0}
        if len(done) >= modules or STOPPED.search(text):
            return [(name, seconds) for name, seconds, _ in tunes]
        time.sleep(2)
    print("[bench] tune wait timed out", flush=True)
    return [(m[1], float(m[2])) for m in TUNED.finditer(log.read_text(errors="replace"))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["eager", "compile", "tt", "compile_graph", "compile_full"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--sizes", default="", help="HxW,HxW,...: request i uses size i mod n; overrides --height")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=None)
    parser.add_argument("--requests", type=int, default=4)
    parser.add_argument("--modules", default=None, help="JSON list for torch_tweak.modules")
    parser.add_argument("--tt-extra", default="{}")
    parser.add_argument("--omni-extra", default="{}", help="JSON kwargs for Omni")
    parser.add_argument("--prompt", default="A red fox running through fresh snow in a pine forest, cinematic")
    parser.add_argument("--log", required=True, help="File that this process's stdout goes to")
    parser.add_argument("--out", required=True, help="Output prefix; request i saves <prefix>_seed<seed>.npy")
    parser.add_argument("--save-seeds", default="", help="Comma-separated seeds to save; empty saves all")
    parser.add_argument("--tune-timeout", type=float, default=1800)
    parser.add_argument("--sha", default="unknown")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for name in ("vllm", "torch_tweak"):
        logging.getLogger(name).setLevel(logging.INFO)

    print(f"[bench] sha {args.sha} device {torch.xpu.get_device_name(0)} args {vars(args)}", flush=True)
    kwargs = {
        "model": args.model,
        "init_timeout": 3600,
        "stage_init_timeout": 3600,
        "enforce_eager": args.mode == "eager",
    }
    if args.mode == "compile_graph":
        kwargs["diffusion_use_graph"] = True
    if args.mode == "compile_full":
        kwargs.update(diffusion_compile_granularity="full", diffusion_compile_dynamic=False)
    kwargs.update(json.loads(args.omni_extra))
    modules = json.loads(args.modules) if args.modules else None
    if args.mode == "tt":
        tt = json.loads(args.tt_extra)
        if modules:
            tt["modules"] = modules
        kwargs["additional_config"] = {"torch_tweak": tt}
    start = time.perf_counter()
    omni = Omni(**kwargs)
    init_s = time.perf_counter() - start
    free_after_init, total = torch.xpu.mem_get_info()
    print(f"[bench] init {init_s:.1f} s, free {free_after_init / 2**30:.2f} GiB", flush=True)

    min_free = [free_after_init]
    done = threading.Event()

    def watch() -> None:
        while not done.wait(0.05):
            min_free[0] = min(min_free[0], torch.xpu.mem_get_info()[0])

    threading.Thread(target=watch, daemon=True).start()

    prompt = {"prompt": args.prompt, "negative_prompt": ""}
    if args.frames is not None:
        prompt["modalities"] = ["video"]
    save_seeds = {int(s) for s in args.save_seeds.split(",") if s}
    sizes = [tuple(map(int, s.split("x"))) for s in args.sizes.split(",") if s] or [(args.height, args.width)]
    times, tunes = [], []
    peak_through_tune = None
    for index in range(args.requests * len(sizes) if len(sizes) > 1 else args.requests):
        seed = 42 + index
        height, width = sizes[index % len(sizes)]
        sampling = {
            "height": height,
            "width": width,
            "num_inference_steps": args.steps,
            "generator": torch.Generator(device="xpu").manual_seed(seed),
        }
        if args.guidance is not None:
            sampling["guidance_scale"] = args.guidance
        if args.frames is not None:
            sampling["num_frames"] = args.frames
        start = time.perf_counter()
        result = omni.generate(prompt, OmniDiffusionSamplingParams(**sampling))
        times.append(time.perf_counter() - start)
        print(f"[bench] request {index + 1} seed {seed} size {height}x{width}: {times[-1]:.3f} s", flush=True)
        if not save_seeds or seed in save_seeds:
            np.save(f"{args.out}_seed{seed}.npy", frames_of(result).astype(np.float16))
        if index == len(sizes) - 1 and args.mode == "tt":
            wait_start = time.perf_counter()
            tunes = wait_for_tune(Path(args.log), len(modules) if modules else 1, args.tune_timeout)
            print(f"[bench] tune wait {time.perf_counter() - wait_start:.1f} s, tunes {tunes}", flush=True)
            peak_through_tune = total - min_free[0]
            min_free[0] = torch.xpu.mem_get_info()[0]
    done.set()
    n = len(sizes)
    warm = sorted(times[n:]) if len(times) > n else times
    per_size = {
        f"{h}x{w}": round(sorted(times[i + n :: n])[len(times[i + n :: n]) // 2], 3)
        for i, (h, w) in enumerate(sizes)
        if times[i + n :: n]
    }
    summary = {
        "tag": args.tag,
        "mode": args.mode,
        "model": args.model,
        "shape": [args.height, args.width, args.frames],
        "steps": args.steps,
        "sha": args.sha,
        "device": torch.xpu.get_device_name(0),
        "init_s": round(init_s, 1),
        "request_s": [round(t, 3) for t in times],
        "warm_median_s": round(warm[len(warm) // 2], 3),
        "warm_median_per_size_s": per_size,
        "peak_gib": round(max(total - min_free[0], peak_through_tune or 0) / 2**30, 2),
        "peak_after_tune_gib": round((total - min_free[0]) / 2**30, 2) if peak_through_tune else None,
        "tunes": tunes,
    }
    print("[bench] RESULT " + json.dumps(summary), flush=True)
    omni.close() if hasattr(omni, "close") else None


if __name__ == "__main__":
    main()
