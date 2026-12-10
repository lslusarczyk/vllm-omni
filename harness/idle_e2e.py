"""Serves SDXL through Omni with idle Torch Tweak tuning and times each request.

Usage: idle_e2e.py --size 1024 --idle 12 [--requests 3] [--extra '{"min_free_memory_gib": 1}']
Request 1 meets the shape and runs eager. The script then stays idle for --idle seconds, so the
engine tunes the shape. Later requests should use the tuned backend.
"""

import argparse
import json
import logging
import threading
import time

import torch

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--requests", type=int, default=3)
    parser.add_argument("--idle", type=float, default=12.0)
    parser.add_argument("--extra", default="{}")
    parser.add_argument("--no-tt", action="store_true", help="Baseline without Torch Tweak")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--save", help="PNG path prefix; request i saves <prefix>_seed<seed>.png")
    parser.add_argument("--sha", default="unknown")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for name in ("vllm", "torch_tweak"):
        logging.getLogger(name).setLevel(logging.INFO)

    torch_tweak = json.loads(args.extra)
    kwargs = dict(model=args.model, init_timeout=3600, stage_init_timeout=3600, enforce_eager=args.enforce_eager)
    if not args.no_tt:
        kwargs["additional_config"] = {"torch_tweak": torch_tweak}
    print(f"[e2e] sha {args.sha} device {torch.xpu.get_device_name(0)} args {vars(args)}", flush=True)
    start = time.perf_counter()
    omni = Omni(**kwargs)
    print(f"[e2e] init {time.perf_counter() - start:.1f} s, free {torch.xpu.mem_get_info()[0] / 2**30:.2f} GiB", flush=True)

    min_free = [torch.xpu.mem_get_info()[0]]
    total = torch.xpu.mem_get_info()[1]
    done = threading.Event()

    def watch() -> None:
        while not done.wait(0.05):
            min_free[0] = min(min_free[0], torch.xpu.mem_get_info()[0])

    threading.Thread(target=watch, daemon=True).start()
    times = []
    for index in range(args.requests):
        seed = 42 + index
        sampling = OmniDiffusionSamplingParams(
            height=args.size,
            width=args.size,
            num_inference_steps=args.steps,
            guidance_scale=5.0,
            generator=torch.Generator(device="xpu").manual_seed(seed),
        )
        start = time.perf_counter()
        outputs = omni.generate({"prompt": "A red fox in fresh snow, cinematic", "negative_prompt": ""}, sampling)
        times.append(time.perf_counter() - start)
        print(f"[e2e] request {index + 1} seed {seed}: {times[-1]:.2f} s", flush=True)
        if args.save:
            output = outputs[0]
            images = getattr(output, "images", None) or output.request_output.images
            images[0].save(f"{args.save}_seed{seed}.png")
        if index == 0:
            time.sleep(args.idle)
    done.set()
    print(f"[e2e] peak device memory {(total - min_free[0]) / 2**30:.2f} GiB of {total / 2**30:.2f} GiB", flush=True)
    print("[e2e] " + json.dumps({"size": args.size, "request_s": [round(t, 2) for t in times]}), flush=True)
    omni.close() if hasattr(omni, "close") else None


if __name__ == "__main__":
    main()
