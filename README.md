# Evidence for vllm-project/vllm-omni#9837

[`benchmarks/diffusion/torch_tweak/PERFORMANCE.md`](benchmarks/diffusion/torch_tweak/PERFORMANCE.md) is the
performance report at `ae6d44263`: 35 cases on the Arc Pro B70 and the Arc B580, with logs, harness and
figures.
[`.claude/skills/torch-tweak-perf-report/SKILL.md`](.claude/skills/torch-tweak-perf-report/SKILL.md) describes how to repeat the run with another Torch Tweak or vLLM-Omni.
The sections below hold the earlier SDXL evidence.

SDXL base 1.0, 20 steps, guidance 5.0, prompt "A red fox in fresh snow, cinematic", seeds 42 to 45.

- `b70/`, `b580/`: matched run on b9f071689 with `harness/run_evidence.sh <dir> <sha> 512 1024`.
  Each log records the SHA, device, arguments, request times, and peak device memory.
  `psnr_*.log` compares every image with the first eager run.
- `b580-openvino-3e18785e2/`: B580 with `EnableLEO=1`; OpenVINO fails with `OpConversionFailure`, tune 21.7 s.
- `b70-cold-3e18785e2/`: cold-cache B70 tune (128.8 s) and restore after restart (1.5 s).
- `cpu-suite/`: `tests/diffusion` on CPU for the branch and for `main` ea2941630.
- `montage_b70_512_seed44.png`: eager, eager rerun, torch.compile, Torch Tweak.
