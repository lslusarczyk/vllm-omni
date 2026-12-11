---
name: torch-tweak-perf-report
description: >-
  Measures Torch Tweak inside vLLM-Omni diffusion stages on Intel XPU against eager and torch.compile, and
  publishes the results as a PERFORMANCE.md report with figures, logs and reproduction scripts on an evidence
  branch. Use when the user asks to benchmark the Torch Tweak integration, refresh or extend this report with
  other models, GPUs, a newer Torch Tweak or a newer vLLM-Omni, or reproduce its numbers.
---

# Measure and publish Torch Tweak performance in vLLM-Omni

The reference run lives in `benchmarks/diffusion/torch_tweak/` on the evidence branch:

| Path | Content |
|---|---|
| `harness/bench_tt.py` | Starts one offline `vllm_omni.Omni` in one mode and times its requests. |
| `harness/run_matrix.py` | Runs every case of a case file in four processes and appends to `results.jsonl`. |
| `harness/make_samples.py` | Turns saved outputs into PNG previews, on CPU. |
| `harness/report.py` | Fills the generated blocks of `PERFORMANCE.md` and draws `figures/`. |
| `cases/*.json` | The cases per GPU. |
| `results/<gpu>/` | `results.jsonl` and `logs/<case>/<mode>.log`. |
| `figures/` | SVG figures, sample sheets, `samples/<gpu>/<case>/<mode>.png`. |
| `build/` | The Torch Tweak wheel or its version, checksums, and its commit list. |
| `PERFORMANCE.md` | The report: hand-written prose around generated blocks. |

Read the existing `PERFORMANCE.md` before you start.
A new run writes a new report in the same form.

## Ask first

- **Torch Tweak.** The user names where it comes from: a released version, a wheel, or a commit or branch to build.
  When the user names nothing, install the latest `torch-tweak` from PyPI.
  Never measure an editable install of a dirty tree.
- **vLLM-Omni.** The user names the revision, usually the head of the integration pull request.
  When the user names nothing, use the current upstream `main` if it has `vllm_omni/diffusion/torch_tweak.py`.
  Otherwise ask.
- **Hardware.** The user names the GPUs and the hosts that carry them.
  Never assume a host or a GPU the user did not name.
- **Models and time budget.** A case takes 2 to 30 minutes; long video cases take over an hour.
  Agree on the case list before the run.
- **Where to publish.** Results go to a separate evidence branch on the user's fork.
  Never push them to the pull request branch, and never change the pull request without the user's consent.

## Host safety

- Never run anything on an integrated GPU.
  Check device names in the runtime you use before every run:
  `python -c "import torch; [print(i, torch.xpu.get_device_name(i)) for i in range(torch.xpu.device_count())]"`.
  Restrict every process with `ZE_AFFINITY_MASK=<discrete index>`.
  In a container, map only the render node of the discrete GPU.
  `bench_tt.py` prints the device name at the top of every log; check it.
- Run one GPU job per card at a time and nothing else on that card.
  Peak memory is read device-wide, so another job corrupts it.
- Check `free -g` before large runs. Keep caches out of a RAM-backed `/tmp`.
- Never kill processes by pattern.
  `pkill -f` and `pgrep -f` also match your own shell when the pattern sits in its command line.
  Wait for a run with `while kill -0 <pid>; do sleep 20; done`.
  Stop a process with `kill <pid>`.
- Ask before you use `sudo` on a shared host. Read-only `dmesg` and `py-spy dump` help with hangs.

## Build the environment

Start from the vLLM XPU image that matches the `vllm` pin of the vLLM-Omni revision, for example
`vllm/vllm-openai-xpu:v0.34.0`.
Install vLLM-Omni from a clean checkout of the named revision:

```bash
git worktree add --detach ../omni-perf <revision>
cd ../omni-perf
python -m pip install --no-build-isolation -e . -r requirements/xpu.txt
```

Install Torch Tweak last, so it replaces any version that `requirements/xpu.txt` pulls in:

```bash
python -m pip install -U torch-tweak                              # default: latest release from PyPI
python -m pip install <path>/torch_tweak-<version>-py3-none-any.whl  # a wheel the user named
```

To build a wheel from a commit the user named, use a clean worktree of Torch Tweak:

```bash
git worktree add --detach ../tt-build <commit>
cd ../tt-build && uv build --wheel --out-dir ../tt-dist
```

Use `python -m pip`, not the `pip` script; the image venv's scripts can carry a stale shebang.
Check that `torch` keeps the version of the image after the install.
When pip replaced it, reinstall the image's `torch` and install Torch Tweak with `--no-deps`.
Check what you measure: `python -c "import torch_tweak, vllm, vllm_omni, torch; print(torch_tweak.__version__, vllm.__version__, torch.__version__)"`.

On a second host without the container, copy the image's venv (`/opt/venv`, and `/opt/ucx` if present), set
`LD_LIBRARY_PATH` to its `ucx/lib` and `venv/lib`, and put the vLLM-Omni tree on `PYTHONPATH`.
`pip freeze` must match on all hosts except for host drivers.

Record the environment for the Setup table:
GPU name and PCI address, CPU, host OS and kernel (`uname -r`), container OS, Python, compute runtime, IGC and
Level Zero versions (`dpkg -l | grep -E 'intel-opencl|libigc|libze'`, inside the container when you use one),
and the versions of torch, triton-xpu, vllm, vllm-omni, torch-tweak, openvino, diffusers, transformers and numpy.
Record the versions where the run happens; a container's driver stack differs from the host's.

Copy the wheel, or the PyPI version and its checksum, into `build/`.
For a wheel built from git, write its commit list into `build/`.

## Choose the baselines

Torch Tweak must beat the best that vLLM-Omni offers without it, not only its defaults.
Before the run, list the compile and graph options of the vLLM-Omni revision:

```bash
grep -n -E 'compile|graph|enforce_eager' vllm_omni/diffusion/data.py
```

`bench_tt.py` has one mode per baseline. `run_matrix.py` runs `eager`, `eager2`, `compile` and `tt` by default:

| Mode | Engine options |
|---|---|
| `eager` | `enforce_eager=True` |
| `eager2` | the same in a second process, for the run-to-run noise |
| `compile` | the default: regional `torch.compile` of `_repeated_blocks` with dynamic shapes |
| `compile_full` | `diffusion_compile_granularity="full"`, `diffusion_compile_dynamic=False`: the whole transformer for one shape, as Torch Tweak's Inductor builds it |
| `compile_graph` | `compile` plus `diffusion_use_graph=True`: denoise step graphs over the compiled code |
| `tt` | `additional_config={"torch_tweak": {...}}` |

When the revision adds an option, add a mode for it in `bench_tt.py` and a column in `report.py` (`OMNI_MODES`).
Run every mode on every case.
Do not decide from the code which models support an option: run it and read what the log says.
`diffusion_use_graph` needs `enforce_eager=False`, so it always runs with `torch.compile`.
It is refused with `enforce_eager=True` and ignored by pipelines without a denoise graph runner.
`run_matrix.py` stores what the log reports in the record's `graph` field: `captured`, `unsupported`, `refused`,
`capture failed` or `disabled`, with the reason.

To add modes to cases that already ran, pass `--modes`:

```bash
python run_matrix.py cases/sdxl-<gpu>.json <out> <sha> --modes compile_graph,compile_full
```

It runs only the (case, mode) pairs that have no record and compares their outputs with the saved eager outputs.
For a case that ran twice, run the new modes on the repeat's tag.

Compare costs, not only warm latency.
Static compilation compiles each new shape inside the request that first uses it; report that first request
and the engine startup next to Torch Tweak's idle tuning time.
If a baseline matches Torch Tweak, say so in the summary and name what Torch Tweak still adds.

## Choose cases

Cover what a user of vLLM-Omni serves, and vary what changes the winning backend:

- **Families.** A UNet (SDXL), several DiT transformers (FLUX, Z-Image, SANA), and video (Wan2.1, Wan2.2).
  Prefer models without a gate; note gated models you could not run.
- **Shapes.** A small and a large resolution per model, a non-square one, and for video several frame counts.
  Small requests favor XPU graph; large ones favor Inductor or eager.
- **Request patterns.** One case with several sizes in one process (`"sizes": "512x512,768x768,1024x1024"`).
  One case with few steps, one without CFG (`"guidance": 1.0`).
- **Modules.** The default tunes the main denoiser. One case should also tune a second module
  (`"modules": ["unet", "vae.decode"]`).
  Name the module explicitly when the pipeline's default does not find it.
- **Options.** Quantization through `"omni_extra": {"quantization": "fp8"}`, VAE tiling for long video.
- **Memory.** A case must fit with room for tuning, which adds up to 6 GiB on large transformers.

A case is one JSON object in `cases/<group>-<gpu>.json`.
The keys are listed at the top of `run_matrix.py`.
Use 4 requests for images and 3 for video; the first request of each size is cold and leaves the warm median.

## Run

Copy the harness and the case files out of the tree before the run.
An edit in the tree must not change the cases that have not run yet.

```bash
export ZE_AFFINITY_MASK=<discrete index> EnableLEO=1 PYTHONUNBUFFERED=1
export TORCHINDUCTOR_CACHE_DIR=<persistent dir>
setsid nohup python run_matrix.py cases/sdxl-<gpu>.json <out> <vllm-omni short sha> --stall-min 30 \
  > <out>.out 2>&1 < /dev/null &
```

- `EnableLEO=1` lets OpenVINO run on Battlemage GPUs. Set it before Python starts.
- Set `HF_HUB_OFFLINE=1` once every model is downloaded.
  A download during a run slows eager by up to 20%; repeat such a case.
- `run_matrix.py` gives every case a fresh `TORCH_TWEAK_CACHE_DIR` and skips cases that already have a PSNR line.
  Rerun a case under a new tag such as `<case>-r2` and map it in `REPEATS` in `report.py`.
- `run_matrix.py` stops a hung process.
  It starts every mode in its own process group and stops the group when the process runs longer than
  `--timeout-min` (180 by default, `"timeout_min"` per case) or its log does not grow for `--stall-min`
  (30 by default).
  Before it stops the group, it writes the `py-spy` stacks of every process to `<mode>.stack.txt`.
  The record in `results.jsonl` gets a `timeout` field, and `report.py` shows it with a link to the stacks.
  Raise `--stall-min` when one request or one backend build can run silent for longer.
- Install `py-spy` in the run's environment so the stacks are written.
  With `kernel.yama.ptrace_scope` 1, `py-spy` cannot read the worker processes; the stack file then holds the
  error.
  Ask the user before you dump them with `sudo`.
- A wait inside Level Zero after an engine reset or out-of-resources error never returns.
  When a process survives SIGKILL, `run_matrix.py` exits, because the process can still hold the GPU.
  Save `dmesg`, check that the GPU works, and only then resume; the run continues at the stopped case.
- Still read every log while the run goes; a timeout only bounds the time a hang costs.
- A failure of the model, a backend or the driver is a result and stays in the report.
  A failure of the harness is a bug: fix it, and run that case again.
- On a small GPU, a model that fails in eager at startup does not fit. Record it, drop it from that GPU.

The harness reads these log lines.
When their wording changes, the harness misses tunes or candidates:

- vLLM-Omni: `Torch Tweak tuned a shape of <module> in <s> s. <n> shapes wait` and `Torch Tweak stops tuning`.
- Torch Tweak: `🤖 backend: `, `profiled - throughput: `, `backend failed: `, `✅ Selected `.

Check the first `tt` log of a run: `selected` and `candidates` in `results.jsonl` must not be empty.

## Report

1. Copy `results.jsonl` and the logs to `results/<gpu>/`, and the case files to `cases/`.
   Drop the saved `.npy` outputs; keep the PNG previews.
2. Make the previews on CPU, never on a GPU of the run:
   `ONEAPI_DEVICE_SELECTOR=opencl:cpu python harness/make_samples.py <out> figures/samples/<gpu>`.
3. Update the constants at the top of `report.py`: `GPUS`, `FAMILIES`, `REPEATS`, `UNRECORDED_FAILURES`,
   `FAILURE_NOTES` and `SAMPLE_NOTES`.
4. Generate the tables and figures:

   ```bash
   cd benchmarks/diffusion/torch_tweak
   uv run -q --no-project --with matplotlib --with pillow python harness/report.py --root .
   ```

   `report.py` overwrites only the text between `<!-- BEGIN name -->` and `<!-- END name -->`.
5. Look at every figure.
   Render the SVG files to PNG and open them, and open the sample sheets:
   `uv run --no-project --with cairosvg python -c "import cairosvg; cairosvg.svg2png(url='figures/x.svg', write_to='x.png', background_color='white')"`.
   An all-white or garbled preview means a wrong value range or axis order in `make_samples.py`.
6. Write the prose outside the blocks, in the order of the existing report:
   abstract, Summary, Which backend wins, Torch Tweak against torch.compile, Cost of tuning, Output quality,
   Memory, Where it fails, Method, Setup, Reproduce, Limitations, Repeated runs, Results per case.

### Rules for the prose

- Every number in the prose comes from a table, and every claim names its table or figure.
  Recompute ranges, means and counts from `results.jsonl` before you write them.
- Credit speedups to the backends. Torch Tweak measures them and selects one.
  Write "Inductor runs Wan2.1 1.39x faster than eager", not "Torch Tweak makes Wan2.1 1.39x faster".
- Keep the sentence "Performance varies by use, configuration and other factors."
- Attribute a gap between Torch Tweak and `torch.compile` with a measured mode, not with a reading of the code.
  Name the vLLM-Omni option that closes or does not close the gap.
- Explain a surprising selection from the code, not from a guess.
  For example, `HighestThroughputStrategy` keeps eager unless a backend reaches `min_speedup` (1.01) times its throughput.
  When you cannot find the cause, say so.
- State what blocks serving: the engine tunes one module and shape at a time on its own thread, and a request
  waits until that shape is done.
- Report failures in "Where it fails", with the error, the logs and the issue that tracks each one.
- List the limits of the run: number of requests, single runs, run-to-run noise, overlaps, models that did not fit.

### Rules for figures and images

- **Show every option on every case.**
  The vLLM-Omni options figure has one bar per mode and case.
  A case where an option did not engage shows no bar and the reason from the log, such as
  `graph unsupported, so it runs as torch.compile`.
- **Explain every empty place.**
  A sample cell, bar, or table cell without data must say why: `not run`, `failed`, the issue key, or where the
  value lives instead.
  Write the reason inside the image (`SAMPLE_NOTES` in `report.py`) and in the caption.
- Number every figure and table, and give each a caption that says what is measured and what 1.0 or 60 dB means.
- **Put the strongest baseline in the summary.**
  The speedup figures and Table 1 at the top show eager as the line at 1.0, and as bars the default
  `torch.compile`, the fastest other vLLM-Omni option, and Torch Tweak, with the selected backend in the label.
  In this run the fastest other option was `compile_full`.
  If another option is faster on the next revision, show that one instead.
  Say in the caption that eager and every `torch.compile` mode run inside vLLM-Omni, and name the option.
- **Name the selected backend at every Torch Tweak speedup bar**, in every figure, not only the summary.
  Use `tt_bar_label` in `report.py`, and say in each caption that the label names the selected backend.
- **Update the whole report when you add a mode.**
  A new mode changes the summary, the abstract and the conclusions, not only its own section.
  Regenerate every figure and table and reread the report from the top.
- Leave out of the Torch Tweak quality statistics the first request of each size; it runs in eager before tuning.
- Eager is not deterministic on these GPUs. Compare Torch Tweak to the spread of a second eager process, not to zero.

## How to read the numbers

- Latency is the wall time of `Omni.generate`, text encoding and VAE included.
- The warm median covers every request after the first of each size.
- The eager baseline is the faster of the two eager processes.
- `torch.compile` is vLLM-Omni's regional compile of `_repeated_blocks` with dynamic shapes.
  A model without `_repeated_blocks` runs eager in that mode.
- Peak memory is total minus the lowest free memory, sampled every 50 ms, device-wide.
  The peak after tuning starts after the first request of each size.
- Tune time is the per-shape time from the vLLM-Omni log; the engine serves nothing during it.

## File issues

A hang, a crash or a wrongly rejected backend gets its own issue when the user asks for one.
Give the next agent everything to reproduce it: versions, the case JSON, the exact command, the log, the stack
dump, `dmesg`, and the smallest snippet that shows it.
Link the issue from "Where it fails" and from the figures that show the failure.

## Publish

- Scan for secrets before the commit: `rg -n -i 'bearer|token=|password|ghp_|hf_[A-Za-z0-9]{20}'`.
- Keep files under 50 MB; drop raw `.npy` outputs.
- Sign every commit: `git commit -s`.
- Push the evidence branch to the user's fork only, for example
  `git push git@github.com:<user>/vllm-omni.git <branch>:<branch>`.
- Link the report from the root `README.md` of the evidence branch.
- Open the pushed `PERFORMANCE.md` on GitHub and check that every figure renders and every link resolves.
  GitHub caches images; reload without the cache before you conclude a figure is stale.
