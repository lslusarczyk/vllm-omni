# Torch Tweak in vLLM-Omni diffusion on Intel Arc

This report measures [vllm-project/vllm-omni#9837](https://github.com/vllm-project/vllm-omni/pull/9837) at
`ae6d44263`.
The pull request lets a diffusion stage hand its modules to Torch Tweak.
Torch Tweak tunes each module and input shape while the engine is idle.
It measures XPU graph, TorchInductor, OpenVINO and eager PyTorch, checks each output against eager, and keeps
the fastest backend that passes.

We ran 24 cases on an Arc Pro B70 and 11 on an Arc B580.
They cover seven models from six families, image and video, 512x512 to 1280x704 with 121 frames, and one case with three
sizes in one process.
Every case runs eager, eager again, `torch.compile` and Torch Tweak, each in its own process.
Every case also runs two other vLLM-Omni options: the whole transformer compiled for one shape, and denoise step
graphs over `torch.compile`.

On the B70, the geometric mean speedup over eager is 1.16x with Torch Tweak and 1.13x with `torch.compile`
(Table 1).
On the B580 it is 1.07x with Torch Tweak and 0.99x with `torch.compile`.
No Torch Tweak case is slower than eager by more than 1%.
The speedups come from the backends.
Torch Tweak only chooses among them.

vLLM-Omni already reaches the transformer speedups without Torch Tweak.
With `diffusion_compile_granularity="full"` and `diffusion_compile_dynamic=False`, it compiles the whole
transformer for one shape, as Torch Tweak's Inductor does.
Its geometric mean is 1.17x on the B70, equal to Torch Tweak, and it is within 1% of Torch Tweak on every
transformer case that Torch Tweak tunes (Table 3).
That option compiles each new shape inside a request, which adds 10 s to 30 s to the first request of that shape.
Torch Tweak keeps two gains the option does not have: XPU graph on SDXL at 512x512, 1.27x to 1.30x against
1.11x to 1.15x, and eager instead of a slower compiled UNet at 768x768 and above.
On the B580, where only SDXL fits, that gives 1.07x against 1.03x.

Denoise step graphs engage only for Wan2.1, Wan2.2 and Z-Image, and change their latency by less than 1%.

Torch Tweak loses to `torch.compile` in two cases, Z-Image 512 and 1024, where its correctness check rejects
the Inductor build ([SPJT-637](https://jira.devtools.intel.com/browse/SPJT-637)).
It hangs the GPU in one case on the B580 ([SPJT-636](https://jira.devtools.intel.com/browse/SPJT-636)).
Tuning takes 18 s to 715 s per case, and the stage serves no request while it tunes a shape.

Performance varies by use, configuration and other factors.

## Contents

- [Summary](#summary)
- [Which backend wins](#which-backend-wins)
- [Torch Tweak against torch.compile](#torch-tweak-against-torchcompile)
- [Other vLLM-Omni compile options](#other-vllm-omni-compile-options)
- [Cost of tuning](#cost-of-tuning)
- [Output quality](#output-quality)
- [Memory](#memory)
- [Where it fails](#where-it-fails)
- [Method](#method)
- [Setup](#setup)
- [Reproduce](#reproduce)
- [Limitations](#limitations)
- [Repeated runs](#repeated-runs)
- [Results per case](#results-per-case)

## Summary

![Speedup over eager on the Arc Pro B70](figures/speedup-b70.svg)

*Figure 1. Warm request latency of eager divided by the warm latency of each mode on the Arc Pro B70.
Eager and both `torch.compile` modes run inside vLLM-Omni; the line at 1.0 is eager.
Gray is the default regional `torch.compile`; orange compiles the whole transformer for one shape
([Other vLLM-Omni compile options](#other-vllm-omni-compile-options)).
`sdxl-1024-unet-vae` tunes the UNet and the VAE with Torch Tweak only.
The label names the backend Torch Tweak selected.
Above 1.0 is faster than eager.*

![Speedup over eager on the Arc B580](figures/speedup-b580.svg)

*Figure 2. The same on the Arc B580.
SANA-Video and Wan do not fit in its 12 GB.*

*Table 1. Warm median latency per request in seconds.
The eager column is the faster of two eager processes.
Speedups over eager are in parentheses.
Full static is `diffusion_compile_granularity="full"` with `diffusion_compile_dynamic=False`.
Tune is the idle time Torch Tweak spent per module and shape.*

<!-- BEGIN summary -->
**Arc Pro B70**

| Case | Model | Input | Steps | Eager s | torch.compile s | Full static s | Torch Tweak s | Selected | Tune s |
|---|---|---|---|---|---|---|---|---|---|
| [sdxl-512](#sdxl-512) | SDXL base 1.0 | 512x512 | 20 | 1.766 | 1.613 (1.09x) | 1.562 (1.13x) | 1.370 (**1.29x**) | XPU graph | 18 |
| [sdxl-768](#sdxl-768) | SDXL base 1.0 | 768x768 | 20 | 2.332 | 2.580 (0.90x) | 2.516 (0.93x) | 2.302 (**1.01x**) | XPU graph | 20 |
| [sdxl-832x1216](#sdxl-832x1216) | SDXL base 1.0 | 832x1216 | 20 | 3.695 | 3.887 (0.95x) | 3.808 (0.97x) | 3.681 (**1.00x**) | Eager | 116 |
| [sdxl-1344x768](#sdxl-1344x768) | SDXL base 1.0 | 1344x768 | 20 | 3.735 | 3.896 (0.96x) | 3.759 (0.99x) | 3.756 (**0.99x**) | Eager | 109 |
| [sdxl-1024](#sdxl-1024) | SDXL base 1.0 | 1024x1024 | 20 | 3.763 | 3.903 (0.96x) | 3.885 (0.97x) | 3.689 (**1.02x**) | XPU graph | 22 |
| [sdxl-1024-cfg1](#sdxl-1024-cfg1) | SDXL base 1.0 | 1024x1024 | 20 | 1.959 | 2.051 (0.96x) | 2.003 (0.98x) | 1.942 (**1.01x**) | XPU graph | 24 |
| [sdxl-1024-unet-vae](#sdxl-1024-unet-vae) | SDXL base 1.0 | 1024x1024 | 20 | 3.760 | - | not run | 3.694 (**1.02x**) | Eager, XPU graph | 22 + 49 |
| [sdxl-512-4steps](#sdxl-512-4steps) | SDXL base 1.0 | 512x512 | 4 | 0.408 | 0.376 (1.09x) | 0.366 (1.11x) | 0.334 (**1.22x**) | XPU graph | 19 |
| [sdxl-mixed-512-768-1024 @ 512x512](#sdxl-mixed-512-768-1024) | SDXL base 1.0 | 512x512 | 20 | 1.745 | 1.594 (1.09x) | 1.563 (1.12x) | 1.371 (**1.27x**) | XPU graph | 18 + 182 + 12 |
| [sdxl-mixed-512-768-1024 @ 768x768](#sdxl-mixed-512-768-1024) | SDXL base 1.0 | 768x768 | 20 | 2.337 | 2.595 (0.90x) | 2.531 (0.92x) | 2.290 (**1.02x**) | XPU graph | 18 + 182 + 12 |
| [sdxl-mixed-512-768-1024 @ 1024x1024](#sdxl-mixed-512-768-1024) | SDXL base 1.0 | 1024x1024 | 20 | 3.769 | 3.926 (0.96x) | 3.792 (0.99x) | 3.697 (**1.02x**) | XPU graph | 18 + 182 + 12 |
| [klein-512](#klein-512) | FLUX.2 klein 4B | 512x512 | 4 | 0.579 | 0.520 (1.11x) | 0.521 (1.11x) | 0.519 (**1.12x**) | Inductor | 48 |
| [klein-1360x768](#klein-1360x768) | FLUX.2 klein 4B | 1360x768 | 4 | 1.904 | 1.678 (1.13x) | 1.671 (1.14x) | 1.678 (**1.13x**) | Inductor | 61 |
| [klein-1024](#klein-1024) | FLUX.2 klein 4B | 1024x1024 | 4 | 1.897 | 1.667 (1.14x) | 1.663 (1.14x) | 1.665 (**1.14x**) | Inductor | 64 |
| [schnell-fp8-1024](#schnell-fp8-1024) | FLUX.1 schnell, FP8 | 1024x1024 | 4 | 3.993 | 3.451 (1.16x) | 3.417 (1.17x) | 3.423 (**1.17x**) | Inductor | 116 |
| [zimage-512](#zimage-512) | Z-Image Turbo | 512x512 | 9 | 1.758 | 1.244 (1.41x) | 1.238 (1.42x) | 1.754 (**1.00x**) | Eager | 60 |
| [zimage-720x1280](#zimage-720x1280) | Z-Image Turbo | 1280x720 | 9 | 6.457 | 4.184 (1.54x) | 4.122 (1.57x) | 4.134 (**1.56x**) | Inductor | 111 |
| [zimage-1024](#zimage-1024) | Z-Image Turbo | 1024x1024 | 9 | 7.294 | 4.740 (1.54x) | 4.671 (1.56x) | 7.307 (**1.00x**) | Eager | 92 |
| [wan22-5b-480x832-49f](#wan22-5b-480x832-49f) | Wan2.2 TI2V 5B | 832x480, 49 frames | 20 | 36.8 | 28.5 (1.29x) | 28.0 (1.32x) | 28.0 (**1.32x**) | Inductor | 80 |
| [wan22-5b-704x1280-33f](#wan22-5b-704x1280-33f) | Wan2.2 TI2V 5B | 1280x704, 33 frames | 20 | 59.0 | 46.7 (1.26x) | 45.9 (1.29x) | 45.7 (**1.29x**) | Inductor | 108 |
| [wan22-5b-704x1280-121f](#wan22-5b-704x1280-121f) | Wan2.2 TI2V 5B | 1280x704, 121 frames | 20 | 279.5 | 237.9 (1.17x) | 234.4 (1.19x) | 234.2 (**1.19x**) | Inductor | 383 |
| [wan-256x448-17f](#wan-256x448-17f) | Wan2.1 T2V 1.3B | 448x256, 17 frames | 20 | 4.835 | 3.476 (1.39x) | 3.372 (1.43x) | 3.376 (**1.43x**) | Inductor | 41 |
| [wan-480x832-33f](#wan-480x832-33f) | Wan2.1 T2V 1.3B | 832x480, 33 frames | 20 | 42.5 | 31.3 (1.36x) | 30.5 (1.39x) | 30.5 (**1.39x**) | Inductor | 93 |
| [wan-480x832-81f](#wan-480x832-81f) | Wan2.1 T2V 1.3B | 832x480, 81 frames | 20 | 139.9 | 115.2 (1.21x) | 113.2 (1.24x) | 112.7 (**1.24x**) | Inductor | 228 |
| [sana-480x832-33f](#sana-480x832-33f) | SANA-Video 2B 480p | 832x480, 33 frames | 20 | 45.8 | 45.8 (1.00x) | 34.9 (1.31x) | 34.8 (**1.31x**) | Inductor | 245 |
| [sana-480x832-81f](#sana-480x832-81f) | SANA-Video 2B 480p | 832x480, 81 frames | 20 | 107.9 | 107.8 (1.00x) | 82.9 (1.30x) | 83.3 (**1.29x**) | Inductor | 715 |
| **Geometric mean** | | | | | **1.13x** over 25 rows | **1.17x** over 25 rows | **1.16x** over 26 rows | Torch Tweak over torch.compile: **1.03x** | |

**Arc B580**

| Case | Model | Input | Steps | Eager s | torch.compile s | Full static s | Torch Tweak s | Selected | Tune s |
|---|---|---|---|---|---|---|---|---|---|
| [sdxl-512](#sdxl-512) | SDXL base 1.0 | 512x512 | 20 | 1.978 | 1.853 (1.07x) | 1.783 (1.11x) | 1.574 (**1.26x**) | XPU graph | 21 |
| [sdxl-768](#sdxl-768) | SDXL base 1.0 | 768x768 | 20 | 3.061 | 3.240 (0.94x) | 3.094 (0.99x) | 3.019 (**1.01x**) | XPU graph | 24 |
| [sdxl-832x1216](#sdxl-832x1216) | SDXL base 1.0 | 832x1216 | 20 | 4.957 | 5.057 (0.98x) | 4.939 (1.00x) | 4.962 (**1.00x**) | Eager | 131 |
| [sdxl-1344x768](#sdxl-1344x768) | SDXL base 1.0 | 1344x768 | 20 | 4.904 | 4.973 (0.99x) | 4.821 (1.02x) | 4.813 (**1.02x**) | Inductor | 125 |
| [sdxl-1024](#sdxl-1024) | SDXL base 1.0 | 1024x1024 | 20 | 4.761 | 4.945 (0.96x) | 4.806 (0.99x) | 4.759 (**1.00x**) | Eager | 121 |
| [sdxl-1024-cfg1](#sdxl-1024-cfg1) | SDXL base 1.0 | 1024x1024 | 20 | 2.495 | 2.582 (0.97x) | 2.523 (0.99x) | 2.497 (**1.00x**) | Eager | 25 |
| [sdxl-1024-unet-vae](#sdxl-1024-unet-vae) | SDXL base 1.0 | 1024x1024 | 20 | 4.752 | - | not run | [failed](#where-it-fails) | - | - |
| [sdxl-512-4steps](#sdxl-512-4steps) | SDXL base 1.0 | 512x512 | 4 | 0.458 | 0.441 (1.04x) | 0.427 (1.07x) | 0.386 (**1.19x**) | XPU graph | 21 |
| [sdxl-mixed-512-768-1024 @ 512x512](#sdxl-mixed-512-768-1024) | SDXL base 1.0 | 512x512 | 20 | 2.060 | 1.856 (1.11x) | 1.789 (1.15x) | 1.587 (**1.30x**) | Eager, XPU graph | 22 + 220 + 14 |
| [sdxl-mixed-512-768-1024 @ 768x768](#sdxl-mixed-512-768-1024) | SDXL base 1.0 | 768x768 | 20 | 3.080 | 3.248 (0.95x) | 3.108 (0.99x) | 3.025 (**1.02x**) | Eager, XPU graph | 22 + 220 + 14 |
| [sdxl-mixed-512-768-1024 @ 1024x1024](#sdxl-mixed-512-768-1024) | SDXL base 1.0 | 1024x1024 | 20 | 4.768 | 4.970 (0.96x) | 4.816 (0.99x) | 4.783 (**1.00x**) | Eager, XPU graph | 22 + 220 + 14 |
| [sana-480x832-33f](#sana-480x832-33f) | SANA-Video 2B 480p | 832x480, 33 frames | 20 | failed | failed | failed | failed | | |
| [sana-480x832-81f](#sana-480x832-81f) | SANA-Video 2B 480p | 832x480, 81 frames | 20 | failed | failed | failed | failed | | |
| **Geometric mean** | | | | | **0.99x** over 10 rows | **1.03x** over 10 rows | **1.07x** over 10 rows | Torch Tweak over torch.compile: **1.08x** | |
<!-- END summary -->

The results fall into four groups.

- **Small UNet requests.**
  SDXL at 512x512 runs 1.19x to 1.30x faster with XPU graph on both GPUs.
  Replaying a graph removes the host launch cost that dominates at this size.
- **Large UNet requests.**
  SDXL at 768x768 and above stays within 2% of eager.
  The GPU is busy enough that no backend helps, and `torch.compile` is 1% to 10% slower than eager.
- **Transformers.**
  FLUX.2 klein, FLUX.1 schnell FP8, Z-Image at 1280x720, Wan2.1, Wan2.2 and SANA-Video select Inductor.
  They run 1.12x to 1.56x faster.
- **Rejected builds.**
  Z-Image at 512x512 and 1024x1024 stays on eager because the correctness check rejects Inductor.
  `torch.compile` reaches 1.41x and 1.54x on the same cases.

## Which backend wins

*Table 2. Backend selected per tuned module and shape.*

<!-- BEGIN backends -->
| GPU | XPU graph | Inductor | OpenVINO | Eager | Shapes tuned |
|---|---|---|---|---|---|
| Arc Pro B70 | 9 | 13 | 0 | 5 | 27 |
| Arc B580 | 5 | 1 | 0 | 5 | 11 |
<!-- END backends -->

A backend wins over eager only when it measures at least 1.01 times the eager throughput.
An XPU graph that is not faster than eager still holds its memory pool.

XPU graph wins every SDXL UNet shape on the B70 except 832x1216 and 1344x768.
At those two shapes it measures 0.5% and 0.8% above eager, below the threshold, and eager is kept.
On the B580, eager is kept at 832x1216 and at 1024x1024 for the same reason.

Inductor wins every transformer shape that passes the correctness check.
It wins one UNet shape, 1344x768 on the B580, by 1.1% in tuning and 2% in serving.

OpenVINO never wins.
It fails to convert the SDXL UNet, the Wan and Z-Image transformers, and both FLUX transformers.
On SANA-Video and the SDXL VAE decoder it converts but returns NaN (Table 7).
OpenVINO support in Torch Tweak needs work before it adds value here.

## Torch Tweak against torch.compile

Both modes use Inductor, but they compile different graphs.
vLLM-Omni compiles each repeated transformer block with dynamic shapes.
Torch Tweak compiles the whole module for one static shape.

Where both use Inductor, Torch Tweak is 0% to 3% faster (Table 1).
The next section shows that the difference is the graph that Inductor compiles: vLLM-Omni's full, static
compilation closes it.
Where vLLM-Omni has no repeated blocks to compile, `torch.compile` runs eager.
SANA-Video is such a model: `torch.compile` gives 1.00x and Torch Tweak gives 1.29x to 1.31x.
On SDXL, regional compilation is 1% to 10% slower than eager at 768x768 and above.
Torch Tweak keeps eager or XPU graph there.

`torch.compile` also costs startup time.
On the B580, its engine takes 37 s to 261 s to start, against 7 s to 9 s for eager and Torch Tweak
([Results per case](#results-per-case)).

## Other vLLM-Omni compile options

vLLM-Omni has two options that speed up the same models without Torch Tweak.
We ran both on every case where eager runs.

- **Full and static compilation.**
  `diffusion_compile_granularity="full"` compiles the whole transformer or UNet instead of its repeated blocks.
  `diffusion_compile_dynamic=False` compiles it for one shape.
- **Denoise step graphs.**
  `diffusion_use_graph=True` records one denoise step as an XPU graph and replays it for the later steps.
  It needs `enforce_eager=False`, so it always runs over `torch.compile`.
  With `enforce_eager=True` it is refused
  ([`graph-enforce-eager.log`](results/b70/logs/zimage-720x1280/graph-enforce-eager.log)).

![vLLM-Omni compile options on the Arc Pro B70](figures/omni-options-b70.svg)

*Figure 3. Speedup over eager of `torch.compile`, full and static compilation, `torch.compile` with denoise
graphs, and Torch Tweak on the Arc Pro B70.
The Torch Tweak label names the backend it selected.
A missing green bar means the pipeline has no denoise graph runner; the log says why, and that run measured
`torch.compile` again.*

![vLLM-Omni compile options on the Arc B580](figures/omni-options-b580.svg)

*Figure 4. The same on the Arc B580.*

*Table 3. Warm median latency in seconds and speedup over eager.
Graph is what the stage log reports for `diffusion_use_graph`: the number of captured graphs, or why it did
not engage.*

<!-- BEGIN omni_options -->
**Arc Pro B70**

| Case | Graph | Eager s | torch.compile s | torch.compile, full and static s | torch.compile + graph s | Torch Tweak s |
|---|---|---|---|---|---|---|
| [sdxl-512](#sdxl-512) | unsupported | 1.766 | 1.613 (1.09x) | 1.562 (1.13x) | 1.585 (1.11x) | 1.370 (1.29x) |
| [sdxl-768](#sdxl-768) | unsupported | 2.332 | 2.580 (0.90x) | 2.516 (0.93x) | 2.578 (0.90x) | 2.302 (1.01x) |
| [sdxl-832x1216](#sdxl-832x1216) | unsupported | 3.695 | 3.887 (0.95x) | 3.808 (0.97x) | 3.880 (0.95x) | 3.681 (1.00x) |
| [sdxl-1344x768](#sdxl-1344x768) | unsupported | 3.735 | 3.896 (0.96x) | 3.759 (0.99x) | 3.903 (0.96x) | 3.756 (0.99x) |
| [sdxl-1024](#sdxl-1024) | unsupported | 3.763 | 3.903 (0.96x) | 3.885 (0.97x) | 3.921 (0.96x) | 3.689 (1.02x) |
| [sdxl-1024-cfg1](#sdxl-1024-cfg1) | unsupported | 1.959 | 2.051 (0.96x) | 2.003 (0.98x) | 2.032 (0.96x) | 1.942 (1.01x) |
| [sdxl-512-4steps](#sdxl-512-4steps) | unsupported | 0.408 | 0.376 (1.09x) | 0.366 (1.11x) | 0.371 (1.10x) | 0.334 (1.22x) |
| [sdxl-mixed-512-768-1024 @ 512x512](#sdxl-mixed-512-768-1024) | unsupported | 1.745 | 1.594 (1.09x) | 1.563 (1.12x) | 1.610 (1.08x) | 1.371 (1.27x) |
| [sdxl-mixed-512-768-1024 @ 768x768](#sdxl-mixed-512-768-1024) | unsupported | 2.337 | 2.595 (0.90x) | 2.531 (0.92x) | 2.588 (0.90x) | 2.290 (1.02x) |
| [sdxl-mixed-512-768-1024 @ 1024x1024](#sdxl-mixed-512-768-1024) | unsupported | 3.769 | 3.926 (0.96x) | 3.792 (0.99x) | 3.929 (0.96x) | 3.697 (1.02x) |
| [klein-512](#klein-512) | unsupported | 0.579 | 0.520 (1.11x) | 0.521 (1.11x) | 0.519 (1.12x) | 0.519 (1.12x) |
| [klein-1360x768](#klein-1360x768) | unsupported | 1.904 | 1.678 (1.13x) | 1.671 (1.14x) | 1.679 (1.13x) | 1.678 (1.13x) |
| [klein-1024](#klein-1024) | unsupported | 1.897 | 1.667 (1.14x) | 1.663 (1.14x) | 1.678 (1.13x) | 1.665 (1.14x) |
| [schnell-fp8-1024](#schnell-fp8-1024) | unsupported | 3.993 | 3.451 (1.16x) | 3.417 (1.17x) | 3.456 (1.16x) | 3.423 (1.17x) |
| [zimage-512](#zimage-512) | captured 2 | 1.758 | 1.244 (1.41x) | 1.238 (1.42x) | 1.241 (1.42x) | 1.754 (1.00x) |
| [zimage-720x1280](#zimage-720x1280) | captured 2 | 6.457 | 4.184 (1.54x) | 4.122 (1.57x) | 4.161 (1.55x) | 4.134 (1.56x) |
| [zimage-1024](#zimage-1024) | captured 2 | 7.294 | 4.740 (1.54x) | 4.671 (1.56x) | 4.725 (1.54x) | 7.307 (1.00x) |
| [wan22-5b-480x832-49f](#wan22-5b-480x832-49f) | captured 2 | 36.8 | 28.5 (1.29x) | 28.0 (1.32x) | 28.6 (1.29x) | 28.0 (1.32x) |
| [wan22-5b-704x1280-33f](#wan22-5b-704x1280-33f) | captured 2 | 59.0 | 46.7 (1.26x) | 45.9 (1.29x) | 46.8 (1.26x) | 45.7 (1.29x) |
| [wan22-5b-704x1280-121f](#wan22-5b-704x1280-121f) | captured 2 | 279.5 | 237.9 (1.17x) | 234.4 (1.19x) | 238.5 (1.17x) | 234.2 (1.19x) |
| [wan-256x448-17f](#wan-256x448-17f) | captured 2 | 4.835 | 3.476 (1.39x) | 3.372 (1.43x) | 3.460 (1.40x) | 3.376 (1.43x) |
| [wan-480x832-33f](#wan-480x832-33f) | captured 2 | 42.5 | 31.3 (1.36x) | 30.5 (1.39x) | 31.2 (1.36x) | 30.5 (1.39x) |
| [wan-480x832-81f](#wan-480x832-81f) | captured 2 | 139.9 | 115.2 (1.21x) | 113.2 (1.24x) | 115.4 (1.21x) | 112.7 (1.24x) |
| [sana-480x832-33f](#sana-480x832-33f) | unsupported | 45.8 | 45.8 (1.00x) | 34.9 (1.31x) | 45.9 (1.00x) | 34.8 (1.31x) |
| [sana-480x832-81f](#sana-480x832-81f) | unsupported | 107.9 | 107.8 (1.00x) | 82.9 (1.30x) | 107.8 (1.00x) | 83.3 (1.29x) |

Geometric mean over all rows (25): torch.compile 1.13x, full and static 1.17x, with graph 1.13x, Torch Tweak 1.17x.  
Geometric mean over rows where a graph was captured (9): torch.compile 1.35x, full and static 1.37x, with graph 1.35x, Torch Tweak 1.26x.  

**Arc B580**

| Case | Graph | Eager s | torch.compile s | torch.compile, full and static s | torch.compile + graph s | Torch Tweak s |
|---|---|---|---|---|---|---|
| [sdxl-512](#sdxl-512) | unsupported | 1.978 | 1.853 (1.07x) | 1.783 (1.11x) | 1.848 (1.07x) | 1.574 (1.26x) |
| [sdxl-768](#sdxl-768) | unsupported | 3.061 | 3.240 (0.94x) | 3.094 (0.99x) | 3.240 (0.94x) | 3.019 (1.01x) |
| [sdxl-832x1216](#sdxl-832x1216) | unsupported | 4.957 | 5.057 (0.98x) | 4.939 (1.00x) | 5.051 (0.98x) | 4.962 (1.00x) |
| [sdxl-1344x768](#sdxl-1344x768) | unsupported | 4.904 | 4.973 (0.99x) | 4.821 (1.02x) | 4.969 (0.99x) | 4.813 (1.02x) |
| [sdxl-1024](#sdxl-1024) | unsupported | 4.761 | 4.945 (0.96x) | 4.806 (0.99x) | 4.913 (0.97x) | 4.759 (1.00x) |
| [sdxl-1024-cfg1](#sdxl-1024-cfg1) | unsupported | 2.495 | 2.582 (0.97x) | 2.523 (0.99x) | 2.576 (0.97x) | 2.497 (1.00x) |
| [sdxl-512-4steps](#sdxl-512-4steps) | unsupported | 0.458 | 0.441 (1.04x) | 0.427 (1.07x) | 0.440 (1.04x) | 0.386 (1.19x) |
| [sdxl-mixed-512-768-1024 @ 512x512](#sdxl-mixed-512-768-1024) | unsupported | 2.060 | 1.856 (1.11x) | 1.789 (1.15x) | 1.860 (1.11x) | 1.587 (1.30x) |
| [sdxl-mixed-512-768-1024 @ 768x768](#sdxl-mixed-512-768-1024) | unsupported | 3.080 | 3.248 (0.95x) | 3.108 (0.99x) | 3.246 (0.95x) | 3.025 (1.02x) |
| [sdxl-mixed-512-768-1024 @ 1024x1024](#sdxl-mixed-512-768-1024) | unsupported | 4.768 | 4.970 (0.96x) | 4.816 (0.99x) | 4.968 (0.96x) | 4.783 (1.00x) |

Geometric mean over all rows (10): torch.compile 0.99x, full and static 1.03x, with graph 1.00x, Torch Tweak 1.07x.
<!-- END omni_options -->

**Full and static compilation matches Torch Tweak on transformers.**
On FLUX.2 klein, FLUX.1 schnell, Z-Image at 1280x720, Wan2.1, Wan2.2 and SANA-Video, it is within 1% of Torch
Tweak, which selects Inductor on all of them.
On SANA-Video it reaches 1.30x to 1.31x, where regional `torch.compile` gives 1.00x.
On Z-Image at 512x512 and 1024x1024 it reaches 1.42x and 1.56x, where Torch Tweak stays on eager
([SPJT-637](https://jira.devtools.intel.com/browse/SPJT-637)).
The 0% to 3% that Torch Tweak gains over regional `torch.compile` therefore comes from compiling the whole
module for one shape, not from Torch Tweak.

**Torch Tweak keeps its lead on SDXL.**
At 512x512, XPU graph runs SDXL 1.26x to 1.30x faster than eager; full and static compilation reaches 1.11x to
1.15x.
At 768x768 and above, every compiled UNet is up to 8% slower than eager, and Torch Tweak keeps eager.
vLLM-Omni has no denoise graph runner for SDXL, so it cannot use a graph there.

**Full and static compilation pays on the request path.**
It compiles a shape when a request first uses it.
That request takes 10 s to 30 s longer than in eager, for example 23.1 s against 6.5 s for Z-Image at 1280x720,
and 33.2 s against 4.1 s for FLUX.1 schnell ([Results per case](#results-per-case)).
The first SDXL request at 512x512 did not pay it.
Engine startup grows to 13 s to 90 s on the B70.
Torch Tweak serves the first request of a shape in eager and compiles it while the engine is idle.
Many distinct shapes also mean many static compilations; we did not measure where PyTorch stops recompiling.

**Denoise graphs do not pay on these steps.**
They engage on Wan2.1, Wan2.2 and Z-Image, with two captures per process.
There they change the latency by -1% to +1% against `torch.compile` alone.
These steps are bound by GPU work, not by kernel launches.
SDXL, FLUX.2 klein, FLUX.1 schnell and SANA-Video log `does not support denoise graphs` and run as
`torch.compile`.

## Cost of tuning

![Tune time against request latency](figures/tune-time.svg)

*Figure 5. Total tuning time per case against the warm request latency with Torch Tweak.*

Tuning takes 18 s to 256 s per case for all but two cases.
Wan2.2 at 1280x704 with 121 frames takes 383 s.
SANA-Video with 81 frames takes 715 s, and 920 s in its first run (Table 8).

Tuning starts after the engine has been idle for 5 s, the default.
It runs on the engine thread, one module and shape at a time.
A request that arrives during tuning waits until that shape is done.
In these runs one shape took up to 715 s.

![Request latency over time](figures/timeline.svg)

*Figure 6. Latency of each request in order.
Torch Tweak tunes after the first request of each size.*

The first request after tuning is within 5% of the warm median in every case but two.
SANA-Video with 81 frames takes 111 s and reaches 83 s on the next request (Table 8).
SDXL with 4 steps takes 19 ms more on that request.

The tuning time pays off after the number of requests it would take to save it.
At 512x512 on SDXL, the 18 s tune saves 0.40 s per request and pays off after 45 requests.
On Wan2.1 at 832x480 with 33 frames, the 93 s tune saves 12 s per request and pays off after 8 requests.

## Output quality

![PSNR against eager](figures/quality.svg)

*Figure 7. PSNR of each output against the first eager run with the same seed.
60 dB marks identical outputs.
The first request of each size runs before tuning and is left out for Torch Tweak.*

*Table 4. PSNR range against the first eager run in dB.*

<!-- BEGIN quality -->
| Case | GPU | Second eager run | torch.compile | Torch Tweak | Selected | torch.compile, full and static | torch.compile + graph |
|---|---|---|---|---|---|---|---|
| [sdxl-512](#sdxl-512) | Arc Pro B70 | 12.5 to 36.7 | 10.8 to 37.6 | 13.0 to 34.8 | XPU graph | 10.5 to 34.5 | 10.9 to 36.9 |
| [sdxl-768](#sdxl-768) | Arc Pro B70 | 40.1 to 43.6 | 35.0 to 42.8 | 39.5 to 41.1 | XPU graph | 34.2 to 38.9 | 38.6 to 42.7 |
| [sdxl-832x1216](#sdxl-832x1216) | Arc Pro B70 | identical | 33.3 to 41.7 | identical | Eager | 30.3 to 39.8 | 33.3 to 41.7 |
| [sdxl-1344x768](#sdxl-1344x768) | Arc Pro B70 | identical | 28.0 to 43.2 | identical | Eager | 30.9 to 40.4 | 28.0 to 43.2 |
| [sdxl-1024](#sdxl-1024) | Arc Pro B70 | identical | 38.4 to 40.9 | identical | XPU graph | 36.0 to 39.2 | 38.4 to 40.9 |
| [sdxl-1024-cfg1](#sdxl-1024-cfg1) | Arc Pro B70 | identical | 40.7 to 44.5 | identical | XPU graph | 38.0 to 41.3 | 40.7 to 44.5 |
| [sdxl-1024-unet-vae](#sdxl-1024-unet-vae) | Arc Pro B70 | - | - | identical | Eager, XPU graph | - | - |
| [sdxl-512-4steps](#sdxl-512-4steps) | Arc Pro B70 | 21.8 to 28.7 | 19.1 to 26.5 | 21.8 to 29.0 | XPU graph | 19.2 to 27.3 | 19.3 to 25.7 |
| [sdxl-mixed-512-768-1024](#sdxl-mixed-512-768-1024) | Arc Pro B70 | - | 10.9 to 41.6 | 13.3 to 41.0, 3 identical | XPU graph | 10.3 to 39.4 | 10.8 to 40.6 |
| [klein-512](#klein-512) | Arc Pro B70 | 31.2 to 44.6 | 32.1 to 38.0 | 31.9 to 35.7 | Inductor | 31.9 to 35.2 | 32.0 to 37.2 |
| [klein-1360x768](#klein-1360x768) | Arc Pro B70 | 40.4 to 41.3 | 29.2 to 40.4 | 30.0 to 38.4 | Inductor | 34.1 to 37.3 | 30.3 to 41.9 |
| [klein-1024](#klein-1024) | Arc Pro B70 | 34.1 to 47.1 | 33.8 to 42.7 | 36.4 to 39.6 | Inductor | 34.8 to 40.5 | 38.0 to 43.5 |
| [schnell-fp8-1024](#schnell-fp8-1024) | Arc Pro B70 | 35.2 to 38.2 | 32.1 to 34.8 | 31.4 to 34.4 | Inductor | 31.3 to 34.9 | 30.6 to 34.5 |
| [zimage-512](#zimage-512) | Arc Pro B70 | identical | 28.3 to 37.5 | 36.6 to 40.1, 1 identical | Eager | 26.4 to 37.8 | 28.3 to 38.7 |
| [zimage-720x1280](#zimage-720x1280) | Arc Pro B70 | 28.6 to 36.1, 1 identical | 25.0 to 36.4 | 24.9 to 36.7 | Inductor | 24.9 to 36.7 | 23.6 to 36.4 |
| [zimage-1024](#zimage-1024) | Arc Pro B70 | 26.3 to 55.1 | 28.4 to 38.6 | 36.6 to 54.9 | Eager | 29.3 to 39.1 | 26.7 to 37.9 |
| [wan22-5b-480x832-49f](#wan22-5b-480x832-49f) | Arc Pro B70 | - | 18.3 to 26.9 | 19.2 to 24.2 | Inductor | 19.2 to 24.2 | 18.3 to 26.9 |
| [wan22-5b-704x1280-33f](#wan22-5b-704x1280-33f) | Arc Pro B70 | identical | 22.5 to 27.4 | 26.9 to 35.2 | Inductor | 22.2 to 35.2 | 22.5 to 27.4 |
| [wan22-5b-704x1280-121f](#wan22-5b-704x1280-121f) | Arc Pro B70 | - | 22.7 to 23.4 | 22.8 | Inductor | 22.8 to 23.3 | 22.7 to 23.4 |
| [wan-256x448-17f](#wan-256x448-17f) | Arc Pro B70 | identical | 16.6 to 18.0 | 17.8 to 18.9 | Inductor | 16.6 to 18.9 | 16.6 to 18.0 |
| [wan-480x832-33f](#wan-480x832-33f) | Arc Pro B70 | identical | 22.7 to 27.4 | 22.0 to 27.0 | Inductor | 22.0 to 27.0 | 22.7 to 27.4 |
| [wan-480x832-81f](#wan-480x832-81f) | Arc Pro B70 | - | 18.2 to 22.1 | 18.2 | Inductor | 18.2 to 22.2 | 18.2 to 22.1 |
| [sana-480x832-33f](#sana-480x832-33f) | Arc Pro B70 | identical | identical | 22.0 to 27.5 | Inductor | 22.0 to 27.5 | identical |
| [sana-480x832-81f](#sana-480x832-81f) | Arc Pro B70 | - | - | 24.5 to 28.3 | Inductor | 20.4 to 28.3 | identical |
| [sdxl-512](#sdxl-512) | Arc B580 | identical | 11.5 to 35.5 | identical | XPU graph | 12.1 to 37.0 | 11.5 to 35.5 |
| [sdxl-768](#sdxl-768) | Arc B580 | identical | 35.6 to 42.8 | identical | XPU graph | 35.3 to 39.3 | 35.6 to 42.8 |
| [sdxl-832x1216](#sdxl-832x1216) | Arc B580 | identical | 27.7 to 41.7 | identical | Eager | 27.4 to 40.8 | 27.7 to 41.7 |
| [sdxl-1344x768](#sdxl-1344x768) | Arc B580 | identical | 24.7 to 44.1 | 31.3 to 39.7 | Inductor | 29.8 to 39.7 | 24.7 to 44.1 |
| [sdxl-1024](#sdxl-1024) | Arc B580 | identical | 35.1 to 40.4 | identical | Eager | 37.6 to 40.2 | 35.1 to 40.4 |
| [sdxl-1024-cfg1](#sdxl-1024-cfg1) | Arc B580 | identical | 41.2 to 45.2 | identical | Eager | 38.8 to 41.5 | 41.2 to 45.2 |
| [sdxl-512-4steps](#sdxl-512-4steps) | Arc B580 | identical | 18.4 to 23.9 | identical | XPU graph | 18.8 to 25.8 | 18.4 to 23.9 |
| [sdxl-mixed-512-768-1024](#sdxl-mixed-512-768-1024) | Arc B580 | - | 11.5 to 41.6 | identical | Eager, XPU graph | 12.1 to 40.6 | 11.5 to 41.6 |
<!-- END quality -->

Eager is not deterministic on these GPUs.
A second eager process with the same seed differs from the first by 12 dB to 55 dB on many cases.
The differences grow through the denoising loop, so a small numeric change can move a whole image.

Torch Tweak with XPU graph or eager stays inside the range of the second eager run.
Torch Tweak with Inductor stays inside the range of `torch.compile`.
When the first eager run is deterministic for a case, XPU graph reproduces it exactly.

Z-Image 512 selects eager but differs from the first eager run by 37 dB to 40 dB, while the second eager
process matches it exactly.
We did not find the cause.

![Sample outputs on the Arc Pro B70](figures/samples-b70.png)

*Figure 8. Seed 43 for each case on the Arc Pro B70: eager, `torch.compile`, Torch Tweak.
Videos show their middle frame.
SDXL with 4 steps gives no usable image with any backend and serves as a latency case only.
A gray cell names why a mode has no image.
`sdxl-1024-unet-vae` differs from `sdxl-1024` only in the modules Torch Tweak tunes, so it ran no `torch.compile`
process.
The SANA-Video 81-frame row comes from the repeat, which ran eager and Torch Tweak only.*

![Sample outputs on the Arc B580](figures/samples-b580.png)

*Figure 9. The same on the Arc B580.
Torch Tweak has no image for `sdxl-1024-unet-vae` because the GPU hung while it tuned `vae.decode`
([SPJT-636](https://jira.devtools.intel.com/browse/SPJT-636)).
SANA-Video has no row because no mode started on this GPU.*

## Memory

*Table 5. Peak device memory in GiB.
Peak with tuning covers the whole Torch Tweak process.
After tuning covers the requests that follow.*

<!-- BEGIN memory -->
| Case | GPU | Eager GiB | torch.compile GiB | Torch Tweak, tuning GiB | Torch Tweak, after tuning GiB |
|---|---|---|---|---|---|
| [sdxl-512](#sdxl-512) | Arc Pro B70 | 8.26 | 8.31 | 8.53 | - |
| [sdxl-768](#sdxl-768) | Arc Pro B70 | 9.97 | 10.0 | 9.97 | - |
| [sdxl-832x1216](#sdxl-832x1216) | Arc Pro B70 | 11.2 | 11.2 | 11.2 | 10.9 |
| [sdxl-1344x768](#sdxl-1344x768) | Arc Pro B70 | 11.2 | 11.3 | 11.2 | - |
| [sdxl-1024](#sdxl-1024) | Arc Pro B70 | 11.3 | 11.3 | 11.3 | - |
| [sdxl-1024-cfg1](#sdxl-1024-cfg1) | Arc Pro B70 | 11.3 | 11.3 | 11.3 | 11.3 |
| [sdxl-1024-unet-vae](#sdxl-1024-unet-vae) | Arc Pro B70 | 11.3 | - | 14.8 | - |
| [sdxl-512-4steps](#sdxl-512-4steps) | Arc Pro B70 | 8.26 | 8.31 | 8.55 | - |
| [sdxl-mixed-512-768-1024](#sdxl-mixed-512-768-1024) | Arc Pro B70 | 12.0 | 12.0 | 12.8 | 12.8 |
| [klein-512](#klein-512) | Arc Pro B70 | 16.7 | 16.7 | 17.0 | 16.9 |
| [klein-1360x768](#klein-1360x768) | Arc Pro B70 | 19.8 | 19.8 | 20.3 | 20.3 |
| [klein-1024](#klein-1024) | Arc Pro B70 | 19.8 | 19.8 | 20.3 | 20.3 |
| [schnell-fp8-1024](#schnell-fp8-1024) | Arc Pro B70 | 28.5 | 28.4 | 28.5 | 28.3 |
| [zimage-512](#zimage-512) | Arc Pro B70 | 21.2 | 21.2 | 21.5 | 21.4 |
| [zimage-720x1280](#zimage-720x1280) | Arc Pro B70 | 24.0 | 23.9 | 24.0 | 23.9 |
| [zimage-1024](#zimage-1024) | Arc Pro B70 | 24.6 | 24.5 | 24.6 | 24.5 |
| [wan22-5b-480x832-49f](#wan22-5b-480x832-49f) | Arc Pro B70 | 23.9 | 23.7 | 23.8 | 23.7 |
| [wan22-5b-704x1280-33f](#wan22-5b-704x1280-33f) | Arc Pro B70 | 24.6 | 24.1 | 24.5 | 24.0 |
| [wan22-5b-704x1280-121f](#wan22-5b-704x1280-121f) | Arc Pro B70 | 27.8 | 26.6 | 29.1 | 25.9 |
| [wan-256x448-17f](#wan-256x448-17f) | Arc Pro B70 | 16.6 | 16.6 | 16.6 | 16.4 |
| [wan-480x832-33f](#wan-480x832-33f) | Arc Pro B70 | 21.2 | 21.1 | 21.2 | 20.4 |
| [wan-480x832-81f](#wan-480x832-81f) | Arc Pro B70 | 21.3 | 21.2 | 21.2 | 21.0 |
| [sana-480x832-33f](#sana-480x832-33f) | Arc Pro B70 | 26.3 | 26.3 | 31.8 | 24.7 |
| [sana-480x832-81f](#sana-480x832-81f) | Arc Pro B70 | 26.2 | 26.2 | 31.9 | 25.4 |
| [sdxl-512](#sdxl-512) | Arc B580 | 8.14 | 8.21 | 8.40 | 8.40 |
| [sdxl-768](#sdxl-768) | Arc B580 | 9.85 | 9.91 | 9.85 | 9.59 |
| [sdxl-832x1216](#sdxl-832x1216) | Arc B580 | 11.1 | 11.1 | 11.1 | 10.8 |
| [sdxl-1344x768](#sdxl-1344x768) | Arc B580 | 11.2 | 11.3 | 11.1 | - |
| [sdxl-1024](#sdxl-1024) | Arc B580 | 11.3 | 11.2 | 11.3 | - |
| [sdxl-1024-cfg1](#sdxl-1024-cfg1) | Arc B580 | 11.2 | 11.2 | 11.2 | 10.9 |
| [sdxl-1024-unet-vae](#sdxl-1024-unet-vae) | Arc B580 | 11.2 | - | - | - |
| [sdxl-512-4steps](#sdxl-512-4steps) | Arc B580 | 8.14 | 8.21 | 8.40 | - |
| [sdxl-mixed-512-768-1024](#sdxl-mixed-512-768-1024) | Arc B580 | 11.8 | 11.9 | 11.9 | 11.9 |
<!-- END memory -->

After tuning, Torch Tweak uses at most 0.8 GiB more than eager.
The 0.8 GiB is SDXL with three sizes on the B70, which keeps one XPU graph per size.
Several cases peak lower than eager after tuning, by up to 1.9 GiB.
That window starts after the first request of each size.

Tuning raises the peak by up to 0.3 GiB on SDXL with one module, 1.3 GiB on Wan2.2, and 5.6 GiB on
SANA-Video.
SANA-Video tunes at 31.9 GiB on the 32 GiB B70.
Tuning `vae.decode` next to the UNet raises the SDXL peak from 11.3 GiB to 14.8 GiB on the B70.
The same case does not fit on the B580, where SDXL at 1024x1024 already takes 11.3 GiB of 12 GB.

## Where it fails

*Table 6. Runs that did not finish.*

*Table 7. Backend errors during tuning, grouped by error.
Torch Tweak skips a failing backend and continues.*

<!-- BEGIN failures -->
| Case | GPU | Mode | Error |
|---|---|---|---|
| [sdxl-1024-unet-vae](#sdxl-1024-unet-vae) | Arc B580 | tt | GPU hang while tuning `vae.decode`; the process was killed, [SPJT-636](https://jira.devtools.intel.com/browse/SPJT-636), [`tt.log`](results/b580/logs/sdxl-1024-unet-vae/tt.log) |
| [sana-480x832-33f](#sana-480x832-33f) | Arc B580 | eager | `RuntimeError: Orchestrator initialization failed: Dummy run failed: XPU out of memory. Tried to allo`, [`eager.log`](results/b580/logs/sana-480x832-33f/eager.log) |
| [sana-480x832-33f](#sana-480x832-33f) | Arc B580 | eager2 | `RuntimeError: Orchestrator initialization failed: Dummy run failed: XPU out of memory. Tried to allo`, [`eager2.log`](results/b580/logs/sana-480x832-33f/eager2.log) |
| [sana-480x832-33f](#sana-480x832-33f) | Arc B580 | compile | `RuntimeError: Orchestrator initialization failed: Dummy run failed: XPU out of memory. Tried to allo`, [`compile.log`](results/b580/logs/sana-480x832-33f/compile.log) |
| [sana-480x832-33f](#sana-480x832-33f) | Arc B580 | tt | `RuntimeError: Orchestrator initialization failed: Dummy run failed: level_zero backend failed with e`, [`tt.log`](results/b580/logs/sana-480x832-33f/tt.log) |
| [sana-480x832-81f](#sana-480x832-81f) | Arc B580 | eager | `RuntimeError: Orchestrator initialization failed: Dummy run failed: level_zero backend failed with e`, [`eager.log`](results/b580/logs/sana-480x832-81f/eager.log) |
| [sana-480x832-81f](#sana-480x832-81f) | Arc B580 | compile | `RuntimeError: Orchestrator initialization failed: Dummy run failed: XPU out of memory. Tried to allo`, [`compile.log`](results/b580/logs/sana-480x832-81f/compile.log) |
| [sana-480x832-81f](#sana-480x832-81f) | Arc B580 | tt | `RuntimeError: Orchestrator initialization failed: Dummy run failed: XPU out of memory. Tried to allo`, [`tt.log`](results/b580/logs/sana-480x832-81f/tt.log) |
| wan-256x448-17f | Arc B580 | eager | `RuntimeError: level_zero backend failed with error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES) at startup; the process did not exit and was stopped`, [`eager.log`](results/b580/logs/wan-256x448-17f/eager.log) |

| Backend | Error at tuning, first 80 characters | Shapes | Cases |
|---|---|---|---|
| OpenVINO | `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | 31 | sdxl-512 (B70), sdxl-768 (B70), sdxl-832x1216 (B70), sdxl-1344x768 (B70), sdxl-1024 (B70), sdxl-1024-cfg1 (B70), sdxl-1024-unet-vae (B70), sdxl-512-4steps (B70), sdxl-mixed-512-768-1024 (B70), zimage-512 (B70), zimage-720x1280 (B70), zimage-1024 (B70), wan22-5b-480x832-49f (B70), wan22-5b-704x1280-33f (B70), wan22-5b-704x1280-121f (B70), wan-256x448-17f (B70), wan-480x832-33f (B70), wan-480x832-81f (B70), sdxl-512 (B580), sdxl-768 (B580), sdxl-832x1216 (B580), sdxl-1344x768 (B580), sdxl-1024 (B580), sdxl-1024-cfg1 (B580), sdxl-1024-unet-vae (B580), sdxl-512-4steps (B580), sdxl-mixed-512-768-1024 (B580) |
| OpenVINO | `RuntimeError: We found a fake tensor in the exported program constant's list. Th` | 4 | klein-512 (B70), klein-1360x768 (B70), klein-1024 (B70), schnell-fp8-1024 (B70) |
| OpenVINO | `CorrectnessValueError: Output tensor of the module` | 3 | sdxl-1024-unet-vae (B70), sana-480x832-33f (B70), sana-480x832-81f (B70) |
| Inductor | `CorrectnessMismatchError: vae.decode` | 2 | sdxl-1024-unet-vae (B70), sdxl-1024-unet-vae (B580) |
| Inductor | `CorrectnessMismatchError: transformer` | 2 | zimage-512 (B70), zimage-1024 (B70) |
| XPU graph | `RuntimeError: XPU graph output differs from eager (max abs 1.03125)` | 1 | schnell-fp8-1024 (B70) |
| XPU graph | `OutOfMemoryError: XPU out of memory. Tried to allocate 512.00 MiB. GPU 0 has a t` | 1 | sdxl-1024-unet-vae (B580) |
| OpenVINO | `RuntimeError: level_zero backend failed with error: 39 (UR_RESULT_ERROR_OUT_OF_D` | 1 | sdxl-1024-unet-vae (B580) |
<!-- END failures -->

**GPU hang on the B580 ([SPJT-636](https://jira.devtools.intel.com/browse/SPJT-636)).**
With `unet` and `vae.decode` tuned on the B580, the VAE tuning exhausts device memory.
The xe driver resets the engine.
The next `torch.isinf().any()` synchronization in diffusers never returns.
The process spins at 100% of one CPU until it is killed.
The issue holds the logs, the `py-spy` stack, `dmesg` and a reproduction recipe.

**Inductor rejected on Z-Image ([SPJT-637](https://jira.devtools.intel.com/browse/SPJT-637)).**
The correctness check allows a small fraction of outliers per item.
It counts the item size from the first dimension of the output.
Z-Image returns unbatched outputs with shape (C, F, H, W), so the budget is 0 outliers.
A single outlying element rejects the Inductor build.
At 1280x720 no element is an outlier and the build passes.

**Other rejected candidates.**
Inductor fails the correctness check on the SDXL VAE decoder on both GPUs.
XPU graph fails it on FLUX.1 schnell FP8, with a maximum absolute difference of 1.03 from eager.
Torch Tweak keeps the next backend in both cases, as designed.

**Models that do not fit the B580.**
SANA-Video fails in the startup dummy run in every mode, eager included, with out of memory or
`UR_RESULT_ERROR_DEVICE_LOST`.
Wan2.1 at 448x256 fails in eager with `UR_RESULT_ERROR_OUT_OF_RESOURCES` and does not exit.
We stopped it and dropped Wan from the B580 matrix.
These are capacity limits of the 12 GB card, not Torch Tweak failures.

## Method

Each case runs six modes in six processes, one after another, on one GPU.
The last two ran a day after the first four, on the same hosts and software, with `run_matrix.py --modes`:

| Mode | Engine options |
|---|---|
| eager | `enforce_eager=True` |
| eager2 | the same, again, to measure run-to-run noise |
| compile | `enforce_eager=False`: vLLM-Omni regional `torch.compile` with dynamic shapes |
| tt | `enforce_eager=False` and `additional_config={"torch_tweak": {...}}` with defaults; Torch Tweak replaces `torch.compile` |
| compile_full | `diffusion_compile_granularity="full"`, `diffusion_compile_dynamic=False` |
| compile_graph | `diffusion_use_graph=True` over the default `torch.compile` |

Every process starts `vllm_omni.Omni` offline and sends 2 to 4 requests per size in sequence.
Request i uses seed 42 + i and the prompt "A red fox running through fresh snow in a pine forest, cinematic".
The negative prompt is empty.

In `tt` mode the script waits after the first request of each size until the stage log reports that all
modules are tuned.
It then sends the remaining requests.

- **Latency** is the wall time of `Omni.generate`, including text encoding and VAE decoding.
- **Warm median** is the median latency of all requests after the first of each size, the upper median for
  even counts.
- **Speedup** is the faster eager warm median of the two eager processes divided by the mode's warm median.
- **Geometric mean** runs over the rows of Table 1, with one row per size.
- **PSNR** compares each saved output with the first eager output of the same seed.
  The peak is the range of the eager output.
- **Peak memory** is the total device memory minus the lowest free memory, sampled every 50 ms.
  Only one job runs per GPU at a time.
- **Tune time** is the time the stage log reports for each module and shape.

The Torch Tweak cache starts empty for each case.
`EnableLEO=1` is set so the OpenVINO GPU plugin can run on these GPUs.
Torch Tweak tunes the main denoiser of each pipeline by default.
For Z-Image the case names `transformer` explicitly.
One SDXL case also tunes `vae.decode`.

## Setup

| | Arc Pro B70 host | Arc B580 host |
|---|---|---|
| GPU | Intel Arc Pro B70, 32 GB, PCI 03:00.0 | Intel Arc B580, 12 GB, one of four |
| CPU | Intel Core i9-14900K | Intel Xeon w9-3575X |
| Host OS | Linux Mint 22.3, kernel 6.18.17 | Ubuntu 26.04, kernel 7.0.0-14 |
| Runtime | container `omni034-dev:tt052`, Ubuntu 24.04.5 | Python venv on the host |
| Python | 3.12.3 | 3.12.16 |
| Compute runtime | 26.31.39395.16 | 26.35.39758.17 |
| IGC | 2.40.16 | 2.41.15 |
| Level Zero loader | 1.32.0 | host package |

Both hosts use the same Python packages:

| Package | Version |
|---|---|
| torch | 2.15.0+xpu |
| triton-xpu | 3.9.0 |
| intel-sycl-rt | 2026.1.2 |
| vllm | 0.34.0+xpu |
| vllm-omni | [`ae6d44263`](https://github.com/lslusarczyk/vllm-omni/commit/ae6d4426332cacddee2270405a4acf21d1e1ad96) |
| torch-tweak | 0.5.2.dev20261211, [`build/`](build/) |
| openvino | 2026.5.0 |
| diffusers | 0.42.1 |
| transformers | 5.22.0 |
| accelerate | 1.13.0 |
| numpy | 2.2.6 |

The Torch Tweak wheel is built from main `37b40557` with pull requests #191, #192, #193 and #195 merged.
[`build/torch-tweak-commits.txt`](build/torch-tweak-commits.txt) lists the commits.
[`build/SHA256SUMS`](build/SHA256SUMS) holds the wheel checksum.

The container on the B70 host sees only the discrete GPU's render node.
Both hosts run with `ZE_AFFINITY_MASK=0`.
Every log starts with the device name.

Models:

| Case prefix | Hugging Face model |
|---|---|
| `sdxl` | `stabilityai/stable-diffusion-xl-base-1.0` |
| `klein` | `black-forest-labs/FLUX.2-klein-4B` |
| `schnell` | `black-forest-labs/FLUX.1-schnell`, online FP8 |
| `zimage` | `Tongyi-MAI/Z-Image-Turbo` |
| `wan22` | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` |
| `wan` | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` |
| `sana` | `Efficient-Large-Model/SANA-Video_2B_480p_diffusers` |

[`cases/`](cases/) holds every case with its steps, guidance, frames and options.

## Reproduce

Build the environment from `vllm/vllm-openai-xpu:v0.34.0`.
Install vLLM-Omni at `ae6d44263` and the Torch Tweak wheel:

```bash
git clone https://github.com/lslusarczyk/vllm-omni -b feat/torch-tweak-xpu && cd vllm-omni
git checkout ae6d44263
pip install --no-build-isolation -e . -r requirements/xpu.txt
pip install benchmarks/diffusion/torch_tweak/build/torch_tweak-0.5.2.dev20261211-py3-none-any.whl
```

Find the discrete GPU index, and never run on an integrated GPU:

```bash
python -c "import torch; [print(i, torch.xpu.get_device_name(i)) for i in range(torch.xpu.device_count())]"
```

Run a case file.
`run_matrix.py` runs each case in the four default modes, each in its own process, and appends to
`<out>/results.jsonl`.
It skips cases that already have a PSNR line.
It stops a process that runs longer than `--timeout-min` or whose log stays silent for `--stall-min`, and saves
its stacks.
These limits were added after this run; the hung B580 process of `sdxl-1024-unet-vae` was stopped by hand.

```bash
cd benchmarks/diffusion/torch_tweak/harness
export ZE_AFFINITY_MASK=0 EnableLEO=1 PYTHONUNBUFFERED=1
python run_matrix.py ../cases/sdxl-b70.json /tmp/bench-b70 ae6d44263
```

Add the other vLLM-Omni options to cases that already ran.
`--modes` runs only the listed modes and skips the ones already recorded:

```bash
python run_matrix.py ../cases/graphs-b70.json /tmp/bench-b70 ae6d44263 --modes compile_graph,compile_full
```

On a venv outside the container, put the vLLM-Omni tree on `PYTHONPATH` and point `PY` at its Python:

```bash
PY=$HOME/omni034/venv/bin/python PYTHONPATH=$HOME/src/vllm-omni \
  LD_LIBRARY_PATH=$HOME/omni034/ucx/lib:$HOME/omni034/venv/lib \
  TORCHINDUCTOR_CACHE_DIR=$HOME/tt-runs/inductor-cache \
  ZE_AFFINITY_MASK=0 EnableLEO=1 HF_HUB_OFFLINE=1 \
  $HOME/omni034/venv/bin/python run_matrix.py ../cases/sdxl-b580.json $HOME/tt-runs/bench-b580 ae6d44263
```

Make the sample images and the report.
`make_samples.py` runs on CPU.

```bash
python harness/make_samples.py /tmp/bench-b70 figures/samples/b70
uv run -q --no-project --with matplotlib --with pillow python harness/report.py --root .
```

`report.py` reads `results/*/results.jsonl`, rewrites the generated blocks in this file and the figures in
[`figures/`](figures/).
The text outside the blocks is written by hand.

## Limitations

- **Few requests.**
  Each mode serves 2 to 4 requests per size.
  The warm median of long video cases rests on one or two requests.
- **One run per case.**
  Only three cases ran twice (Table 8).
  The first B580 run of SDXL 512 overlapped with a model download, and its eager runs were up to 20% slower.
  The first B70 run of SANA-Video with 81 frames had only two requests.
  The tables use the repeat.
- **Noise.**
  The two eager processes differ by at most 0.6% on requests longer than 1 s.
  On the 0.4 s SDXL requests with 4 steps they differ by 3% on the B70 and 8% on the B580.
  Differences below 1% in Table 1 are not significant, and below 8% for SDXL with 4 steps.
- **Other options measured later and once.**
  Full and static compilation and denoise graphs ran a day after the other modes, with one process per case.
  Their speedups use the eager run of the first day.
- **Two GPUs, one architecture.**
  Both GPUs are Xe2 (Battlemage).
  Other Intel GPUs and other driver versions were not measured.
- **Model coverage.**
  Gated models such as FLUX.1 dev and Stable Diffusion 3.5 were not available.
  No case uses LoRA, image input, sequence parallelism or more than one GPU.
- **Offline engine.**
  The cases call `Omni.generate` in sequence.
  Concurrent requests, online serving and request queues during tuning were not measured.
- **B580 capacity.**
  The 12 GB B580 runs only SDXL.
  The one overlap on the B580 host was a hung Wan eager process that ran for a few seconds alongside the
  startup of the mixed-size eager run.
  That run's warm requests started after it was stopped.

## Repeated runs

*Table 8. Request latencies in seconds for cases that ran twice.
The tables above use the repeat.*

<!-- BEGIN repeats -->
| Case | GPU | Mode | First run s | Repeat s |
|---|---|---|---|---|
| sana-480x832-81f | Arc Pro B70 | eager | [144.158, 107.808] | [144.377, 108.047, 107.932, 107.869] |
| sana-480x832-81f | Arc Pro B70 | compile | [144.161, 107.817] | - |
| sana-480x832-81f | Arc Pro B70 | tt | [144.177, 121.325] | [144.161, 111.378, 83.317, 83.347] |
| sdxl-512 | Arc B580 | eager | [2.415, 2.458, 2.248, 2.343] | [1.973, 1.983, 1.976, 1.978] |
| sdxl-512 | Arc B580 | eager2 | [2.275, 2.137, 2.192, 2.164] | [2.002, 2.005, 2.005, 2.007] |
| sdxl-512 | Arc B580 | compile | [1.903, 1.879, 1.88, 1.887] | [1.857, 1.853, 1.851, 1.853] |
| sdxl-512 | Arc B580 | tt | [2.396, 1.583, 1.58, 1.581] | [2.017, 1.576, 1.574, 1.574] |
| sdxl-768 | Arc B580 | eager | [4.224, 3.047, 3.046, 3.051] | [4.228, 3.055, 3.061, 3.064] |
| sdxl-768 | Arc B580 | eager2 | [4.223, 3.056, 3.065, 3.07] | [4.21, 3.059, 3.072, 3.077] |
| sdxl-768 | Arc B580 | compile | [4.175, 3.24, 3.241, 3.241] | [4.156, 3.24, 3.244, 3.239] |
| sdxl-768 | Arc B580 | tt | [4.206, 3.017, 3.024, 3.031] | [4.232, 3.019, 3.019, 3.019] |
<!-- END repeats -->

## Results per case

Each case lists its requests, the Torch Tweak candidates with their throughput relative to eager, the
selected backend, the tune time, and links to the logs.

<!-- BEGIN details -->
### sdxl-512

Text to image, SDXL base 1.0 (`stabilityai/stable-diffusion-xl-base-1.0 @ 4621659`), 512x512, 20 steps, guidance 5.0, Torch Tweak modules `['unet']`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 1.789, 1.766, 1.754, 1.776 | 1.766 | 7.1 | 8.26 |
| eager2 | 1.822, 1.768, 1.768, 1.772 | 1.768 | 7.2 | 8.26 |
| compile | 1.630, 1.613, 1.612, 1.627 | 1.613 | 34.2 | 8.31 |
| tt | 1.796, 1.387, 1.367, 1.370 | 1.370 | 7.1 | 8.53 |
| compile_full | 1.541, 1.539, 1.598, 1.562 | 1.562 | 20.1 | 8.24 |
| compile_graph | 2.455, 1.585, 1.583, 1.597 | 1.585 | 75.3 | 8.31 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 30.97 | 1.43x |
| Inductor | 25.97 | 1.20x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 21.67 | 1.00x |

Selected: XPU graph. Tune time per shape: 18.5 s.

Logs: [`results/b70/logs/sdxl-512/`](results/b70/logs/sdxl-512/).

**Arc B580** (repeat `sdxl-512-r2`)

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 1.973, 1.983, 1.976, 1.978 | 1.978 | 7.2 | 8.14 |
| eager2 | 2.002, 2.005, 2.005, 2.007 | 2.005 | 7.4 | 8.14 |
| compile | 1.857, 1.853, 1.851, 1.853 | 1.853 | 37.7 | 8.21 |
| tt | 2.017, 1.576, 1.574, 1.574 | 1.574 | 7.5 | 8.4 |
| compile_full | 1.790, 1.783, 1.783, 1.787 | 1.783 | 16.4 | 8.17 |
| compile_graph | 1.855, 1.848, 1.848, 1.849 | 1.848 | 37.6 | 8.21 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 26.98 | 1.41x |
| Inductor | 23.35 | 1.22x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 19.12 | 1.00x |

Selected: XPU graph. Tune time per shape: 21.4 s.

Logs: [`results/b580/logs/sdxl-512-r2/`](results/b580/logs/sdxl-512-r2/).

### sdxl-768

Text to image, SDXL base 1.0 (`stabilityai/stable-diffusion-xl-base-1.0 @ 4621659`), 768x768, 20 steps, guidance 5.0, Torch Tweak modules `['unet']`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 3.260, 2.319, 2.336, 2.334 | 2.334 | 7.2 | 9.97 |
| eager2 | 3.291, 2.346, 2.332, 2.325 | 2.332 | 7.5 | 9.97 |
| compile | 3.364, 2.580, 2.581, 2.578 | 2.580 | 33.3 | 10.01 |
| tt | 3.259, 2.292, 2.315, 2.302 | 2.302 | 7.2 | 9.97 |
| compile_full | 19.620, 2.515, 2.516, 2.519 | 2.516 | 13.4 | 9.94 |
| compile_graph | 3.315, 2.577, 2.578, 2.579 | 2.578 | 30.6 | 10.01 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 18.68 | 1.02x |
| Inductor | 16.49 | 0.90x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 18.23 | 1.00x |

Selected: XPU graph. Tune time per shape: 19.8 s.

Logs: [`results/b70/logs/sdxl-768/`](results/b70/logs/sdxl-768/).

**Arc B580** (repeat `sdxl-768-r2`)

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 4.228, 3.055, 3.061, 3.064 | 3.061 | 7.2 | 9.85 |
| eager2 | 4.210, 3.059, 3.072, 3.077 | 3.072 | 7.3 | 9.85 |
| compile | 4.156, 3.240, 3.244, 3.239 | 3.240 | 37.9 | 9.91 |
| tt | 4.232, 3.019, 3.019, 3.019 | 3.019 | 7.4 | 9.85 |
| compile_full | 12.802, 3.095, 3.094, 3.093 | 3.094 | 16.2 | 9.88 |
| compile_graph | 4.184, 3.240, 3.240, 3.240 | 3.240 | 37.1 | 9.91 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 14.10 | 1.02x |
| Inductor | 13.65 | 0.98x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 13.88 | 1.00x |

Selected: XPU graph. Tune time per shape: 23.5 s.

Logs: [`results/b580/logs/sdxl-768-r2/`](results/b580/logs/sdxl-768-r2/).

### sdxl-832x1216

Text to image, SDXL base 1.0 (`stabilityai/stable-diffusion-xl-base-1.0 @ 4621659`), 832x1216, 20 steps, guidance 5.0, Torch Tweak modules `['unet']`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 4.763, 3.689, 3.700, 3.706 | 3.700 | 8.8 | 11.18 |
| eager2 | 4.679, 3.684, 3.695, 3.699 | 3.695 | 6.0 | 11.18 |
| compile | 5.619, 3.880, 3.887, 3.921 | 3.887 | 30.0 | 11.22 |
| tt | 4.693, 3.692, 3.681, 3.680 | 3.681 | 6.0 | 11.18 |
| compile_full | 23.172, 3.805, 3.808, 3.819 | 3.808 | 14.7 | 11.15 |
| compile_graph | 5.650, 3.866, 3.880, 3.883 | 3.880 | 32.7 | 11.22 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 11.66 | 1.01x |
| Inductor | 11.09 | 0.96x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 11.60 | 1.00x |

Selected: Eager. Tune time per shape: 115.7 s.

Logs: [`results/b70/logs/sdxl-832x1216/`](results/b70/logs/sdxl-832x1216/).

**Arc B580**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 6.850, 4.935, 4.957, 4.961 | 4.957 | 7.7 | 11.06 |
| eager2 | 6.248, 4.963, 4.967, 4.971 | 4.967 | 7.2 | 11.06 |
| compile | 7.167, 5.053, 5.057, 5.058 | 5.057 | 37.3 | 11.12 |
| tt | 6.261, 4.947, 4.962, 4.966 | 4.962 | 7.4 | 11.06 |
| compile_full | 26.364, 4.938, 4.939, 4.941 | 4.939 | 16.1 | 11.08 |
| compile_graph | 7.055, 5.032, 5.051, 5.058 | 5.051 | 37.3 | 11.24 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 8.66 | 1.00x |
| Inductor | 8.65 | 1.00x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 8.65 | 1.00x |

Selected: Eager. Tune time per shape: 130.8 s.

Logs: [`results/b580/logs/sdxl-832x1216/`](results/b580/logs/sdxl-832x1216/).

### sdxl-1344x768

Text to image, SDXL base 1.0 (`stabilityai/stable-diffusion-xl-base-1.0 @ 4621659`), 1344x768, 20 steps, guidance 5.0, Torch Tweak modules `['unet']`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 5.177, 3.727, 3.735, 3.753 | 3.735 | 7.0 | 11.24 |
| eager2 | 5.225, 3.735, 3.741, 3.752 | 3.741 | 7.1 | 11.24 |
| compile | 34.100, 3.891, 3.896, 3.902 | 3.896 | 34.0 | 11.28 |
| tt | 5.224, 3.756, 3.711, 3.765 | 3.756 | 7.4 | 11.24 |
| compile_full | 21.155, 3.759, 3.758, 3.763 | 3.759 | 13.6 | 11.21 |
| compile_graph | 10.511, 3.903, 3.907, 3.898 | 3.903 | 34.2 | 11.28 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 11.60 | 1.01x |
| Inductor | 11.17 | 0.97x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 11.51 | 1.00x |

Selected: Eager. Tune time per shape: 108.8 s.

Logs: [`results/b70/logs/sdxl-1344x768/`](results/b70/logs/sdxl-1344x768/).

**Arc B580**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 6.486, 4.885, 4.904, 4.910 | 4.904 | 7.2 | 11.24 |
| eager2 | 6.525, 4.902, 4.910, 4.916 | 4.910 | 7.3 | 11.12 |
| compile | 40.227, 4.962, 4.973, 4.990 | 4.973 | 38.1 | 11.3 |
| tt | 6.524, 4.791, 4.813, 4.827 | 4.813 | 7.3 | 11.12 |
| compile_full | 25.422, 4.804, 4.821, 4.832 | 4.821 | 16.2 | 11.14 |
| compile_graph | 12.030, 4.956, 4.969, 4.988 | 4.969 | 38.0 | 11.18 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 8.78 | 1.00x |
| Inductor | 8.89 | 1.01x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 8.79 | 1.00x |

Selected: Inductor. Tune time per shape: 125.1 s.

Logs: [`results/b580/logs/sdxl-1344x768/`](results/b580/logs/sdxl-1344x768/).

### sdxl-1024

Text to image, SDXL base 1.0 (`stabilityai/stable-diffusion-xl-base-1.0 @ 4621659`), 1024x1024, 20 steps, guidance 5.0, Torch Tweak modules `['unet']`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 4.416, 3.763, 3.759, 3.774 | 3.763 | 7.0 | 11.28 |
| eager2 | 4.421, 3.777, 3.761, 3.778 | 3.777 | 7.5 | 11.28 |
| compile | 4.347, 3.893, 3.903, 3.917 | 3.903 | 33.8 | 11.32 |
| tt | 4.449, 3.706, 3.687, 3.689 | 3.689 | 7.3 | 11.34 |
| compile_full | 21.460, 3.855, 3.905, 3.885 | 3.885 | 14.7 | 11.76 |
| compile_graph | 4.450, 3.942, 3.921, 3.920 | 3.921 | 31.9 | 11.69 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 11.50 | 1.01x |
| Inductor | 11.15 | 0.98x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 11.36 | 1.00x |

Selected: XPU graph. Tune time per shape: 21.8 s.

Logs: [`results/b70/logs/sdxl-1024/`](results/b70/logs/sdxl-1024/).

**Arc B580**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 5.536, 4.758, 4.761, 4.764 | 4.761 | 7.3 | 11.28 |
| eager2 | 5.538, 4.768, 4.771, 4.772 | 4.771 | 7.1 | 11.28 |
| compile | 5.418, 4.926, 4.945, 4.953 | 4.945 | 37.6 | 11.22 |
| tt | 5.548, 4.741, 4.759, 4.762 | 4.759 | 7.5 | 11.28 |
| compile_full | 25.102, 4.798, 4.806, 4.812 | 4.806 | 23.8 | 11.19 |
| compile_graph | 6.451, 4.908, 4.913, 4.934 | 4.913 | 64.6 | 11.22 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 9.04 | 1.00x |
| Inductor | 8.89 | 0.99x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 9.01 | 1.00x |

Selected: Eager. Tune time per shape: 121.4 s.

Logs: [`results/b580/logs/sdxl-1024/`](results/b580/logs/sdxl-1024/).

### sdxl-1024-cfg1

Text to image, SDXL base 1.0 (`stabilityai/stable-diffusion-xl-base-1.0 @ 4621659`), 1024x1024, 20 steps, guidance 1.0, Torch Tweak modules `['unet']`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 2.590, 1.956, 1.959, 1.961 | 1.959 | 7.5 | 11.28 |
| eager2 | 2.620, 1.968, 1.970, 1.966 | 1.968 | 6.3 | 11.28 |
| compile | 2.539, 2.056, 2.051, 2.048 | 2.051 | 36.4 | 11.32 |
| tt | 2.732, 1.953, 1.939, 1.942 | 1.942 | 7.9 | 11.34 |
| compile_full | 9.851, 2.005, 2.003, 1.998 | 2.003 | 14.4 | 11.26 |
| compile_graph | 2.475, 2.028, 2.032, 2.035 | 2.032 | 32.8 | 11.32 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 11.53 | 1.02x |
| Inductor | 10.97 | 0.97x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 11.34 | 1.00x |

Selected: XPU graph. Tune time per shape: 23.5 s.

Logs: [`results/b70/logs/sdxl-1024-cfg1/`](results/b70/logs/sdxl-1024-cfg1/).

**Arc B580**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 3.286, 2.493, 2.495, 2.496 | 2.495 | 7.3 | 11.16 |
| eager2 | 3.269, 2.499, 2.498, 2.499 | 2.499 | 7.1 | 11.28 |
| compile | 3.088, 2.577, 2.582, 2.582 | 2.582 | 38.3 | 11.22 |
| tt | 3.274, 2.501, 2.497, 2.497 | 2.497 | 7.3 | 11.16 |
| compile_full | 11.776, 2.528, 2.522, 2.523 | 2.523 | 16.1 | 11.19 |
| compile_graph | 3.084, 2.576, 2.576, 2.578 | 2.576 | 36.6 | 11.22 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 9.05 | 1.00x |
| Inductor | 8.89 | 0.99x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 9.01 | 1.00x |

Selected: Eager. Tune time per shape: 25.0 s.

Logs: [`results/b580/logs/sdxl-1024-cfg1/`](results/b580/logs/sdxl-1024-cfg1/).

### sdxl-1024-unet-vae

Text to image, SDXL base 1.0 (`stabilityai/stable-diffusion-xl-base-1.0 @ 4621659`), 1024x1024, 20 steps, guidance 5.0, Torch Tweak modules `['unet', 'vae.decode']`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 4.398, 3.755, 3.765, 3.760 | 3.760 | 7.1 | 11.28 |
| tt | 4.445, 3.711, 3.687, 3.694 | 3.694 | 7.5 | 14.82 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 11.49 | 1.01x |
| Inductor | 11.13 | 0.98x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 11.35 | 1.00x |
| XPU graph | 6.31 | 1.00x |
| Inductor | failed: `CorrectnessMismatchError: vae.decode.0.TorchInductorBackend().output tensor 0 di` | |
| OpenVINO | failed: `CorrectnessValueError: Output tensor vae.decode.0.OpenVINOBackend(offload_module` | |
| Eager | 6.32 | 1.00x |

Selected: XPU graph, Eager. Tune time per shape: 21.9 s, 49.2 s.

Logs: [`results/b70/logs/sdxl-1024-unet-vae/`](results/b70/logs/sdxl-1024-unet-vae/).

**Arc B580**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 5.526, 4.741, 4.752, 4.757 | 4.752 | 7.5 | 11.16 |
| tt | failed, exit -15 | | | |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 9.05 | 1.00x |
| Inductor | 8.86 | 0.98x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 9.01 | 1.00x |
| XPU graph | failed: `OutOfMemoryError: XPU out of memory. Tried to allocate 512.00 MiB. GPU 0 has a t` | |
| Inductor | failed: `CorrectnessMismatchError: vae.decode.0.TorchInductorBackend().output tensor 0 di` | |
| OpenVINO | failed: `RuntimeError: level_zero backend failed with error: 39 (UR_RESULT_ERROR_OUT_OF_D` | |

Selected: Eager.

Logs: [`results/b580/logs/sdxl-1024-unet-vae/`](results/b580/logs/sdxl-1024-unet-vae/).

### sdxl-512-4steps

Text to image, SDXL base 1.0 (`stabilityai/stable-diffusion-xl-base-1.0 @ 4621659`), 512x512, 4 steps, guidance 5.0, Torch Tweak modules `['unet']`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 0.423, 0.421, 0.410, 0.429 | 0.421 | 7.0 | 8.26 |
| eager2 | 0.412, 0.408, 0.418, 0.406 | 0.408 | 7.3 | 8.26 |
| compile | 0.383, 0.376, 0.382, 0.374 | 0.376 | 33.8 | 8.31 |
| tt | 0.418, 0.353, 0.334, 0.328 | 0.334 | 7.2 | 8.55 |
| compile_full | 0.368, 0.361, 0.366, 0.375 | 0.366 | 14.8 | 8.24 |
| compile_graph | 0.375, 0.371, 0.371, 0.370 | 0.371 | 31.7 | 8.31 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 30.96 | 1.46x |
| Inductor | 26.15 | 1.23x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 21.19 | 1.00x |

Selected: XPU graph. Tune time per shape: 19.0 s.

Logs: [`results/b70/logs/sdxl-512-4steps/`](results/b70/logs/sdxl-512-4steps/).

**Arc B580**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 0.471, 0.458, 0.457, 0.458 | 0.458 | 7.2 | 8.14 |
| eager2 | 0.501, 0.495, 0.493, 0.494 | 0.494 | 7.3 | 8.14 |
| compile | 0.447, 0.443, 0.441, 0.441 | 0.441 | 38.1 | 8.21 |
| tt | 0.468, 0.390, 0.386, 0.385 | 0.386 | 7.4 | 8.4 |
| compile_full | 0.433, 0.428, 0.427, 0.426 | 0.427 | 16.1 | 8.17 |
| compile_graph | 0.445, 0.441, 0.440, 0.439 | 0.440 | 37.3 | 8.33 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 27.01 | 1.45x |
| Inductor | 23.33 | 1.26x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 18.57 | 1.00x |

Selected: XPU graph. Tune time per shape: 21.3 s.

Logs: [`results/b580/logs/sdxl-512-4steps/`](results/b580/logs/sdxl-512-4steps/).

### sdxl-mixed-512-768-1024

Text to image, SDXL base 1.0 (`stabilityai/stable-diffusion-xl-base-1.0 @ 4621659`), 512x512, 768x768, 1024x1024, 20 steps, guidance 5.0, Torch Tweak modules `['unet']`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 1.730, 3.218, 4.427, 1.745, 2.328, 3.763, 1.709, 2.368, 3.780, 1.754, 2.337, 3.769 | 2.337 | 13.7 | 11.97 |
| compile | 1.594, 3.307, 4.304, 1.614, 2.581, 3.924, 1.594, 2.595, 3.926, 1.587, 2.634, 3.927 | 2.595 | 32.2 | 12.02 |
| tt | 1.741, 3.207, 4.372, 1.393, 2.277, 3.679, 1.370, 2.290, 3.697, 1.371, 2.299, 3.705 | 2.290 | 7.6 | 12.83 |
| compile_full | 1.559, 10.936, 11.956, 1.563, 2.531, 3.792, 1.563, 2.554, 3.789, 1.544, 2.531, 3.795 | 2.531 | 15.0 | 11.95 |
| compile_graph | 1.601, 3.339, 4.328, 1.611, 2.588, 3.914, 1.610, 2.587, 3.929, 1.608, 2.597, 3.936 | 2.588 | 32.3 | 12.02 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 30.82 | 1.32x |
| Inductor | 26.92 | 1.15x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 23.39 | 1.00x |
| XPU graph | 18.64 | 1.04x |
| Inductor | 15.95 | 0.89x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 17.98 | 1.00x |
| XPU graph | 11.52 | 1.01x |
| Inductor | 10.62 | 0.93x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 11.39 | 1.00x |

Selected: XPU graph, XPU graph, XPU graph. Tune time per shape: 18.3 s, 182.1 s, 12.5 s.

Logs: [`results/b70/logs/sdxl-mixed-512-768-1024/`](results/b70/logs/sdxl-mixed-512-768-1024/).

**Arc B580**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 1.970, 4.218, 5.499, 2.060, 3.066, 4.760, 2.069, 3.080, 4.768, 2.035, 3.085, 4.788 | 3.080 | 9.3 | 11.85 |
| compile | 1.854, 4.162, 5.419, 1.857, 3.244, 4.961, 1.855, 3.248, 4.970, 1.856, 3.259, 4.979 | 3.248 | 38.0 | 11.92 |
| tt | 1.981, 4.225, 5.524, 1.581, 3.016, 4.814, 1.729, 3.025, 4.781, 1.587, 3.029, 4.783 | 3.025 | 7.4 | 11.88 |
| compile_full | 1.787, 23.831, 14.309, 1.793, 3.099, 4.805, 1.789, 3.108, 4.816, 1.789, 3.127, 4.826 | 3.108 | 16.2 | 11.88 |
| compile_graph | 1.858, 4.157, 5.411, 1.860, 3.243, 4.948, 1.858, 3.246, 4.968, 1.863, 3.250, 4.974 | 3.246 | 35.7 | 11.92 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 26.91 | 1.38x |
| Inductor | 23.29 | 1.19x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 19.55 | 1.00x |
| XPU graph | 14.08 | 1.01x |
| Inductor | 12.60 | 0.91x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 13.92 | 1.00x |
| XPU graph | 9.07 | 1.01x |
| Inductor | 8.31 | 0.92x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 8.99 | 1.00x |

Selected: XPU graph, XPU graph, Eager. Tune time per shape: 21.5 s, 220.5 s, 14.4 s.

Logs: [`results/b580/logs/sdxl-mixed-512-768-1024/`](results/b580/logs/sdxl-mixed-512-768-1024/).

### klein-512

Text to image, FLUX.2 klein 4B (`black-forest-labs/FLUX.2-klein-4B @ e7b7dc2`), 512x512, 4 steps, guidance 1.0, Torch Tweak modules `['transformer']`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 0.575, 0.580, 0.580, 0.578 | 0.580 | 13.6 | 16.68 |
| eager2 | 0.583, 0.577, 0.579, 0.581 | 0.579 | 14.4 | 16.68 |
| compile | 0.515, 0.519, 0.520, 0.521 | 0.520 | 25.3 | 16.68 |
| tt | 0.576, 0.531, 0.519, 0.519 | 0.519 | 7.6 | 17.0 |
| compile_full | 10.927, 0.519, 0.523, 0.521 | 0.521 | 46.2 | 16.62 |
| compile_graph | 0.517, 0.518, 0.519, 0.523 | 0.519 | 21.6 | 16.68 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 8.48 | 1.00x |
| Inductor | 9.59 | 1.13x |
| OpenVINO | failed: `RuntimeError: We found a fake tensor in the exported program constant's list. Th` | |
| Eager | 8.48 | 1.00x |

Selected: Inductor. Tune time per shape: 47.5 s.

Logs: [`results/b70/logs/klein-512/`](results/b70/logs/klein-512/).

### klein-1360x768

Text to image, FLUX.2 klein 4B (`black-forest-labs/FLUX.2-klein-4B @ e7b7dc2`), 1360x768, 4 steps, guidance 1.0, Torch Tweak modules `['transformer']`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 2.738, 1.899, 1.904, 1.909 | 1.904 | 7.5 | 19.8 |
| eager2 | 2.231, 1.898, 1.910, 1.912 | 1.910 | 7.3 | 19.8 |
| compile | 2.001, 1.676, 1.678, 1.681 | 1.678 | 11.5 | 19.8 |
| tt | 2.229, 1.680, 1.673, 1.678 | 1.678 | 7.7 | 20.27 |
| compile_full | 12.963, 1.670, 1.671, 1.672 | 1.671 | 17.4 | 19.74 |
| compile_graph | 2.042, 1.674, 1.679, 1.681 | 1.679 | 11.0 | 19.8 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 2.40 | 1.00x |
| Inductor | 2.79 | 1.16x |
| OpenVINO | failed: `RuntimeError: We found a fake tensor in the exported program constant's list. Th` | |
| Eager | 2.40 | 1.00x |

Selected: Inductor. Tune time per shape: 60.6 s.

Logs: [`results/b70/logs/klein-1360x768/`](results/b70/logs/klein-1360x768/).

### klein-1024

Text to image, FLUX.2 klein 4B (`black-forest-labs/FLUX.2-klein-4B @ e7b7dc2`), 1024x1024, 4 steps, guidance 1.0, Torch Tweak modules `['transformer']`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 2.063, 1.898, 1.892, 1.897 | 1.897 | 7.7 | 19.81 |
| eager2 | 2.070, 1.893, 1.898, 1.901 | 1.898 | 7.3 | 19.81 |
| compile | 1.830, 1.665, 1.667, 1.670 | 1.667 | 11.2 | 19.81 |
| tt | 2.066, 1.665, 1.664, 1.668 | 1.665 | 7.1 | 20.28 |
| compile_full | 11.956, 1.657, 1.664, 1.663 | 1.663 | 15.6 | 19.75 |
| compile_graph | 1.846, 1.678, 1.680, 1.668 | 1.678 | 15.9 | 19.81 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 2.40 | 1.00x |
| Inductor | 2.79 | 1.16x |
| OpenVINO | failed: `RuntimeError: We found a fake tensor in the exported program constant's list. Th` | |
| Eager | 2.40 | 1.00x |

Selected: Inductor. Tune time per shape: 63.9 s.

Logs: [`results/b70/logs/klein-1024/`](results/b70/logs/klein-1024/).

### schnell-fp8-1024

Text to image, FLUX.1 schnell, FP8 (`black-forest-labs/FLUX.1-schnell @ 741f7c3`), 1024x1024, 4 steps, guidance 0.0, Torch Tweak modules `['transformer']`, engine options `{"quantization": "fp8"}`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 4.056, 3.999, 4.003, 3.997 | 3.999 | 30.6 | 28.47 |
| eager2 | 4.058, 3.993, 3.999, 3.993 | 3.993 | 34.1 | 28.48 |
| compile | 3.538, 3.444, 3.453, 3.451 | 3.451 | 49.6 | 28.4 |
| tt | 4.060, 3.423, 3.422, 3.428 | 3.423 | 38.0 | 28.47 |
| compile_full | 33.158, 3.411, 3.417, 3.430 | 3.417 | 85.4 | 28.17 |
| compile_graph | 3.517, 3.459, 3.456, 3.455 | 3.456 | 40.8 | 28.4 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | failed: `RuntimeError: XPU graph output differs from eager (max abs 1.03125)` | |
| Inductor | 1.29 | 1.19x |
| OpenVINO | failed: `RuntimeError: We found a fake tensor in the exported program constant's list. Th` | |
| Eager | 1.08 | 1.00x |

Selected: Inductor. Tune time per shape: 115.8 s.

Logs: [`results/b70/logs/schnell-fp8-1024/`](results/b70/logs/schnell-fp8-1024/).

### zimage-512

Text to image, Z-Image Turbo (`Tongyi-MAI/Z-Image-Turbo @ f332072`), 512x512, 9 steps, guidance 0.0, Torch Tweak modules `['transformer']`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 1.752, 1.760, 1.757, 1.758 | 1.758 | 9.5 | 21.22 |
| eager2 | 1.752, 1.760, 1.759, 1.758 | 1.759 | 8.9 | 21.22 |
| compile | 1.233, 1.243, 1.244, 1.248 | 1.244 | 10.5 | 21.21 |
| tt | 1.753, 1.772, 1.744, 1.754 | 1.754 | 9.0 | 21.47 |
| compile_full | 18.923, 1.235, 1.238, 1.240 | 1.238 | 26.4 | 20.84 |
| compile_graph | 1.367, 1.242, 1.238, 1.241 | 1.241 | 16.8 | 21.83 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 5.48 | 0.99x |
| Inductor | failed: `CorrectnessMismatchError: transformer.0.TorchInductorBackend().output tensor 0 d` | |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 5.51 | 1.00x |

Selected: Eager. Tune time per shape: 59.5 s.

Logs: [`results/b70/logs/zimage-512/`](results/b70/logs/zimage-512/).

### zimage-720x1280

Text to image, Z-Image Turbo (`Tongyi-MAI/Z-Image-Turbo @ f332072`), 1280x720, 9 steps, guidance 0.0, Torch Tweak modules `['transformer']`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 6.524, 6.444, 6.457, 6.457 | 6.457 | 22.5 | 23.96 |
| eager2 | 6.517, 6.455, 6.457, 6.457 | 6.457 | 9.3 | 23.96 |
| compile | 4.251, 4.184, 4.176, 4.193 | 4.184 | 18.9 | 23.95 |
| tt | 6.536, 4.132, 4.143, 4.134 | 4.134 | 9.9 | 23.96 |
| compile_full | 23.096, 4.122, 4.122, 4.146 | 4.122 | 80.0 | 23.5 |
| compile_graph | 4.703, 4.157, 4.161, 4.168 | 4.161 | 24.4 | 25.01 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 1.44 | 1.00x |
| Inductor | 2.30 | 1.60x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 1.44 | 1.00x |

Selected: Inductor. Tune time per shape: 110.8 s.

Logs: [`results/b70/logs/zimage-720x1280/`](results/b70/logs/zimage-720x1280/).

### zimage-1024

Text to image, Z-Image Turbo (`Tongyi-MAI/Z-Image-Turbo @ f332072`), 1024x1024, 9 steps, guidance 0.0, Torch Tweak modules `['transformer']`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 7.343, 7.287, 7.297, 7.298 | 7.297 | 10.4 | 24.55 |
| eager2 | 7.352, 7.294, 7.295, 7.293 | 7.294 | 9.0 | 24.55 |
| compile | 4.804, 4.726, 4.740, 4.761 | 4.740 | 10.7 | 24.54 |
| tt | 7.358, 7.326, 7.307, 7.304 | 7.307 | 9.0 | 24.55 |
| compile_full | 23.585, 4.671, 4.698, 4.669 | 4.671 | 25.9 | 24.17 |
| compile_graph | 5.304, 4.713, 4.739, 4.725 | 4.725 | 15.8 | 25.3 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 1.28 | 1.00x |
| Inductor | failed: `CorrectnessMismatchError: transformer.0.TorchInductorBackend().output tensor 0 d` | |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 1.28 | 1.00x |

Selected: Eager. Tune time per shape: 92.5 s.

Logs: [`results/b70/logs/zimage-1024/`](results/b70/logs/zimage-1024/).

### wan22-5b-480x832-49f

Text to video, Wan2.2 TI2V 5B (`Wan-AI/Wan2.2-TI2V-5B-Diffusers @ b8fff73`), 832x480, 49 frames, 20 steps, guidance 5.0, Torch Tweak modules `['transformer']`, engine options `{"flow_shift": 5.0, "vae_use_tiling": true}`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 46.800, 36.800, 36.845 | 36.8 | 21.0 | 23.9 |
| compile | 35.002, 28.516, 28.540 | 28.5 | 17.1 | 23.67 |
| tt | 43.066, 27.975, 27.929 | 28.0 | 11.9 | 23.75 |
| compile_full | 43.643, 27.951, 27.936 | 28.0 | 33.2 | 23.52 |
| compile_graph | 35.393, 28.551, 28.523 | 28.6 | 28.9 | 23.9 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 1.41 | 1.00x |
| Inductor | 2.06 | 1.46x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 1.41 | 1.00x |

Selected: Inductor. Tune time per shape: 79.9 s.

Logs: [`results/b70/logs/wan22-5b-480x832-49f/`](results/b70/logs/wan22-5b-480x832-49f/).

### wan22-5b-704x1280-33f

Text to video, Wan2.2 TI2V 5B (`Wan-AI/Wan2.2-TI2V-5B-Diffusers @ b8fff73`), 1280x704, 33 frames, 20 steps, guidance 5.0, Torch Tweak modules `['transformer']`, engine options `{"flow_shift": 5.0, "vae_use_tiling": true}`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 66.219, 59.218, 58.907 | 59.2 | 30.2 | 24.56 |
| eager2 | 64.580, 59.011, 58.980 | 59.0 | 13.0 | 24.56 |
| compile | 52.716, 46.659, 46.655 | 46.7 | 20.2 | 24.11 |
| tt | 64.403, 45.739, 45.707 | 45.7 | 12.0 | 24.48 |
| compile_full | 60.738, 45.884, 45.849 | 45.9 | 52.4 | 24.11 |
| compile_graph | 52.889, 46.823, 46.701 | 46.8 | 34.3 | 24.75 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 0.85 | 1.00x |
| Inductor | 1.19 | 1.40x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 0.85 | 1.00x |

Selected: Inductor. Tune time per shape: 108.0 s.

Logs: [`results/b70/logs/wan22-5b-704x1280-33f/`](results/b70/logs/wan22-5b-704x1280-33f/).

### wan22-5b-704x1280-121f

Text to video, Wan2.2 TI2V 5B (`Wan-AI/Wan2.2-TI2V-5B-Diffusers @ b8fff73`), 1280x704, 121 frames, 20 steps, guidance 5.0, Torch Tweak modules `['transformer']`, engine options `{"flow_shift": 5.0, "vae_use_tiling": true}`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 283.694, 279.537 | 279.5 | 17.0 | 27.77 |
| compile | 242.586, 237.934 | 237.9 | 13.5 | 26.58 |
| tt | 284.150, 234.226 | 234.2 | 12.3 | 29.05 |
| compile_full | 251.673, 234.354 | 234.4 | 23.6 | 26.19 |
| compile_graph | 248.392, 238.505 | 238.5 | 14.4 | 27.77 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 0.17 | 1.00x |
| Inductor | 0.21 | 1.24x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 0.17 | 1.00x |

Selected: Inductor. Tune time per shape: 383.4 s.

Logs: [`results/b70/logs/wan22-5b-704x1280-121f/`](results/b70/logs/wan22-5b-704x1280-121f/).

### wan-256x448-17f

Text to video, Wan2.1 T2V 1.3B (`Wan-AI/Wan2.1-T2V-1.3B-Diffusers @ 0fad780`), 448x256, 17 frames, 20 steps, guidance 5.0, Torch Tweak modules `['transformer']`, engine options `{"flow_shift": 3.0}`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 8.703, 4.829, 4.835 | 4.835 | 9.5 | 16.57 |
| eager2 | 8.030, 4.827, 4.835 | 4.835 | 9.5 | 16.57 |
| compile | 6.633, 3.464, 3.476 | 3.476 | 11.0 | 16.57 |
| tt | 7.999, 3.376, 3.370 | 3.376 | 9.4 | 16.55 |
| compile_full | 16.814, 3.360, 3.372 | 3.372 | 17.9 | 16.43 |
| compile_graph | 6.918, 3.460, 3.460 | 3.460 | 13.6 | 17.08 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 9.23 | 1.00x |
| Inductor | 13.54 | 1.47x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 9.24 | 1.00x |

Selected: Inductor. Tune time per shape: 41.4 s.

Logs: [`results/b70/logs/wan-256x448-17f/`](results/b70/logs/wan-256x448-17f/).

### wan-480x832-33f

Text to video, Wan2.1 T2V 1.3B (`Wan-AI/Wan2.1-T2V-1.3B-Diffusers @ 0fad780`), 832x480, 33 frames, 20 steps, guidance 5.0, Torch Tweak modules `['transformer']`, engine options `{"flow_shift": 3.0}`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 52.056, 42.289, 42.503 | 42.5 | 18.7 | 21.19 |
| eager2 | 51.491, 42.525, 42.584 | 42.6 | 14.7 | 21.19 |
| compile | 40.838, 31.213, 31.251 | 31.3 | 18.3 | 21.11 |
| tt | 51.603, 30.487, 30.508 | 30.5 | 9.5 | 21.19 |
| compile_full | 49.474, 30.505, 30.549 | 30.5 | 43.8 | 20.96 |
| compile_graph | 41.176, 31.181, 31.204 | 31.2 | 20.9 | 21.27 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 0.99 | 0.99x |
| Inductor | 1.42 | 1.42x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 1.00 | 1.00x |

Selected: Inductor. Tune time per shape: 93.0 s.

Logs: [`results/b70/logs/wan-480x832-33f/`](results/b70/logs/wan-480x832-33f/).

### wan-480x832-81f

Text to video, Wan2.1 T2V 1.3B (`Wan-AI/Wan2.1-T2V-1.3B-Diffusers @ 0fad780`), 832x480, 81 frames, 20 steps, guidance 5.0, Torch Tweak modules `['transformer']`, engine options `{"flow_shift": 3.0}`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 148.790, 139.908 | 139.9 | 9.6 | 21.33 |
| compile | 124.186, 115.155 | 115.2 | 11.3 | 21.17 |
| tt | 148.926, 112.747 | 112.7 | 9.8 | 21.18 |
| compile_full | 131.867, 113.182 | 113.2 | 14.9 | 21.42 |
| compile_graph | 127.619, 115.442 | 115.4 | 12.9 | 22.52 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 0.30 | 1.00x |
| Inductor | 0.37 | 1.23x |
| OpenVINO | failed: `OpConversionFailure: Check 'false' failed at src/frontends/common_translators/sr` | |
| Eager | 0.30 | 1.00x |

Selected: Inductor. Tune time per shape: 227.7 s.

Logs: [`results/b70/logs/wan-480x832-81f/`](results/b70/logs/wan-480x832-81f/).

### sana-480x832-33f

Text to video, SANA-Video 2B 480p (`Efficient-Large-Model/SANA-Video_2B_480p_diffusers @ db5f398`), 832x480, 33 frames, 20 steps, guidance 6.0, Torch Tweak modules `['transformer']`.

**Arc Pro B70**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 83.425, 45.800, 45.810 | 45.8 | 51.3 | 26.33 |
| eager2 | 82.202, 45.813, 45.804 | 45.8 | 42.0 | 26.33 |
| compile | 82.219, 45.790, 45.803 | 45.8 | 41.9 | 26.33 |
| tt | 82.208, 34.837, 34.698 | 34.8 | 42.0 | 31.82 |
| compile_full | 89.265, 34.861, 34.739 | 34.9 | 90.4 | 26.37 |
| compile_graph | 82.405, 45.872, 45.910 | 45.9 | 48.5 | 26.33 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 0.54 | 1.00x |
| Inductor | 0.77 | 1.43x |
| OpenVINO | failed: `CorrectnessValueError: Output tensor transformer.0.OpenVINOBackend(offload_modul` | |
| Eager | 0.54 | 1.00x |

Selected: Inductor. Tune time per shape: 244.6 s.

Logs: [`results/b70/logs/sana-480x832-33f/`](results/b70/logs/sana-480x832-33f/).

**Arc B580**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | failed, exit 1 | | | |
| eager2 | failed, exit 1 | | | |
| compile | failed, exit 1 | | | |
| tt | failed, exit 1 | | | |

Logs: [`results/b580/logs/sana-480x832-33f/`](results/b580/logs/sana-480x832-33f/).

### sana-480x832-81f

Text to video, SANA-Video 2B 480p (`Efficient-Large-Model/SANA-Video_2B_480p_diffusers @ db5f398`), 832x480, 81 frames, 20 steps, guidance 6.0, Torch Tweak modules `['transformer']`.

**Arc Pro B70** (repeat `sana-480x832-81f-r2`)

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | 144.377, 108.047, 107.932, 107.869 | 107.9 | 45.5 | 26.18 |
| compile | 144.161, 107.817 | 107.8 | 42.0 | 26.18 |
| tt | 144.161, 111.378, 83.317, 83.347 | 83.3 | 42.0 | 31.89 |
| compile_full | 135.144, 82.916, 82.910, 82.922 | 82.9 | 58.2 | 27.02 |
| compile_graph | 144.427, 107.894, 107.834, 107.836 | 107.8 | 44.6 | 26.18 |

| Backend | Profiled throughput, samples/s | Relative to eager |
|---|---|---|
| XPU graph | 0.23 | 1.00x |
| Inductor | 0.32 | 1.39x |
| OpenVINO | failed: `CorrectnessValueError: Output tensor transformer.0.OpenVINOBackend(offload_modul` | |
| Eager | 0.23 | 1.00x |

Selected: Inductor. Tune time per shape: 714.7 s.

Logs: [`results/b70/logs/sana-480x832-81f-r2/`](results/b70/logs/sana-480x832-81f-r2/).

**Arc B580**

| Mode | Requests s | Warm median s | Init s | Peak GiB |
|---|---|---|---|---|
| eager | failed, exit 1 | | | |
| compile | failed, exit 1 | | | |
| tt | failed, exit 1 | | | |

Logs: [`results/b580/logs/sana-480x832-81f/`](results/b580/logs/sana-480x832-81f/).
<!-- END details -->
