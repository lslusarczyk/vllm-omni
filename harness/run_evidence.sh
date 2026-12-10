#!/bin/bash
# Usage: run_evidence.sh OUT_DIR SHA SIZE...  Runs eager twice, torch.compile, and Torch Tweak per size.
set -u
out=$1 sha=$2; shift 2
model=${MODEL:-/root/.cache/huggingface/hub/models--stabilityai--stable-diffusion-xl-base-1.0/snapshots/462165984030d82259a11f4367a4eed129e94a7b}
py=${PY:-python}
mkdir -p "$out"
for size in "$@"; do
  common=(--model "$model" --size "$size" --requests 4 --sha "$sha")
  $py idle_e2e.py "${common[@]}" --idle 0 --no-tt --enforce-eager --save "$out/eager_$size" > "$out/eager_$size.log" 2>&1
  $py idle_e2e.py "${common[@]}" --idle 0 --no-tt --enforce-eager --save "$out/eager2_$size" > "$out/eager2_$size.log" 2>&1
  $py idle_e2e.py "${common[@]}" --idle 0 --no-tt --save "$out/compile_$size" > "$out/compile_$size.log" 2>&1
  TORCH_TWEAK_CACHE_DIR="$out/cache_$size" $py idle_e2e.py "${common[@]}" --idle 240 --save "$out/tt_$size" > "$out/tt_$size.log" 2>&1
  for seed in 42 43 44 45; do
    $py png_psnr.py "$out/eager_${size}_seed$seed.png" "$out/eager2_${size}_seed$seed.png" "$out/compile_${size}_seed$seed.png" "$out/tt_${size}_seed$seed.png"
  done > "$out/psnr_$size.log" 2>&1
done
echo done > "$out/done"
