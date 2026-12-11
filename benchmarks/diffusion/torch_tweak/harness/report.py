"""Build the tables and figures of PERFORMANCE.md from the results of run_matrix.py.

Usage: report.py --root benchmarks/diffusion/torch_tweak [--report PERFORMANCE.md]

Reads results/<gpu>/results.jsonl and cases/*.json under --root, writes figures/*.svg and
figures/samples-<gpu>.png, and replaces the text between `<!-- BEGIN name -->` and
`<!-- END name -->` in the report.
"""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "torch-tweak-report"
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

GPUS = {"b70": "Arc Pro B70", "b580": "Arc B580"}

# A repeated run replaces the first one. PERFORMANCE.md lists both and gives the reason.
REPEATS = {
    "b70": {"sana-480x832-81f": "sana-480x832-81f-r2"},
    "b580": {"sdxl-512": "sdxl-512-r2", "sdxl-768": "sdxl-768-r2"},
}

# Runs that left no record in results.jsonl.
UNRECORDED_FAILURES = [
    (
        "b580",
        "wan-256x448-17f",
        "eager",
        (
            "RuntimeError: level_zero backend failed with error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES) "
            "at startup; the process did not exit and was stopped"
        ),
    ),
]

BACKENDS = {
    "XPUGraphBackend": "XPU graph",
    "TorchInductorBackend": "Inductor",
    "OpenVINOBackend": "OpenVINO",
    "TorchEagerBackend": "Eager",
}

FAMILIES = [
    ("sdxl", "SDXL base 1.0", "Text to image"),
    ("klein", "FLUX.2 klein 4B", "Text to image"),
    ("schnell", "FLUX.1 schnell, FP8", "Text to image"),
    ("zimage", "Z-Image Turbo", "Text to image"),
    ("wan22", "Wan2.2 TI2V 5B", "Text to video"),
    ("wan", "Wan2.1 T2V 1.3B", "Text to video"),
    ("sana", "SANA-Video 2B 480p", "Text to video"),
]

COLORS = {
    "compile": "#8c8c8c",
    "tt": "#1f77b4",
    "eager2": "#d9a441",
    "compile_full": "#ff7f0e",
    "compile_graph": "#2ca02c",
}

# vLLM-Omni options measured next to Torch Tweak, with their labels.
OMNI_MODES = {"compile_full": "torch.compile, full and static", "compile_graph": "torch.compile + graph"}


def backend_name(text: str) -> str:
    for key, name in BACKENDS.items():
        if text.startswith(key):
            return name
    return text


def family(tag: str) -> tuple[str, str]:
    for prefix, model, task in FAMILIES:
        if tag.startswith(prefix + "-"):
            return model, task
    return tag, ""


def model_revision(path: str) -> str:
    match = re.search(r"models--([^/]+?)--([^/]+)/snapshots/([0-9a-f]{7})", path)
    return f"{match[1]}/{match[2]} @ {match[3]}" if match else path


def load_cases(root: Path) -> dict[str, dict]:
    cases = {}
    for path in sorted((root / "cases").glob("*.json")):
        for case in json.loads(path.read_text()):
            cases.setdefault(case["tag"], case)
    return cases


def load_results(path: Path) -> tuple[dict, dict]:
    runs, psnr = defaultdict(dict), {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if "psnr" in record:
            merged = psnr.setdefault(record["tag"], {})
            for seed, scores in record["psnr"].items():
                merged.setdefault(seed, {}).update(scores)
        else:
            runs[record["tag"]][record["mode"]] = record
    return runs, psnr


def input_of(case: dict) -> str:
    if case.get("sizes"):
        return case["sizes"].replace(",", ", ")
    size = f"{case['width']}x{case['height']}"
    return f"{size}, {case['frames']} frames" if case.get("frames") else size


def rows_of(tag: str, modes: dict) -> list[tuple[str, dict]]:
    """One row per size: (label, {mode: warm median s})."""
    per_mode = {}
    for mode, record in modes.items():
        result = record.get("result")
        if not result:
            continue
        height, width = result["shape"][:2]
        per_mode[mode] = result.get("warm_median_per_size_s") or {f"{height}x{width}": result["warm_median_s"]}
    if not per_mode:
        return [(tag, {})]
    sizes = list(next(iter(per_mode.values())))
    rows = []
    for size in sizes:
        height, width = size.split("x")
        label = tag if len(sizes) == 1 else f"{tag} @ {width}x{height}"
        rows.append(
            (
                label,
                {mode: values[size] for mode, values in per_mode.items() if size in values},
            )
        )
    return rows


def selected_backends(record: dict | None) -> list[str]:
    return [backend_name(text.split(" for module")[0]) for text in (record or {}).get("selected", [])]


def tune_seconds(record: dict | None) -> list[float]:
    return [seconds for _, seconds in ((record or {}).get("result") or {}).get("tunes", [])]


def geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else float("nan")


def collect(root: Path):
    cases = load_cases(root)
    data = {}
    for gpu in GPUS:
        runs, psnr = load_results(root / "results" / gpu / "results.jsonl")
        repeats = REPEATS.get(gpu, {})
        entries = []
        for tag, modes in runs.items():
            if tag in repeats:
                continue
            base = tag.removesuffix("-r2")
            if base in repeats:
                modes = {**runs[base], **modes}
            case = cases.get(tag) or cases.get(base)
            tt = modes.get("tt")
            for label, times in rows_of(tag, modes):
                eager = min(t for m, t in times.items() if m in ("eager", "eager2")) if "eager" in times else None
                entries.append(
                    {
                        "tag": tag,
                        "base": base,
                        "label": label.replace(tag, base),
                        "case": case,
                        "times": times,
                        "eager": eager,
                        "selected": selected_backends(tt),
                        "tunes": tune_seconds(tt),
                        "modes": modes,
                        "psnr": psnr.get(tag, {}),
                        "failed": {m: r for m, r in modes.items() if r["exit"] != 0 or not r.get("result")},
                    }
                )
        data[gpu] = sorted(entries, key=lambda e: order_key(e, cases))
    return cases, data


def order_key(entry: dict, cases: dict) -> tuple:
    prefixes = [prefix for prefix, _, _ in FAMILIES]
    index = next(i for i, p in enumerate(prefixes) if entry["base"].startswith(p + "-"))
    case = entry["case"]
    mixed = bool(case.get("sizes"))
    steps_first = case["steps"]
    if "@" in entry["label"]:
        width, height = map(int, entry["label"].split("@ ")[1].split("x"))
    else:
        width, height = case["width"], case["height"]
    return (
        index,
        mixed,
        -steps_first,
        width * height * (case.get("frames") or 1),
        entry["label"],
    )


def fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}" if value < 10 else f"{value:.1f}"


def speedup(entry: dict, mode: str) -> float | None:
    value = entry["times"].get(mode)
    return entry["eager"] / value if value and entry["eager"] else None


def summary_table(data: dict) -> str:
    lines = []
    for gpu, name in GPUS.items():
        lines += [
            f"**{name}**",
            "",
            (
                "| Case | Model | Input | Steps | Eager s | torch.compile s | Full static s | Torch Tweak s | Selected "
                "| Tune s |"
            ),
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        tt_gains, compile_gains, full_gains, tt_over_compile = [], [], [], []
        for entry in data[gpu]:
            case = entry["case"]
            model, _ = family(entry["base"])
            if entry["failed"] and not entry["times"]:
                lines.append(
                    f"| [{entry['label']}](#{entry['base']}) | {model} | {input_of(case)} | {case['steps']} "
                    "| failed | failed | failed | failed | | |"
                )
                continue
            s_tt, s_compile = speedup(entry, "tt"), speedup(entry, "compile")
            tt_cell = f"{fmt(entry['times'].get('tt'))} (**{s_tt:.2f}x**)" if s_tt else "failed"
            compile_cell = f"{fmt(entry['times'].get('compile'))} ({s_compile:.2f}x)" if s_compile else "-"
            s_full = speedup(entry, "compile_full")
            full_cell = f"{fmt(entry['times'].get('compile_full'))} ({s_full:.2f}x)" if s_full else "not run"
            if s_full:
                full_gains.append(s_full)
            if s_tt:
                tt_gains.append(s_tt)
            if s_compile:
                compile_gains.append(s_compile)
            if s_tt and s_compile:
                tt_over_compile.append(s_tt / s_compile)
            selected = (", ".join(sorted(set(entry["selected"]))) if s_tt else "") or "-"
            tunes = (" + ".join(f"{t:.0f}" for t in entry["tunes"]) if s_tt else "") or "-"
            if not s_tt and "tt" in entry["failed"]:
                tt_cell = "[failed](#where-it-fails)"
            shape = input_of(case) if "@" not in entry["label"] else entry["label"].split("@ ")[1]
            lines.append(
                f"| [{entry['label']}](#{entry['base']}) | {model} | {shape} "
                f"| {case['steps']} | {fmt(entry['eager'])} | {compile_cell} | {full_cell} | {tt_cell} | {selected} | {tunes} |"
            )
        lines += [
            (
                f"| **Geometric mean** | | | | | **{geomean(compile_gains):.2f}x** over {len(compile_gains)} rows "
                f"| **{geomean(full_gains):.2f}x** over {len(full_gains)} rows "
                f"| **{geomean(tt_gains):.2f}x** over {len(tt_gains)} rows | Torch Tweak over torch.compile: "
                f"**{geomean(tt_over_compile):.2f}x** | |"
            ),
            "",
        ]
    return "\n".join(lines).rstrip()


def backends_table(data: dict) -> str:
    lines = [
        "| GPU | XPU graph | Inductor | OpenVINO | Eager | Shapes tuned |",
        "|---|---|---|---|---|---|",
    ]
    for gpu, name in GPUS.items():
        counts = Counter()
        seen = set()
        for entry in data[gpu]:
            if entry["tag"] in seen:
                continue
            seen.add(entry["tag"])
            counts.update(entry["selected"])
        total = sum(counts.values())
        lines.append(
            f"| {name} | {counts['XPU graph']} | {counts['Inductor']} | {counts['OpenVINO']} "
            f"| {counts['Eager']} | {total} |"
        )
    return "\n".join(lines)


def candidates_of(record: dict | None) -> list[tuple[str, str]]:
    return [(backend_name(name), value) for name, value in (record or {}).get("candidates", [])]


FAILURE_NOTES = {
    (
        "b580",
        "sdxl-1024-unet-vae",
        "tt",
    ): "GPU hang while tuning `vae.decode`; the process was killed, "
    "[SPJT-636](https://jira.devtools.intel.com/browse/SPJT-636)",
}


def last_error(log: Path) -> str:
    """The last line of a log that names an error, without the rank prefix, cut to 100 characters."""
    errors = [
        line.removeprefix("[rank0]: ").strip()
        for line in log.read_text(errors="replace").splitlines()
        if re.search(r"Error|error:", line) and not line.lstrip().startswith(("File ", "raise "))
    ]
    return f"`{errors[-1][:100]}`" if errors else "no error line"


def failures_table(data: dict, root: Path) -> str:
    lines = ["| Case | GPU | Mode | Error |", "|---|---|---|---|"]
    for gpu, name in GPUS.items():
        for entry in data[gpu]:
            if "@" in entry["label"]:
                continue
            for mode in entry["failed"]:
                log = Path("results") / gpu / "logs" / entry["tag"] / f"{mode}.log"
                timeout = entry["failed"][mode].get("timeout")
                error = FAILURE_NOTES.get((gpu, entry["tag"], mode)) or (
                    f"stopped by `run_matrix.py`: {timeout}" if timeout else last_error(root / log)
                )
                stack = log.with_suffix(".stack.txt")
                if (root / stack).exists():
                    error += f", [`{stack.name}`]({stack})"
                lines.append(
                    f"| [{entry['base']}](#{entry['base']}) | {name} | {mode} | {error}, [`{mode}.log`]({log}) |"
                )
    for gpu, tag, mode, error in UNRECORDED_FAILURES:
        log = Path("results") / gpu / "logs" / tag / f"{mode}.log"
        lines.append(f"| {tag} | {GPUS[gpu]} | {mode} | `{error}`, [`{mode}.log`]({log}) |")
    failures = defaultdict(list)
    for gpu, name in GPUS.items():
        seen = set()
        for entry in data[gpu]:
            if entry["tag"] in seen:
                continue
            seen.add(entry["tag"])
            for backend, value in candidates_of(entry["modes"].get("tt")):
                if value.startswith("failed"):
                    error = value.removeprefix("failed: ").split(" (log file")[0].replace("|", "/")
                    error = re.sub(r"\.0\.\w+Backend\(.*", "", error)
                    error = re.sub(r"(Output tensor|output tensor) \S+", r"\1 of the module", error)
                    failures[(backend, error)].append(f"{entry['base']} ({name.split()[-1]})")
    lines += [
        "",
        "| Backend | Error at tuning, first 80 characters | Shapes | Cases |",
        "|---|---|---|---|",
    ]
    for (backend, error), where in sorted(failures.items(), key=lambda item: -len(item[1])):
        lines.append(f"| {backend} | `{error}` | {len(where)} | {', '.join(dict.fromkeys(where))} |")
    return "\n".join(lines)


def first_round(case: dict) -> int:
    return len(case["sizes"].split(",")) if case.get("sizes") else 1


def tuned_scores(entry: dict) -> dict:
    """PSNR per seed, without the Torch Tweak outputs of the first request of each size, which run in eager."""
    skip = {str(42 + i) for i in range(first_round(entry["case"]))}
    return {
        seed: {m: v for m, v in modes.items() if not (m == "tt" and seed in skip)}
        for seed, modes in entry["psnr"].items()
    }


def psnr_cell(scores: dict, mode: str) -> str:
    values = [s[mode] for s in scores.values() if mode in s]
    if not values:
        return "-"
    finite = [v for v in values if math.isfinite(v)]
    identical = len(values) - len(finite)
    if not finite:
        return "identical"
    low, high = min(finite), max(finite)
    text = f"{low:.1f}" if round(low, 1) == round(high, 1) else f"{low:.1f} to {high:.1f}"
    return text + (f", {identical} identical" if identical else "")


def quality_table(data: dict) -> str:
    lines = [
        (
            "| Case | GPU | Second eager run | torch.compile | Torch Tweak | Selected | torch.compile, full and static | "
            "torch.compile + graph |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for gpu, name in GPUS.items():
        seen = set()
        for entry in data[gpu]:
            if entry["tag"] in seen or not entry["psnr"] or "tt" in entry["failed"]:
                continue
            seen.add(entry["tag"])
            scores = tuned_scores(entry)
            lines.append(
                f"| [{entry['base']}](#{entry['base']}) | {name} | {psnr_cell(scores, 'eager2')} | "
                f"{psnr_cell(scores, 'compile')} | {psnr_cell(scores, 'tt')} | "
                f"{', '.join(sorted(set(entry['selected']))) or '-'} | {psnr_cell(scores, 'compile_full')} | "
                f"{psnr_cell(scores, 'compile_graph')} |"
            )
    return "\n".join(lines)


def mode_state(entry: dict, mode: str) -> str:
    """Why a vLLM-Omni option has or has no result in one case, as a table cell or a figure note."""
    record = entry["modes"].get(mode)
    if record is None:
        return "not run"
    if mode in entry["failed"]:
        return "failed"
    if mode != "compile_graph":
        return "ran"
    state = record.get("graph") or {}
    status = state.get("status", "no graph log")
    if status == "captured":
        return f"captured {state['captures']}"
    if status in ("refused", "disabled") and state.get("reason"):
        return f"{status}: {state['reason']}"
    return status


def graph_engaged(entry: dict) -> bool:
    return mode_state(entry, "compile_graph").startswith("captured")


def omni_options_table(data: dict) -> str:
    out = []
    for gpu, name in GPUS.items():
        entries = [e for e in data[gpu] if any(m in e["modes"] for m in OMNI_MODES)]
        if not entries:
            continue
        out += [
            f"**{name}**",
            "",
            (
                "| Case | Graph | Eager s | torch.compile s | torch.compile, full and static s | torch.compile + graph s | "
                "Torch Tweak s |"
            ),
            "|---|---|---|---|---|---|---|",
        ]
        gains = defaultdict(list)
        for entry in entries:
            cells = []
            for mode in ("compile", "compile_full", "compile_graph", "tt"):
                value, gain = entry["times"].get(mode), speedup(entry, mode)
                cells.append(f"{fmt(value)} ({gain:.2f}x)" if gain else mode_state(entry, mode))
                if gain:
                    gains[mode].append(gain)
                    if graph_engaged(entry):
                        gains[f"{mode} graphed"].append(gain)
            out.append(
                f"| [{entry['label']}](#{entry['base']}) | {mode_state(entry, 'compile_graph')} | "
                f"{fmt(entry['eager'])} | {' | '.join(cells)} |"
            )
        means = []
        for suffix, rows in (("", "all rows"), (" graphed", "rows where a graph was captured")):
            parts = [
                f"{label} {geomean(gains[mode + suffix]):.2f}x"
                for mode, label in (
                    ("compile", "torch.compile"),
                    ("compile_full", "full and static"),
                    ("compile_graph", "with graph"),
                    ("tt", "Torch Tweak"),
                )
                if gains[mode + suffix]
            ]
            if parts:
                n = len(gains["tt" + suffix])
                means.append(f"Geometric mean over {rows} ({n}): " + ", ".join(parts) + ".")
        out += [""] + [f"{line}  " for line in means] + [""]
    return "\n".join(out).rstrip()


def omni_options_figure(data: dict, gpu: str, path: Path) -> None:
    entries = [e for e in data[gpu] if any(m in e["modes"] for m in OMNI_MODES) and e["eager"]]
    if not entries:
        return
    modes = [
        ("compile", "torch.compile"),
        ("compile_full", OMNI_MODES["compile_full"]),
        ("compile_graph", OMNI_MODES["compile_graph"]),
        ("tt", "Torch Tweak"),
    ]
    height = 0.2
    fig, ax = plt.subplots(figsize=(9, 0.8 * len(entries) + 1.2))
    top = 1.0
    for row, entry in enumerate(entries):
        for k, (mode, label) in enumerate(modes):
            y = row + (k - 1.5) * height
            value = speedup(entry, mode)
            note = mode_state(entry, mode)
            usable = value and not (mode == "compile_graph" and not note.startswith("captured"))
            ax.barh(y, value if usable else 0, height=height, color=COLORS[mode], label=label if row == 0 else None)
            if usable:
                text = tt_bar_label(entry, value) if mode == "tt" else f"{value:.2f}x"
                ax.text(value + 0.01, y, text, va="center", fontsize=6)
                top = max(top, value)
            else:
                text = f"graph {note}, so it runs as torch.compile" if mode == "compile_graph" and value else note
                ax.text(0.62, y, f"{label}: {text}"[:100], va="center", fontsize=6, color="#555555")
    ax.axvline(1.0, color="black", linewidth=0.8)
    ax.set_yticks(range(len(entries)))
    ax.set_yticklabels([e["label"] for e in entries], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0.6, top * 1.2)
    ax.set_xlabel("Speedup over eager (warm request latency); a missing bar names the reason")
    ax.set_title(f"vLLM-Omni compile options and Torch Tweak on the {GPUS[gpu]}")
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def memory_table(data: dict) -> str:
    lines = [
        "| Case | GPU | Eager GiB | torch.compile GiB | Torch Tweak, tuning GiB | Torch Tweak, after tuning GiB |",
        "|---|---|---|---|---|---|",
    ]
    for gpu, name in GPUS.items():
        seen = set()
        for entry in data[gpu]:
            if entry["tag"] in seen:
                continue
            seen.add(entry["tag"])
            peak = {m: (r.get("result") or {}).get("peak_gib") for m, r in entry["modes"].items()}
            after = ((entry["modes"].get("tt") or {}).get("result") or {}).get("peak_after_tune_gib")
            if not any(peak.values()):
                continue
            lines.append(
                f"| [{entry['base']}](#{entry['base']}) | {name} | {fmt(peak.get('eager'), 2)} | "
                f"{fmt(peak.get('compile'), 2)} | {fmt(peak.get('tt'), 2)} | {fmt(after, 2)} |"
            )
    return "\n".join(lines)


def repeats_table(root: Path) -> str:
    lines = ["| Case | GPU | Mode | First run s | Repeat s |", "|---|---|---|---|---|"]
    for gpu, mapping in REPEATS.items():
        runs, _ = load_results(root / "results" / gpu / "results.jsonl")
        for first, repeat in mapping.items():
            for mode in ("eager", "eager2", "compile", "tt"):
                a = (runs[first].get(mode) or {}).get("result") or {}
                b = (runs[repeat].get(mode) or {}).get("result") or {}
                if a or b:
                    lines.append(
                        f"| {first} | {GPUS[gpu]} | {mode} | {a.get('request_s', '-')} | {b.get('request_s', '-')} |"
                    )
    return "\n".join(lines)


def details(cases: dict, data: dict) -> str:
    out = []
    tags = []
    for gpu in GPUS:
        for entry in data[gpu]:
            if entry["base"] not in tags:
                tags.append(entry["base"])
    for base in tags:
        case = cases[base]
        model, task = family(base)
        out += [f"### {base}", ""]
        out.append(
            f"{task}, {model} (`{model_revision(case['model'])}`), {input_of(case)}, {case['steps']} steps, "
            f"guidance {case.get('guidance')}, Torch Tweak modules `{case.get('modules', ['unet'])}`"
            + (f", engine options `{json.dumps(case['omni_extra'])}`" if case.get("omni_extra") else "")
            + "."
        )
        out.append("")
        for gpu, name in GPUS.items():
            entries = [e for e in data[gpu] if e["base"] == base]
            if not entries:
                continue
            entry = entries[0]
            out += [
                f"**{name}**" + (f" (repeat `{entry['tag']}`)" if entry["tag"] != base else ""),
                "",
            ]
            out += [
                "| Mode | Requests s | Warm median s | Init s | Peak GiB |",
                "|---|---|---|---|---|",
            ]
            for mode in ("eager", "eager2", "compile", "tt", *OMNI_MODES):
                record = entry["modes"].get(mode)
                if not record:
                    continue
                result = record.get("result")
                if not result:
                    out.append(f"| {mode} | failed, exit {record['exit']} | | | |")
                    continue
                out.append(
                    f"| {mode} | {', '.join(f'{t:.3f}' for t in result['request_s'])} | "
                    f"{fmt(result['warm_median_s'])} | {result['init_s']} | {result['peak_gib']} |"
                )
            candidates = candidates_of(entry["modes"].get("tt"))
            if candidates:
                eager_rate = None
                out += [
                    "",
                    "| Backend | Profiled throughput, samples/s | Relative to eager |",
                    "|---|---|---|",
                ]
                for index, (backend, value) in enumerate(candidates):
                    if value.startswith("failed"):
                        error = value.removeprefix("failed: ").split(" (log file")[0].replace("|", "/")
                        out.append(f"| {backend} | failed: `{error}` | |")
                        continue
                    rate = float(value)
                    following = candidates[index:]
                    eager_rate = next(
                        (float(v) for b, v in following if b == "Eager" and not v.startswith("failed")),
                        eager_rate,
                    )
                    relative = f"{rate / eager_rate:.2f}x" if eager_rate else ""
                    out.append(f"| {backend} | {rate:.2f} | {relative} |")
                tunes = entry["tunes"]
                out += [
                    "",
                    f"Selected: {', '.join(entry['selected']) or '-'}."
                    + (f" Tune time per shape: {', '.join(f'{t:.1f} s' for t in tunes)}." if tunes else ""),
                ]
            logs = Path("results") / gpu / "logs" / entry["tag"]
            out += ["", f"Logs: [`{logs}/`]({logs}/).", ""]
    return "\n".join(out).rstrip()


def tt_bar_label(entry: dict, value: float) -> str:
    return f"{value:.2f}x {', '.join(sorted(set(entry['selected'])))}".rstrip()


def speedup_figure(data: dict, gpu: str, path: Path) -> None:
    entries = [e for e in data[gpu] if e["times"].get("tt") and e["eager"]]
    labels = [e["label"] for e in entries]
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(entries) + 1.2))
    y = range(len(entries))
    compile_values = [speedup(e, "compile") or 0 for e in entries]
    full_values = [speedup(e, "compile_full") or 0 for e in entries]
    tt_values = [speedup(e, "tt") for e in entries]
    for offset, values, mode, label in (
        (-0.27, compile_values, "compile", "torch.compile"),
        (0.0, full_values, "compile_full", OMNI_MODES["compile_full"]),
        (0.27, tt_values, "tt", "Torch Tweak"),
    ):
        ax.barh([i + offset for i in y], values, height=0.27, color=COLORS[mode], label=label)
    for i, entry in enumerate(entries):
        ax.text(
            full_values[i] + 0.01 if full_values[i] else 0.61,
            i,
            f"{full_values[i]:.2f}x"
            if full_values[i]
            else "full and static not run"
            if compile_values[i]
            else "torch.compile modes not run",
            va="center",
            fontsize=7,
        )
        ax.text(
            tt_values[i] + 0.01,
            i + 0.27,
            tt_bar_label(entry, tt_values[i]),
            va="center",
            fontsize=7,
        )
        if compile_values[i]:
            ax.text(
                compile_values[i] + 0.01,
                i - 0.27,
                f"{compile_values[i]:.2f}x",
                va="center",
                fontsize=7,
            )
    ax.axvline(1.0, color="black", linewidth=0.8)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0.6, max(tt_values + compile_values) * 1.25)
    ax.set_xlabel("Speedup over eager PyTorch (warm request latency)")
    ax.set_title(f"vLLM-Omni diffusion on the {GPUS[gpu]}")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def tune_figure(data: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for gpu, marker in (("b70", "o"), ("b580", "s")):
        seen = set()
        for entry in data[gpu]:
            if entry["tag"] in seen or not entry["tunes"]:
                continue
            seen.add(entry["tag"])
            warm = ((entry["modes"].get("tt") or {}).get("result") or {}).get("warm_median_s")
            ax.scatter(
                warm,
                sum(entry["tunes"]),
                marker=marker,
                color=COLORS["tt"] if gpu == "b70" else "#d62728",
            )
            if sum(entry["tunes"]) >= 90 or warm < 1:
                ax.annotate(
                    entry["base"],
                    (warm, sum(entry["tunes"])),
                    fontsize=6,
                    xytext=(3, 2),
                    textcoords="offset points",
                )
    ax.scatter([], [], marker="o", color=COLORS["tt"], label=GPUS["b70"])
    ax.scatter([], [], marker="s", color="#d62728", label=GPUS["b580"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Warm request latency with Torch Tweak, s")
    ax.set_ylabel("Tune time, all shapes and modules, s")
    ax.set_title("Idle tuning time against request latency")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def timeline_figure(root: Path, path: Path) -> None:
    picks = [
        ("b70", "sdxl-mixed-512-768-1024"),
        ("b70", "wan-480x832-33f"),
        ("b70", "sana-480x832-81f-r2"),
        ("b580", "sdxl-mixed-512-768-1024"),
    ]
    fig, axes = plt.subplots(1, len(picks), figsize=(12, 3.2))
    for ax, (gpu, tag) in zip(axes, picks, strict=True):
        runs, _ = load_results(root / "results" / gpu / "results.jsonl")
        for mode, style in (("eager", "o-"), ("compile", "^-"), ("tt", "s-")):
            result = (runs[tag].get(mode) or {}).get("result")
            if result:
                ax.plot(
                    range(1, len(result["request_s"]) + 1),
                    result["request_s"],
                    style,
                    markersize=3,
                    color=COLORS.get(mode, "#2ca02c" if mode == "eager" else None),
                    label={"tt": "Torch Tweak", "compile": "torch.compile"}.get(mode, mode),
                )
        ax.set_title(f"{tag.removesuffix('-r2')}\n{GPUS[gpu]}", fontsize=8)
        ax.set_xlabel("Request", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("Latency, s", fontsize=8)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def quality_figure(data: dict, path: Path) -> None:
    cap = 60.0
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = []
    for gpu in GPUS:
        seen = set()
        for entry in data[gpu]:
            if entry["tag"] in seen or not entry["psnr"]:
                continue
            seen.add(entry["tag"])
            row = len(labels)
            labels.append(f"{entry['base']} ({GPUS[gpu].split()[-1]})")
            for offset, mode in ((-0.25, "eager2"), (0.0, "compile"), (0.25, "tt")):
                values = [s[mode] for s in tuned_scores(entry).values() if mode in s]
                ax.scatter(
                    [min(v, cap) for v in values],
                    [row + offset] * len(values),
                    s=12,
                    color=COLORS[mode],
                    label={
                        "eager2": "Second eager run",
                        "compile": "torch.compile",
                        "tt": "Torch Tweak",
                    }[mode]
                    if row == 0
                    else None,
                )
    ax.axvline(cap, color="black", linewidth=0.5, linestyle=":")
    ax.text(cap, -1, "identical", fontsize=7, ha="center")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("PSNR against the first eager run, dB (one dot per seed)")
    ax.set_title("Output against eager PyTorch")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


SAMPLE_NOTES = {
    ("b70", "sdxl-1024-unet-vae", "compile"): "not run:\nsee sdxl-1024",
    ("b580", "sdxl-1024-unet-vae", "compile"): "not run:\nsee sdxl-1024",
    ("b580", "sdxl-1024-unet-vae", "tt"): "failed:\nGPU hang,\nSPJT-636",
    (
        "b70",
        "sana-480x832-81f-r2",
        "compile",
    ): "not run in\nthe repeat;\nsee Table 1\nfor the first run",
}


def missing_sample_note(gpu: str, entry: dict, mode: str) -> str:
    """Text for a sample cell without an image. Every empty cell in a published sheet carries a reason."""
    note = SAMPLE_NOTES.get((gpu, entry["tag"], mode))
    if note:
        return note
    return "failed" if mode in entry["failed"] else "not run"


def samples_figure(root: Path, gpu: str, path: Path, data: dict) -> None:
    sample_dir = root / "figures" / "samples" / gpu
    entries = {}
    for entry in data[gpu]:
        if entry["tag"] not in entries and (sample_dir / entry["tag"] / "eager.png").exists():
            entries[entry["tag"]] = entry
    tags = list(entries)
    tile, label_width, header = 160, 210, 22
    sheet = Image.new("RGB", (label_width + 3 * tile, header + tile * len(tags)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=13)
    for column, mode in enumerate(("eager", "torch.compile", "Torch Tweak")):
        draw.text((label_width + column * tile + 4, 4), mode, fill="black", font=font)
    for row, tag in enumerate(tags):
        top = header + row * tile
        draw.text((4, top + tile // 2 - 6), tag.removesuffix("-r2"), fill="black", font=font)
        for column, mode in enumerate(("eager", "compile", "tt")):
            source = sample_dir / tag / f"{mode}.png"
            if source.exists():
                image = Image.open(source).convert("RGB")
                image.thumbnail((tile - 4, tile - 4))
                sheet.paste(image, (label_width + column * tile + 2, top + 2))
            else:
                left = label_width + column * tile
                draw.rectangle(
                    (left + 2, top + 2, left + tile - 3, top + tile - 3),
                    fill="#eeeeee",
                    outline="#999999",
                )
                draw.multiline_text(
                    (left + tile // 2, top + tile // 2),
                    missing_sample_note(gpu, entries[tag], mode),
                    fill="black",
                    anchor="mm",
                    align="center",
                    font=font,
                )
    sheet.save(path, optimize=True)


def replace_blocks(report: Path, blocks: dict[str, str]) -> None:
    text = report.read_text()
    for name, body in blocks.items():
        pattern = re.compile(rf"(<!-- BEGIN {name} -->\n).*?(<!-- END {name} -->)", re.DOTALL)
        if not pattern.search(text):
            raise SystemExit(f"{report} has no block {name}")
        text = pattern.sub(lambda m, body=body: m[1] + body + "\n" + m[2], text)
    report.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    root = args.root
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    cases, data = collect(root)
    for gpu in GPUS:
        speedup_figure(data, gpu, figures / f"speedup-{gpu}.svg")
        omni_options_figure(data, gpu, figures / f"omni-options-{gpu}.svg")
        samples_figure(root, gpu, figures / f"samples-{gpu}.png", data)
    tune_figure(data, figures / "tune-time.svg")
    timeline_figure(root, figures / "timeline.svg")
    quality_figure(data, figures / "quality.svg")
    replace_blocks(
        args.report or root / "PERFORMANCE.md",
        {
            "summary": summary_table(data),
            "backends": backends_table(data),
            "quality": quality_table(data),
            "memory": memory_table(data),
            "failures": failures_table(data, root),
            "omni_options": omni_options_table(data),
            "repeats": repeats_table(root),
            "details": details(cases, data),
        },
    )


if __name__ == "__main__":
    main()
