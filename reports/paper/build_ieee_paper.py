"""Rebuild the IEEE paper from frozen public receipts without model inference."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import zipfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = Path(__file__).resolve().parent


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def normalized_hash(path):
    if path.suffix == ".json":
        content = json.dumps(
            json.loads(path.read_text(encoding="utf-8")),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    else:
        content = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def escape(value):
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(char, char) for char in str(value))


def write(path, content):
    path.write_text(content, encoding="utf-8", newline="\n")


def table(stage, filename, caption, label, columns, headers, rows, wide=False, ragged=False):
    environment = "table*" if wide else "table"
    lines = [
        f"\\begin{{{environment}}}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\footnotesize",
        f"\\begin{{tabular}}{{{columns}}}",
        "\\toprule",
        " & ".join(headers) + r" \\",
        "\\midrule",
    ]
    if ragged:
        rows = [[r"{\raggedright " + str(cell) + r"\par}" for cell in row] for row in rows]
    lines.extend(" & ".join(str(cell) for cell in row) + r" \\" for row in rows)
    lines += ["\\bottomrule", "\\end{tabular}", f"\\end{{{environment}}}", ""]
    write(stage / filename, "\n".join(lines))


def validate_sources():
    manifest = load("reports/paper/paper_sources.json")
    for relative, expected in manifest["normalized_source_sha256"].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or normalized_hash(path) != expected:
            raise ValueError(f"Paper evidence hash drift: {relative}")
    spec = importlib.util.spec_from_file_location(
        "claim_audit", ROOT / "scripts/check_paper_evidence.py"
    )
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    return audit.check(PAPER)


def generate(stage):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    benchmark = load("experiments/wp10_1_validation_20261129.json")
    analysis = load("experiments/wp10_2_validation_20261129.json")
    online = load("experiments/wp10_3_validation_20261130.json")
    review = load("experiments/wp10_4_validation_20261130.json")
    tokenizer = load("experiments/wp04_tokenizer_manifest.json")
    pretrain = load("experiments/wp07_pretraining_completed_20261120.json")
    sft = load("experiments/wp07_sft_completed_20261120.json")
    policies = load("experiments/wp09_5_validation_20261129.json")
    metadata = load("reports/paper/paper_metadata.json")
    cells = benchmark["overall_metrics"]
    by_policy = {r["policy_id"]: r for r in online["policy_summaries"]}
    system = {(r["prompt_length"], r["mode"]): r["summary"] for r in online["system_summaries"]}
    selected = cells[-1]
    savings = online["consensus_vs_fixed_k16_same_subset"]
    pilot = benchmark["collections"][0]
    tokenizer_evaluation = tokenizer["evaluation"]
    story_ratio = tokenizer_evaluation["tinystories/train.jsonl:text"]["tokens_per_character"]
    math_ratio = tokenizer_evaluation["math/validation.jsonl:question"]["tokens_per_character"]
    normalized_entropy = analysis["overall_modal"][-1]["normalized_entropy_including_invalid"]
    round_trips = load("experiments/wp04_validation_20261105.json")["full_round_trip_documents"]
    cache_speedup = (
        system[2048, "cached"]["decode_tokens_per_second"]["p50"]
        / system[2048, "uncached"]["decode_tokens_per_second"]["p50"]
    )
    reliability = load("reports/paper/raw_reliability_bins.json")
    occupied = [row for row in reliability["bins"] if row["observations"]]
    raw_ece = math.fsum(row["question_weight_mass"] * row["absolute_gap"] for row in occupied)
    if not math.isclose(raw_ece, selected["raw_agreement_ece"], abs_tol=1e-12):
        raise ValueError("Exported reliability bins disagree with the audited ECE")
    if sum(row["observations"] for row in occupied) != 60:
        raise ValueError("Reliability-bin trial counts disagree with the pilot")
    for key, measure in [
        ("saving_from_mean_prefix_tokens", "mean_consumed_prefix_tokens"),
        ("saving_from_mean_physical_tokens", "mean_physical_generated_tokens"),
        ("saving_from_mean_request_latency", "decision_latency_ms"),
    ]:
        baseline = by_policy["fixed-k16"][measure]
        stopped = by_policy["unanimous-min2"][measure]
        if isinstance(baseline, dict):
            baseline, stopped = baseline["mean"], stopped["mean"]
        if not math.isclose(1 - stopped / baseline, savings[key], abs_tol=1e-12):
            raise ValueError(f"Saving disagrees with independent mean-cost calculation: {key}")
    macros = {
        "PaperAuthor": escape(metadata["author"]),
        "PaperDepartment": escape(metadata["department"]),
        "PaperInstitution": escape(metadata["institution"]),
        "ModelParameters": f"{review['checkpoint']['parameter_count']:,}",
        "PilotQuestions": str(benchmark["collections"][0]["question_count"]),
        "PilotCandidates": str(
            pilot["question_count"] * len(pilot["trial_seeds"]) * pilot["available_k"]
        ),
        "PilotAgreement": f"{selected['mean_agreement']:.4f}",
        "RawECE": f"{selected['raw_agreement_ece']:.4f}",
        "RawBrier": f"{selected['raw_agreement_brier']:.4f}",
        "PrefixSaving": f"{100 * savings['saving_from_mean_prefix_tokens']:.2f}",
        "PhysicalSaving": f"{100 * savings['saving_from_mean_physical_tokens']:.2f}",
        "LatencySaving": f"{100 * savings['saving_from_mean_request_latency']:.2f}",
        "TokenizerMerges": f"{tokenizer['training']['merges_learned']:,}",
        "TokenizerVocab": f"{tokenizer['vocab_size']:,}",
        "RoundTripDocuments": f"{round_trips:,}",
        "StoryRatio": f"{story_ratio:.4f}",
        "MathRatio": f"{math_ratio:.4f}",
        "PretrainTargets": f"{pretrain['tokens_optimized']:,}",
        "PretrainInitial": f"{pretrain['initial_validation']['loss']:.4f}",
        "PretrainFinal": f"{pretrain['final_validation']['loss']:.4f}",
        "SftInitial": f"{sft['initial_validation']['loss']:.4f}",
        "SftFinal": f"{sft['final_validation']['loss']:.4f}",
        "DistinctAnswers": f"{analysis['overall_modal'][-1]['unique_valid_answers']:.2f}",
        "NormalizedEntropy": f"{normalized_entropy:.4f}",
        "SameWrong": f"{100 * analysis['same_wrong_answer_rate_over_all_slot_pairs']:.2f}",
        "AddedPrefixTokens": f"{analysis['k1_to_k16']['prefix_tokens_delta']:.2f}",
        "CacheSpeedup": f"{cache_speedup:.2f}",
        "FixedLatency": f"{by_policy['fixed-k16']['decision_latency_ms']['mean']:.2f}",
        "ConsensusLatency": f"{by_policy['unanimous-min2']['decision_latency_ms']['mean']:.2f}",
    }
    for mode, name in [("cached", "CachedPeakMiB"), ("uncached", "UncachedPeakMiB")]:
        peak = max(
            s["vram_bytes"]["peak_allocated"]["max"]
            for (length, m), s in system.items()
            if m == mode
        )
        macros[name] = f"{peak / 2**20:.2f}"
    write(
        stage / "numbers.tex",
        "\n".join(f"\\newcommand{{\\{key}}}{{{value}}}" for key, value in macros.items()) + "\n",
    )
    table(
        stage,
        "architecture_table.tex",
        "Implemented model and training recipes.",
        "tab:architecture",
        "ll",
        ["Item", "Configuration"],
        [
            ["Tied parameters", macros["ModelParameters"]],
            ["Layers / width / heads", "10 / 512 / 8"],
            ["FFN / vocabulary", "2,048 / 8,192"],
            ["Native context / dropout", "1,024 / 0"],
            ["Pretrain / initial SFT updates", "2,000 / 500"],
            ["Pretrain / SFT accumulation", "8 / 4 (batch two)"],
            ["Pretrain / SFT peak LR", r"$3\!\times\!10^{-4}$ / $5\!\times\!10^{-5}$"],
        ],
    )
    table(
        stage,
        "cohort_table.tex",
        "Cohorts are kept separate; repeated seeds/repeats do not create new questions.",
        "tab:cohorts",
        r"p{.27\columnwidth}p{.27\columnwidth}p{.31\columnwidth}",
        ["Cohort", "Size", "Purpose"],
        [
            ["Recovery gate", "48 questions", "Development screen"],
            ["Confidence pilot", "20 questions; 3 seeds; K16", "Fit-partition diagnostic"],
            ["GSM8K probe", "16 questions; older checkpoints", "Supplementary probe"],
            ["System clocks", "40 requests; 8 conditions", "Synthetic length scaling"],
            ["Policy clocks", "4 questions; 2 seeds; 3 repeats", "120 measured requests"],
        ],
        ragged=True,
    )
    table(
        stage,
        "bank_table.tex",
        (
            "Ordered pilot prefixes: 20 questions, three seeds. Coverage and plurality accuracy "
            "are zero in every row. Tokens are logical prefix means."
        ),
        "tab:bank",
        "rrrrr",
        ["K", "Agreement", "Raw ECE", "Raw Brier", "Tokens"],
        [
            [
                r["k"],
                f"{r['mean_agreement']:.4f}",
                f"{r['raw_agreement_ece']:.4f}",
                f"{r['raw_agreement_brier']:.4f}",
                f"{r['mean_consumed_prefix_tokens']:.2f}",
            ]
            for r in cells
        ],
    )
    real = {r["policy_id"]: r for r in policies["real_metrics"]}
    selections = [
        ("fixed-k16", "Fixed-K16"),
        ("unanimous-min2", "Unanimous-min2"),
        ("raw_threshold-min2-t90", "Raw min2/0.90"),
        ("cges_lns-min2-t90", "CGES-style min2/0.90"),
    ]
    table(
        stage,
        "policy_table.tex",
        (
            "Illustrative preset replay policies on the full fit pilot; all accuracy zero, "
            "60 trials each. Savings versus fixed-K16 are offline prefix/native-batch "
            "token proxies, not clocks."
        ),
        "tab:policies",
        "lrrr",
        ["Rule", "Draws", r"Prefix \%", r"Batch \%"],
        [
            [
                label,
                f"{real[key]['mean_draws']:.2f}",
                f"{100 * real[key]['prefix_savings']:.2f}",
                f"{100 * real[key]['batch_savings']:.2f}",
            ]
            for key, label in selections
        ],
    )
    table(
        stage,
        "system_table.tex",
        (
            "System workload on RTX 4060 Laptop/FP32. Decode and TTFT are medians over "
            "five repeats; B1, sixteen outputs, EOS disabled."
        ),
        "tab:system",
        "rlrr",
        ["L", "Mode", "Decode tok/s", "TTFT ms"],
        [
            [
                length,
                mode.capitalize(),
                f"{system[length, mode]['decode_tokens_per_second']['p50']:.3f}",
                f"{system[length, mode]['ttft_ms']['p50']:.2f}",
            ]
            for length in (128, 512, 1024, 2048)
            for mode in ("uncached", "cached")
        ],
    )
    comments = [
        "Operand mismatch: 112 becomes 12; the displayed local subtraction is consistent.",
        "Displayed addition is incorrect; final markers are valid.",
        "Displayed subtraction is incorrect despite unanimous voting.",
        "Wrong positive result for a negative difference; repeated wrong answer.",
        "Displayed subtraction is incorrect; high agreement is not correctness.",
    ]
    problems = ["112-30", "27+65", "109-53", "16-55", "105-13"]
    table(
        stage,
        "failure_table.tex",
        (
            "Five distinct failure questions, seed 42, K16. Shortened problem statements; "
            "representative generated trace shown before final markers. References are "
            "evaluator-only. Observations are not causal explanations."
        ),
        "tab:failures",
        r"p{.10\textwidth}rrrp{.25\textwidth}p{.34\textwidth}",
        ["Problem", "Gold", "Pred.", "Vote", "Displayed trace", "Observed output issue"],
        [
            [
                f"${problems[i]}$",
                r["reference"],
                r["prediction"],
                f"{r['vote_share']:.4f}",
                escape(r["representative_text"].split("</think>")[0]),
                comments[i],
            ]
            for i, r in enumerate(review["failure_cases"])
        ],
        wide=True,
    )

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    assets = stage / "assets"
    assets.mkdir(exist_ok=True)

    def save(fig, name):
        fig.savefig(
            assets / f"{name}.pdf",
            bbox_inches="tight",
            metadata={
                "CreationDate": datetime(2026, 11, 30, tzinfo=UTC),
                "ModDate": datetime(2026, 11, 30, tzinfo=UTC),
            },
        )
        fig.savefig(assets / f"{name}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.65), layout="constrained")
    axes[0].plot([0, 1], [0, 1], ":", color="0.6", label="Ideal")
    axes[0].scatter(
        [r["mean_agreement"] for r in occupied],
        [r["accuracy"] for r in occupied],
        color="#183b59",
        s=[12 + 50 * r["question_weight_mass"] for r in occupied],
    )
    axes[0].set(
        xlabel="Mean agreement",
        ylabel="Winner accuracy",
        xlim=(-0.04, 1.04),
        ylim=(-0.05, 1.04),
        title="Raw K16 reliability",
    )
    axes[1].plot(
        [r["k"] for r in cells],
        [r["mean_consumed_prefix_tokens"] for r in cells],
        "o-",
        color="#183b59",
        markersize=3,
    )
    axes[1].set(
        xlabel="Prefix K",
        ylabel="Mean prefix tokens",
        xticks=[1, 4, 8, 16],
        title="Zero coverage at all K",
    )
    save(fig, "reliability")
    fig, ax = plt.subplots(figsize=(3.45, 1.8), layout="constrained")
    for mode, style, color in [("cached", "o-", "#183b59"), ("uncached", "s--", "#a34829")]:
        lengths = [128, 512, 1024, 2048]
        ax.plot(
            range(4),
            [system[length, mode]["decode_tokens_per_second"]["p50"] for length in lengths],
            style,
            color=color,
            label=mode.capitalize(),
            markersize=3,
        )
    ax.set(
        xticks=range(4),
        xticklabels=lengths,
        xlabel="Prompt length L",
        ylabel="Median decode tokens/s",
        ylim=(0, 27),
    )
    ax.legend(frameon=False, fontsize=7)
    save(fig, "system")
    fig, ax = plt.subplots(figsize=(3.45, 1.7), layout="constrained")
    values = [
        100 * savings[key]
        for key in (
            "saving_from_mean_prefix_tokens",
            "saving_from_mean_physical_tokens",
            "saving_from_mean_request_latency",
        )
    ]
    bars = ax.bar(
        ["Logical prefix", "Physical tokens", "Request latency"],
        values,
        color=["#617e96", "#183b59", "#a34829"],
        width=0.6,
    )
    ax.bar_label(bars, labels=[f"{value:.2f}%" for value in values], padding=3, fontsize=8)
    ax.set(ylabel="Savings vs fixed-K16 (%)", ylim=(0, 82))
    ax.tick_params(axis="x", labelsize=7)
    save(fig, "cost")
    write(stage / "generated_values.json", json.dumps(macros, indent=2) + "\n")


def build(stage, output, only_cached, archive=None):
    audit = validate_sources()
    stage.mkdir(parents=True, exist_ok=True)
    generate(stage)
    shutil.copyfile(PAPER / "manuscript.tex", stage / "grast_paper.tex")
    shutil.copyfile(PAPER / "references.bib", stage / "references.bib")
    command = ["tectonic", "--untrusted", "--keep-logs", "--keep-intermediates", "--outdir", "."]
    if only_cached:
        command.append("--only-cached")
    command.append("grast_paper.tex")
    environment = os.environ.copy()
    document_date = datetime.fromisoformat(load("reports/paper/paper_metadata.json")["date"])
    environment["SOURCE_DATE_EPOCH"] = str(int(document_date.replace(tzinfo=UTC).timestamp()))
    result = subprocess.run(command, cwd=stage, env=environment, capture_output=True, text=True)
    write(stage / "compiler_stdout.log", result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f"LaTeX compilation failed; see {stage / 'compiler_stdout.log'}")
    pdf = stage / "grast_paper.pdf"
    info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout
    pages = int(re.search(r"^Pages:\s+(\d+)", info, re.M).group(1))
    if not 6 <= pages <= 8:
        raise ValueError(f"IEEE paper must have 6-8 pages including references; got {pages}")
    log = (stage / "grast_paper.log").read_text(encoding="utf-8", errors="replace")
    if re.search(r"undefined references|Citation .+ undefined|Overfull \\[hv]box", log):
        raise ValueError(
            f"Unresolved citations/references or overfull boxes: {stage / 'grast_paper.log'}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pdf, output)
    archive = ROOT / "dist/grast-wp11-2-paper-source.zip" if archive is None else archive
    archive.parent.mkdir(parents=True, exist_ok=True)
    zip_date = (document_date.year, document_date.month, document_date.day, 0, 0, 0)
    source_files = sorted(stage.glob("*.tex")) + [stage / "references.bib"]
    source_files += sorted((stage / "assets").glob("*.pdf"))
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in source_files:
            info = zipfile.ZipInfo(path.relative_to(stage).as_posix(), zip_date)
            info.compress_type = zipfile.ZIP_DEFLATED
            bundle.writestr(info, path.read_bytes())
        bundle.writestr(
            zipfile.ZipInfo("README.txt", zip_date),
            (
                "GRAST IEEE paper source. Author: Bien Cao Cuong.\n"
                "Compile grast_paper.tex with Tectonic or XeLaTeX + BibTeX.\n"
                "IEEEtran class and standard LaTeX packages must be installed/cached.\n"
                "Tables/numbers/vector figures are frozen exports from versioned receipts.\n"
                "To regenerate them use reports/paper/build_ieee_paper.py in the GRAST repo.\n"
                "No model weights, raw sample bank or dataset is included.\n"
                "This is a review manuscript, not a submission receipt.\n"
            ),
        )
    receipt = {
        "status": "built_pending_visual_review",
        "pages": pages,
        "source_archive": str(archive),
        "pdf": str(output),
        "source_audit": audit,
        "model_loaded": False,
        "new_experiments": False,
    }
    write(stage / "build.json", json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=ROOT / "artifacts/wp11-2/build")
    parser.add_argument("--output", type=Path, default=ROOT / "output/pdf/grast_paper.pdf")
    parser.add_argument("--archive", type=Path, help="Optional source ZIP destination")
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow Tectonic to fetch missing public TeX resources on first build",
    )
    args = parser.parse_args()
    build(
        args.stage.resolve(),
        args.output.resolve(),
        not args.allow_download,
        args.archive.resolve() if args.archive else None,
    )
