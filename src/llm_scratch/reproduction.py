"""Portable result audit and checkpoint smoke; historical clocks are not remeasured."""

from __future__ import annotations

import json
import re
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath

from llm_scratch.data.datasets import file_sha256
from llm_scratch.demo import emit, run_demo
from llm_scratch.utils.config import LoadedConfig, config_digest
from llm_scratch.utils.environment import package_fingerprint
from llm_scratch.utils.io import write_json
from llm_scratch.utils.logging import Run

DATA_FILES = (
    "report.json",
    "report.md",
    "input_manifest.json",
    "failure_cases.json",
    "acceptance.csv",
    "bank_metrics.csv",
    "accuracy_token_tradeoff.csv",
    "reliability_bins.csv",
    "k_ablations.csv",
    "online_timing_audit.jsonl",
)


def safe_name(name):
    parts = PurePosixPath(name).parts
    if (
        not parts
        or str(PurePosixPath(name)) != name
        or name.startswith("/")
        or any(
            part in (".", "..")
            or not re.fullmatch(r"[A-Za-z0-9_.+-]+", part)
            or part.endswith((".", " "))
            for part in parts
        )
    ):
        raise ValueError("Unsafe or nonportable archive path")
    return name


def extract_kit(path, destination, expected_sha256=None):
    path, destination = Path(path), Path(destination)
    digest = file_sha256(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Kit archive SHA256 mismatch")
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as error:
        raise ValueError("Invalid reproduction kit ZIP") from error
    with archive:
        entries = archive.infolist()
        names = [safe_name(item.filename) for item in entries]
        if len({name.casefold() for name in names}) != len(names) or "manifest.json" not in names:
            raise ValueError("Duplicate archive entry or missing manifest")
        if any(item.is_dir() or stat.S_ISLNK(item.external_attr >> 16) for item in entries):
            raise ValueError("Kit must contain regular files, not directories or links")
        if sum(item.file_size for item in entries) > 2 * 1024**3:
            raise ValueError("Kit exceeds the 2 GiB uncompressed format limit")
        manifest_info = archive.getinfo("manifest.json")
        if manifest_info.file_size > 2 * 1024**2:
            raise ValueError("Kit manifest is too large")
        manifest = json.loads(archive.read(manifest_info))
        if (
            not isinstance(manifest, dict)
            or set(manifest)
            != {
                "format",
                "files",
                "assets",
                "review_config",
                "expected_report",
                "expected_report_fingerprint",
                "wheel",
                "implementation",
            }
            or manifest["format"] != "grast-demo-repro-v1"
            or not isinstance(manifest["files"], dict)
            or set(manifest["files"]) != set(names) - {"manifest.json"}
        ):
            raise ValueError("Invalid or incomplete kit manifest")
        for key in ("assets", "review_config", "expected_report", "wheel"):
            if not isinstance(manifest[key], str) or manifest[key] not in manifest["files"]:
                raise ValueError("Kit entrypoint missing from payload")
        if not isinstance(manifest["expected_report_fingerprint"], str) or not re.fullmatch(
            r"[a-f0-9]{64}", manifest["expected_report_fingerprint"]
        ):
            raise ValueError("Invalid expected report fingerprint")
        for info in entries:
            if info.filename == "manifest.json":
                continue
            spec = manifest["files"][info.filename]
            if (
                not isinstance(spec, dict)
                or set(spec) != {"sha256", "bytes"}
                or type(spec["bytes"]) is not int
                or spec["bytes"] != info.file_size
                or not isinstance(spec["sha256"], str)
                or not re.fullmatch(r"[a-f0-9]{64}", spec["sha256"])
            ):
                raise ValueError("Invalid file size/hash in kit manifest")
        destination.mkdir(parents=True, exist_ok=False)
        for info in entries:
            target = destination.joinpath(*PurePosixPath(info.filename).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
            if (
                info.filename != "manifest.json"
                and file_sha256(target) != manifest["files"][info.filename]["sha256"]
            ):
                raise ValueError(f"Kit payload checksum mismatch: {info.filename}")
    return manifest, digest


def compare_review(actual, expected):
    actual, expected = Path(actual), Path(expected)
    comparisons = {}
    for filename in DATA_FILES:
        first, second = actual / filename, expected / filename
        if filename.endswith(".json"):
            same = json.loads(first.read_text(encoding="utf-8")) == json.loads(
                second.read_text(encoding="utf-8")
            )
        else:
            same = first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")
        if not same:
            raise ValueError(f"Reproduced result differs: {filename}")
        comparisons[filename] = "equal_json_or_lf_normalized_text"
    figures = sorted((expected / "figures").rglob("*.png"))
    if len(figures) != 5:
        raise ValueError("Expected five archived result figures")
    png_matches = {
        file.relative_to(expected).as_posix(): file_sha256(file)
        == file_sha256(actual / file.relative_to(expected))
        for file in figures
    }
    return comparisons, png_matches


def reproduce(
    kit,
    *,
    expected_sha256=None,
    results_only=False,
    device="cpu",
    output_root="artifacts/reproduction",
):
    from llm_scratch.evaluation.review import run as review_run

    kit = Path(kit).resolve()
    if type(results_only) is not bool or device not in ("cpu", "cuda"):
        raise ValueError("Invalid reproduction mode/device")
    data = {
        "experiment": {"name": "wp11-3-reproduction"},
        "reproducibility": {"seed": 42},
        "artifacts": {"root": str(Path(output_root).resolve())},
        "kit": str(kit),
        "expected_sha256": expected_sha256,
        "results_only": results_only,
        "device": device,
    }
    with Run(LoadedConfig(data, {}, kit)) as active:
        emit(active, "reproduction_started", run_directory=str(active.path))
        extracted = active.path / "artifacts/kit"
        manifest, digest = extract_kit(kit, extracted, expected_sha256)
        if manifest["implementation"] != package_fingerprint():
            raise ValueError("Installed code differs from the kit; install its included wheel")
        emit(active, "kit_verified", sha256=digest, files=len(manifest["files"]))
        audited = (
            review_run(extracted / manifest["review_config"], active.path / "artifacts/review-runs")
            / "artifacts/review"
        )
        report = json.loads((audited / "report.json").read_text(encoding="utf-8"))
        if config_digest(report) != manifest["expected_report_fingerprint"]:
            raise ValueError("Reproduced report fingerprint mismatch")
        equal, png_matches = compare_review(
            audited, (extracted / manifest["expected_report"]).parent
        )
        emit(
            active,
            "frozen_results_reproduced",
            data_files=len(equal),
            pngs_byte_identical=all(png_matches.values()),
            new_online_measurements=False,
        )
        demo = None
        if not results_only:
            rows, paths = [], []
            for repeat in range(2):
                path = run_demo(
                    extracted / manifest["assets"],
                    "What is 2 plus 3?",
                    seed=42,
                    device=device,
                    max_new_tokens=64,
                    output_root=active.path / "artifacts/demo-runs",
                )
                rows.append(
                    json.loads((path / "artifacts/prediction.json").read_text(encoding="utf-8"))
                )
                paths.append(str(path))
                emit(active, "demo_repeat_completed", repeat=repeat + 1)
            if rows[0]["generated_ids"] != rows[1]["generated_ids"]:
                raise ValueError("Same-seed demo generated different token IDs on this runtime")
            demo = {
                "same_seed_token_ids_exact": True,
                "runs": paths,
                "token_count": rows[0]["token_count"],
                "generated_ids_sha256": rows[0]["generated_ids_sha256"],
                "checkpoint_sha256": rows[0]["checkpoint_sha256"],
                "correctness": None,
                "new_benchmark_result": False,
            }
        result = {
            "schema_version": 1,
            "status": "results_only" if results_only else "passed",
            "archive_sha256": digest,
            "report_fingerprint": config_digest(report),
            "data_comparisons": equal,
            "figure_png_byte_matches": png_matches,
            "review_directory": str(audited),
            "demo": demo,
            "historical_online_timings_reaudited": True,
            "new_online_profile": False,
            "new_training": False,
            "calibration_or_threshold_selection": False,
            "heldout_scoring": False,
            "scientific_acceptance": report["scientific_acceptance"],
        }
        write_json(active.path / "artifacts/reproduction.json", result)
        emit(
            active, "reproduction_finished", status=result["status"], run_directory=str(active.path)
        )
    return active.path
