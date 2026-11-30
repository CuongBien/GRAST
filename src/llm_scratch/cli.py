"""Command-line entry points for data, reproducibility and research evaluation."""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

from llm_scratch.utils.config import load_config
from llm_scratch.utils.environment import inspect_environment
from llm_scratch.utils.io import write_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="grast")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser(
        "demo", help="Generate text/reasoning from a pinned selected checkpoint"
    )
    demo.add_argument("--assets", type=Path, required=True)
    demo.add_argument("--prompt", required=True)
    demo.add_argument("--mode", choices=("reasoning", "text"), default="reasoning")
    demo.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--max-new-tokens", type=int, default=64)
    demo.add_argument("--sample", action="store_true")
    demo.add_argument("--temperature", type=float, default=0.8)
    demo.add_argument("--top-k", type=int, default=0)
    demo.add_argument("--top-p", type=float, default=0.95)
    demo.add_argument("--output-root", type=Path, default=Path("artifacts/demo"))
    reproduce = commands.add_parser(
        "reproduce", help="Audit a portable kit and replay frozen results"
    )
    reproduce.add_argument("--kit", type=Path, required=True)
    reproduce.add_argument("--sha256")
    reproduce.add_argument("--results-only", action="store_true")
    reproduce.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    reproduce.add_argument("--output-root", type=Path, default=Path("artifacts/reproduction"))
    smoke = commands.add_parser(
        "smoke", help="Create a run and verify two seeded processes plus RNG resume"
    )
    smoke.add_argument("--config", type=Path, required=True)
    smoke.add_argument("--seed", type=int)
    smoke.add_argument("--device", choices=("cpu", "cuda", "auto"))
    smoke.add_argument("--output-root", type=Path)
    check = commands.add_parser(
        "check-env", help="Inspect versions and enforce CPU/CUDA/GPU requirements"
    )
    check.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    check.add_argument("--require-gpu-name", default="")
    check.add_argument("--output", type=Path)
    prepare = commands.add_parser(
        "prepare-data", help="Prepare pinned WP03 datasets and fixed pilot"
    )
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--output-root", type=Path)
    prepare.add_argument("--offline", action="store_true")
    prepare.add_argument(
        "--math-only",
        action="store_true",
        help="Generate synthetic data only; not full WP03 acceptance",
    )
    tokenizer = commands.add_parser(
        "train-tokenizer", help="Train and evaluate from-scratch byte BPE"
    )
    tokenizer.add_argument("--config", type=Path, required=True)
    tokenizer.add_argument("--dataset-root", type=Path)
    tokenizer.add_argument("--output-root", type=Path)
    benchmark = commands.add_parser(
        "benchmark", help="Score frozen offline banks with the WP10 protocol"
    )
    benchmark.add_argument("--config", type=Path, required=True)
    benchmark.add_argument("--output-root", type=Path)
    analysis = commands.add_parser(
        "analyze-bank", help="Analyze finite-bank modal stability, errors and paired ablations"
    )
    analysis.add_argument("--config", type=Path, required=True)
    analysis.add_argument("--output-root", type=Path)
    online = commands.add_parser(
        "profile-online", help="Measure online system/policy latency and VRAM"
    )
    online.add_argument("--config", type=Path, required=True)
    online.add_argument("--output-root", type=Path)
    review = commands.add_parser(
        "review-evaluation", help="Audit WP10 evidence and export the final diagnostic review"
    )
    review.add_argument("--config", type=Path, required=True)
    review.add_argument("--output-root", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            from llm_scratch.demo import run_demo

            run_demo(
                args.assets,
                args.prompt,
                mode=args.mode,
                device=args.device,
                seed=args.seed,
                max_new_tokens=args.max_new_tokens,
                sample=args.sample,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                output_root=args.output_root,
            )
            return 0
        if args.command == "reproduce":
            from llm_scratch.reproduction import reproduce

            reproduce(
                args.kit,
                expected_sha256=args.sha256,
                results_only=args.results_only,
                device=args.device,
                output_root=args.output_root,
            )
            return 0
        if args.command == "review-evaluation":
            from llm_scratch.evaluation.review import run

            path = run(args.config, args.output_root)
            print(
                json.dumps(
                    {
                        "status": "completed",
                        "mode": "offline_evidence_review",
                        "run_directory": str(path),
                    }
                )
            )
            return 0
        if args.command == "profile-online":
            from llm_scratch.evaluation.online_profiling import run

            path = run(args.config, args.output_root)
            print(
                json.dumps(
                    {"status": "completed", "mode": "online_measured", "run_directory": str(path)}
                )
            )
            return 0
        if args.command == "analyze-bank":
            from llm_scratch.evaluation.offline_analysis import run

            path = run(args.config, args.output_root)
            print(
                json.dumps(
                    {
                        "status": "completed",
                        "mode": "offline_diagnostic",
                        "run_directory": str(path),
                    }
                )
            )
            return 0
        if args.command == "benchmark":
            from llm_scratch.evaluation.benchmarks import run

            path = run(args.config, args.output_root)
            print(
                json.dumps(
                    {"status": "completed", "mode": "offline_bank", "run_directory": str(path)},
                    ensure_ascii=False,
                )
            )
            return 0
        if args.command == "train-tokenizer":
            from llm_scratch.data.train_tokenizer import (
                load_tokenizer_training_config,
                train_tokenizer,
            )

            config = load_tokenizer_training_config(
                args.config, output_root=args.output_root, dataset_root=args.dataset_root
            )
            path = train_tokenizer(config)
            print(
                json.dumps(
                    {
                        "status": "completed",
                        "run_directory": str(path),
                        "tokenizer": str(path / "artifacts/tokenizer"),
                        "report": str(path / "artifacts/tokenizer_report.json"),
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        if args.command == "prepare-data":
            from llm_scratch.data.config import load_data_config
            from llm_scratch.data.prepare import prepare_data

            config = load_data_config(args.config, output_root=args.output_root)
            path = prepare_data(config, offline=args.offline, math_only=args.math_only)
            print(
                json.dumps(
                    {
                        "status": "completed",
                        "scope": "math-only" if args.math_only else "full",
                        "run_directory": str(path),
                        "manifest": str(path / "artifacts/datasets/manifest.json"),
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        if args.command == "check-env":
            report = inspect_environment(args.device, args.require_gpu_name)
            if args.output:
                write_json(args.output, report)
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0 if report["validation"]["ok"] else 1
        from llm_scratch.smoke import run_smoke

        config = load_config(
            args.config, seed=args.seed, device=args.device, output_root=args.output_root
        )
        path = run_smoke(config)
        print(json.dumps({"status": "passed", "run_directory": str(path)}, ensure_ascii=False))
        return 0
    except (
        ValueError,
        OSError,
        RuntimeError,
        AssertionError,
        ImportError,
        zipfile.BadZipFile,
    ) as error:
        print(f"grast: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
