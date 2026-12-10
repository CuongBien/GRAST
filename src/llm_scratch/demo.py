"""Checkpoint-backed text/reasoning demo, with no reference-answer inputs."""

from __future__ import annotations

import json
import re
from pathlib import Path

from llm_scratch.utils.config import LoadedConfig, config_digest
from llm_scratch.utils.io import write_json
from llm_scratch.utils.logging import Run


def emit(active, event, **fields):
    active.log(event, **fields)
    print(json.dumps({"event": event, **fields}, ensure_ascii=False), flush=True)


def load_assets(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or set(data) != {"schema_version", "checkpoint", "tokenizer"}
        or type(data["schema_version"]) is not int
        or data["schema_version"] != 1
        or not isinstance(data["checkpoint"], dict)
        or not isinstance(data["tokenizer"], dict)
        or set(data["checkpoint"]) != {"path", "sha256"}
        or set(data["tokenizer"]) != {"path", "fingerprint"}
    ):
        raise ValueError("Expected a versioned demo assets manifest")
    for role, field in (("checkpoint", "sha256"), ("tokenizer", "fingerprint")):
        if not isinstance(data[role][field], str) or not re.fullmatch(
            r"[a-f0-9]{64}", data[role][field]
        ):
            raise ValueError(f"Invalid {role} identity")
        relative = data[role]["path"]
        if not isinstance(relative, str) or not relative:
            raise ValueError(f"Missing {role} path")
        data[role]["path"] = str((path.parent / relative).resolve())
    return data, path


def run_demo(
    assets,
    prompt,
    *,
    mode="reasoning",
    device="cpu",
    seed=42,
    max_new_tokens=64,
    sample=False,
    temperature=0.8,
    top_k=0,
    top_p=0.95,
    output_root="artifacts/demo",
):
    import torch

    from llm_scratch.curriculum.evaluation import load_selected
    from llm_scratch.data.tokenizer import ByteBPETokenizer
    from llm_scratch.inference.config import GenerationConfig
    from llm_scratch.inference.generate import generate
    from llm_scratch.reasoning.formatting import encode_reasoning_prompt
    from llm_scratch.research.bank_schema import describe_output
    from llm_scratch.utils.seed import seed_everything

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Demo prompt must be nonempty text")
    if mode not in ("reasoning", "text") or device not in ("cpu", "cuda"):
        raise ValueError("Unsupported demo mode/device")
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("Demo requires a positive token budget")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Demo seed must be uint32")
    policy = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=sample,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )
    resolved, source = load_assets(assets)
    data = {
        "experiment": {"name": "wp11-3-demo"},
        "reproducibility": {"seed": seed, "deterministic": True, "num_threads": 1},
        "artifacts": {"root": str(Path(output_root).resolve())},
        "assets": resolved,
        "prompt": prompt,
        "mode": mode,
        "device": device,
        "generation": policy.to_dict(),
    }
    with Run(LoadedConfig(data, {}, source)) as active:
        emit(active, "demo_started", run_directory=str(active.path), device=device, mode=mode)
        seed_everything(seed, deterministic=True, num_threads=1)
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable; choose --device cpu")
        codec = ByteBPETokenizer.load(
            resolved["tokenizer"]["path"], expected_fingerprint=resolved["tokenizer"]["fingerprint"]
        )
        model, metadata = load_selected(
            Path(resolved["checkpoint"]["path"]),
            codec,
            expected_sha256=resolved["checkpoint"]["sha256"],
        )
        model = model.to(device=device, dtype=torch.float32).eval()
        prefix = (
            encode_reasoning_prompt(codec, prompt)
            if mode == "reasoning"
            else [codec.bos_token_id, *codec.encode(prompt)]
        )
        if len(prefix) + max_new_tokens > model.config.context_length:
            raise ValueError("Prompt plus requested output exceeds the model context; shorten it")
        policy = GenerationConfig(
            **{
                **policy.to_dict(),
                "eos_token_id": codec.eos_token_id,
                "pad_token_id": codec.pad_token_id,
            }
        )
        emit(
            active,
            "demo_model_loaded",
            parameter_count=model.parameter_counts()["total"],
            checkpoint_sha256=metadata["sha256"],
            prompt_tokens=len(prefix),
        )

        def progress(step, ids, valid):
            if (step + 1) % 8 == 0:
                emit(active, "demo_progress", generated_tokens=step + 1)

        output = generate(
            model,
            torch.tensor([prefix], device=device),
            config=policy,
            seed=seed,
            use_cache=True,
            on_token=progress,
            return_logprobs=True,
        )
        ids = output.generated_ids[0][output.generated_mask[0]].tolist()
        probs = output.generated_logprobs[0][output.generated_mask[0]].tolist()
        prediction = {
            "schema_version": 1,
            "scope": "illustrative_generation_not_benchmark",
            "mode": mode,
            "prompt": prompt,
            "seed": seed,
            "device": device,
            "precision": "float32",
            "use_cache": True,
            "generation": policy.to_dict(),
            "checkpoint_sha256": metadata["sha256"],
            "selected_step": metadata["selection"]["step"],
            "tokenizer_fingerprint": codec.fingerprint,
            "model_config": model.config.to_dict(),
            "prompt_token_count": len(prefix),
            "generated_ids": ids,
            "generated_ids_sha256": config_digest(ids),
            "generated_logprobs": probs,
            "finish_reason": output.finish_reasons[0],
            **describe_output(ids, probs, output.finish_reasons[0], codec),
            "correctness": None,
            "calibrated_confidence": None,
            "interpretation": (
                "Model output may be wrong. No gold answer or calibrated correctness score is used."
            ),
        }
        write_json(active.path / "artifacts/prediction.json", prediction)
        emit(
            active,
            "demo_finished",
            generated_text=prediction["generated_text"],
            extracted_answer=prediction["extracted_answer"],
            token_count=len(ids),
            correctness=None,
            run_directory=str(active.path),
        )
    return active.path
