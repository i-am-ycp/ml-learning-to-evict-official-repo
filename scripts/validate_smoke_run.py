#!/usr/bin/env python3

import argparse
import json
import math
import time
from pathlib import Path

import safetensors.torch
import torch


DEFAULT_LAYERS = list(range(28))
DEFAULT_HEADS = list(range(4))


def parse_indices(value: str | None, default: list[int]) -> list[int]:
    if value is None:
        return default
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def load_samples(split_path: Path) -> list[str]:
    return [
        line.strip() for line in split_path.read_text().splitlines() if line.strip()
    ]


def validate_head_trace(
    tensor_path: Path,
    expected_length: int,
    check_finite: bool,
) -> list[str]:
    errors = []
    if not tensor_path.is_file():
        return [f"missing {tensor_path}"]

    tensors = safetensors.torch.load_file(tensor_path)
    if set(tensors) != {"q_group", "k", "v"}:
        errors.append(f"{tensor_path}: unexpected tensor keys {sorted(tensors)}")
        return errors

    expected = {
        "q_group": (7, expected_length, 128),
        "k": (expected_length, 128),
        "v": (expected_length, 128),
    }
    actual = {name: tuple(tensor.shape) for name, tensor in tensors.items()}
    if actual != expected:
        errors.append(f"{tensor_path}: shapes {actual}, expected {expected}")
    if any(tensor.dtype != torch.bfloat16 for tensor in tensors.values()):
        errors.append(f"{tensor_path}: tensors are not all bfloat16")
    if check_finite and any(
        not torch.isfinite(tensor).all().item() for tensor in tensors.values()
    ):
        errors.append(f"{tensor_path}: non-finite tensor values")
    return errors


def validate_traces(
    data_path: Path,
    layers: list[int],
    heads: list[int],
    check_finite: bool,
) -> dict:
    split_samples = {
        split: load_samples(data_path / f"{split}.txt") for split in ("train", "val")
    }
    errors = []
    lengths = []
    trace_bytes = 0
    checked_head_files = 0

    for split, samples in split_samples.items():
        for sample in samples:
            sample_path = data_path / sample
            prompt_path = sample_path / "prompt_ntokens.safetensors"
            if not prompt_path.is_file():
                errors.append(f"{split}:{sample}: missing prompt length")
                continue

            first_tensor_path = (
                sample_path
                / f"layer_{layers[0]:06d}"
                / f"kv_head_{heads[0]:03d}"
                / "attention_tensors.safetensors"
            )
            if not first_tensor_path.is_file():
                errors.append(f"{split}:{sample}: missing first trace")
                continue

            first_tensors = safetensors.torch.load_file(first_tensor_path)
            if "k" not in first_tensors:
                errors.append(f"{split}:{sample}: first trace missing key tensor")
                continue

            length = first_tensors["k"].shape[0]
            prompt_len = int(safetensors.torch.load_file(prompt_path)["tensor"])
            if not 0 < prompt_len < length:
                errors.append(
                    f"{split}:{sample}: invalid prompt/sequence lengths {prompt_len}/{length}"
                )
            lengths.append(length)

            for layer in layers:
                for head in heads:
                    tensor_path = (
                        sample_path
                        / f"layer_{layer:06d}"
                        / f"kv_head_{head:03d}"
                        / "attention_tensors.safetensors"
                    )
                    errors.extend(
                        validate_head_trace(
                            tensor_path=tensor_path,
                            expected_length=length,
                            check_finite=check_finite,
                        )
                    )
                    if tensor_path.is_file():
                        checked_head_files += 1
                        trace_bytes += tensor_path.stat().st_size

    return {
        "passed": not errors,
        "errors": errors,
        "train_samples": len(split_samples["train"]),
        "val_samples": len(split_samples["val"]),
        "layers": layers,
        "heads": heads,
        "expected_head_files": sum(len(samples) for samples in split_samples.values())
        * len(layers)
        * len(heads),
        "checked_head_files": checked_head_files,
        "sequence_length_min": min(lengths) if lengths else None,
        "sequence_length_max": max(lengths) if lengths else None,
        "trace_bytes": trace_bytes,
        "finite_values_checked": check_finite,
    }


def latest_checkpoint(checkpoint_dir: Path) -> Path | None:
    checkpoints = list(checkpoint_dir.glob("*/checkpoints/*.pth"))
    if checkpoints:
        return max(
            checkpoints, key=lambda path: (int(path.stem), path.stat().st_mtime_ns)
        )

    best = list(checkpoint_dir.glob("*/best_ckpt.pth"))
    if best:
        return max(best, key=lambda path: path.stat().st_mtime_ns)
    return None


def latest_checkpoint_for_head(
    checkpoint_root: Path, layer: int, head: int, all_heads: bool
) -> Path | None:
    if all_heads:
        checkpoint_dir = (
            checkpoint_root / f"layer_{layer:06d}" / f"kv_head_{head:03d}"
        )
    else:
        checkpoint_dir = checkpoint_root
    return latest_checkpoint(checkpoint_dir)


def finite_values(values) -> bool:
    return bool(values) and all(math.isfinite(float(value)) for value in values)


def checkpoint_report(checkpoint_path: Path) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    metrics = checkpoint.get("metrics_history", {})
    rewards = [float(value) for value in metrics.get("eval_reward", [])]
    lengths = [float(value) for value in metrics.get("eval_length", [])]
    stored_eval_steps = [int(value) for value in metrics.get("eval_at_step", [])]
    losses = [float(value) for value in metrics.get("total_loss", [])]
    gradients = [float(value) for value in metrics.get("gradient_norm", [])]

    baseline = rewards[0] if rewards else None
    final = rewards[-1] if rewards else None
    relative_cost_reduction = None
    if baseline is not None and final is not None and baseline < 0:
        baseline_cost, final_cost = -baseline, -final
        relative_cost_reduction = (baseline_cost - final_cost) / baseline_cost

    eval_steps = stored_eval_steps
    eval_steps_source = "checkpoint"
    checkpoint_step = int(checkpoint.get("step", -1))
    if eval_steps and eval_steps[-1] != checkpoint_step:
        training_config = checkpoint.get("config", {}).get("training", {})
        interval = int(training_config.get("eval_interval", 0))
        eval_at_start = bool(training_config.get("eval_at_start", False))
        if interval > 0:
            first = [0] if eval_at_start else []
            periodic_count = len(rewards) - len(first)
            eval_steps = first + [
                interval * (index + 1) for index in range(periodic_count)
            ]
            eval_steps_source = "derived_from_training_config"

    repeated_evals_valid = len(rewards) >= 2 and all(length > 0 for length in lengths)
    updates_valid = (
        finite_values(losses)
        and finite_values(gradients)
        and any(gradient > 0 for gradient in gradients)
    )

    return {
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": checkpoint_step,
        "eval_steps": eval_steps,
        "eval_steps_source": eval_steps_source,
        "eval_rewards": rewards,
        "eval_lengths": lengths,
        "baseline_reward": baseline,
        "final_reward": final,
        "relative_cost_reduction": relative_cost_reduction,
        "repeated_evaluations_valid": repeated_evals_valid,
        "finite_updates_valid": updates_valid,
        "latest_total_loss": losses[-1] if losses else None,
        "latest_gradient_norm": gradients[-1] if gradients else None,
    }


def training_report(
    checkpoint_root: Path,
    layers: list[int],
    heads: list[int],
    all_heads: bool,
) -> dict:
    per_head = {}
    missing = []
    baseline_cost_sum = 0.0
    final_cost_sum = 0.0
    aggregatable = 0

    for layer in layers:
        for head in heads:
            key = f"layer_{layer:06d}/kv_head_{head:03d}"
            checkpoint_path = latest_checkpoint_for_head(
                checkpoint_root=checkpoint_root,
                layer=layer,
                head=head,
                all_heads=all_heads,
            )
            if checkpoint_path is None:
                missing.append(key)
                continue

            report = checkpoint_report(checkpoint_path)
            per_head[key] = report
            if report["baseline_reward"] is not None and report["final_reward"] is not None:
                baseline_cost_sum += -report["baseline_reward"]
                final_cost_sum += -report["final_reward"]
                aggregatable += 1

    expected = len(layers) * len(heads)
    coverage_valid = len(per_head) == expected
    repeated_evals_valid = coverage_valid and all(
        report["repeated_evaluations_valid"] for report in per_head.values()
    )
    updates_valid = coverage_valid and all(
        report["finite_updates_valid"] for report in per_head.values()
    )
    aggregate_relative_cost_reduction = None
    if aggregatable:
        aggregate_relative_cost_reduction = (
            baseline_cost_sum - final_cost_sum
        ) / baseline_cost_sum
    aggregate_effect_valid = (
        aggregate_relative_cost_reduction is not None
        and aggregate_relative_cost_reduction > 0
    )

    return {
        "passed": coverage_valid
        and repeated_evals_valid
        and updates_valid
        and aggregate_effect_valid,
        "expected_agents": expected,
        "found_agents": len(per_head),
        "missing_agents": missing,
        "aggregate_baseline_cost": baseline_cost_sum if aggregatable else None,
        "aggregate_final_cost": final_cost_sum if aggregatable else None,
        "aggregate_relative_cost_reduction": aggregate_relative_cost_reduction,
        "coverage_valid": coverage_valid,
        "repeated_evaluations_valid": repeated_evals_valid,
        "finite_updates_valid": updates_valid,
        "aggregate_effect_valid": aggregate_effect_valid,
        "per_head": per_head,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=12)
    parser.add_argument("--head", type=int, default=0)
    parser.add_argument("--layers")
    parser.add_argument("--heads")
    parser.add_argument("--all-heads", action="store_true")
    parser.add_argument("--skip-finite-check", action="store_true")
    parser.add_argument("--skip-trace-validation", action="store_true")
    parser.add_argument("--start-epoch", type=int)
    parser.add_argument("--end-epoch", type=int)
    args = parser.parse_args()

    if args.all_heads:
        layers = parse_indices(args.layers, DEFAULT_LAYERS)
        heads = parse_indices(args.heads, DEFAULT_HEADS)
    else:
        layers = [args.layer]
        heads = [args.head]

    if args.skip_trace_validation:
        traces = {
            "passed": True,
            "skipped": True,
            "reason": "Trace validation skipped by --skip-trace-validation.",
            "layers": layers,
            "heads": heads,
        }
    else:
        if args.data_path is None:
            parser.error("--data-path is required unless --skip-trace-validation is set")
        traces = validate_traces(
            args.data_path,
            layers=layers,
            heads=heads,
            check_finite=not args.skip_finite_check,
        )
    generated_at = int(time.time())
    completed_at = args.end_epoch or generated_at
    report = {
        "generated_at_epoch": generated_at,
        "completed_at_epoch": completed_at,
        "elapsed_seconds": completed_at - args.start_epoch
        if args.start_epoch
        else None,
        "all_heads": args.all_heads,
        "target_layers": layers,
        "target_kv_heads": heads,
        "traces": traces,
    }
    if args.checkpoint_root:
        report["training"] = training_report(
            checkpoint_root=args.checkpoint_root,
            layers=layers,
            heads=heads,
            all_heads=args.all_heads,
        )
        report["passed"] = traces["passed"] and report["training"]["passed"]
    else:
        report["passed"] = traces["passed"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
