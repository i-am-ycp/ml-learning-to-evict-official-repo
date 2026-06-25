#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
UV=${UV:-$(command -v uv || true)}
PYTHON=${PYTHON:-$ROOT_DIR/.venv/bin/python}
SWEEP_NAME=${SWEEP_NAME:-all_heads_30m}
WORLD_SIZE=${WORLD_SIZE:-8}
DATA_ROOT=${DATA_ROOT:-$ROOT_DIR/data/kvp_all_heads_30m}
DATA_PATH="$DATA_ROOT/gqa_safetensors/simonjegou_ruler/Qwen2.5-7B-Instruct/temperature_0.00"
AGENTS_ROOT="$ROOT_DIR/agents/grouped/$SWEEP_NAME"
RUN_ROOT=${RUN_ROOT:-$ROOT_DIR/data/continual_all_heads}
TARGET_STEPS=${TARGET_STEPS:-auto}
CYCLE_STEPS=${CYCLE_STEPS:-60}
EVAL_INTERVAL=${EVAL_INTERVAL:-4}
CHECKPOINT_INTERVAL=${CHECKPOINT_INTERVAL:-1}
MAX_CHECKPOINTS_TO_KEEP=${MAX_CHECKPOINTS_TO_KEEP:-512}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-4}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-2}
START_EPOCH=${START_EPOCH:-$(date +%s)}

if [[ -n "$UV" ]]; then
    RUN_PYTHON=("$UV" run python)
elif [[ -x "$PYTHON" ]]; then
    RUN_PYTHON=("$PYTHON")
else
    echo "Neither uv nor $PYTHON is available; cannot continue training." >&2
    exit 1
fi

if [[ ! -f "$DATA_PATH/train.txt" || ! -f "$DATA_PATH/val.txt" ]]; then
    echo "Missing generated trace split files under $DATA_PATH" >&2
    exit 1
fi

read -r CURRENT_MIN_STEP CURRENT_MAX_STEP FOUND_AGENTS < <(
    AGENTS_ROOT="$AGENTS_ROOT" "${RUN_PYTHON[@]}" - <<'PY'
import os
from pathlib import Path

root = Path(os.environ["AGENTS_ROOT"])
steps = []
missing = []
for layer in range(28):
    for head in range(4):
        head_dir = root / f"layer_{layer:06d}" / f"kv_head_{head:03d}"
        checkpoints = []
        for path in head_dir.glob("*/checkpoints/*.pth"):
            try:
                checkpoints.append((int(path.stem), path))
            except ValueError:
                pass
        if checkpoints:
            steps.append(max(checkpoints)[0])
        else:
            missing.append(f"layer_{layer:06d}/kv_head_{head:03d}")

if missing:
    raise SystemExit("Missing checkpoints for: " + ", ".join(missing[:8]))
print(min(steps), max(steps), len(steps))
PY
)

if [[ "$TARGET_STEPS" == "auto" ]]; then
    TARGET_STEPS=$((CURRENT_MIN_STEP + CYCLE_STEPS))
fi

if ((TARGET_STEPS <= CURRENT_MIN_STEP)); then
    echo "All heads are already at or beyond target step $TARGET_STEPS."
else
    echo "Continuing $FOUND_AGENTS heads from min/max step $CURRENT_MIN_STEP/$CURRENT_MAX_STEP to target step $TARGET_STEPS"
fi

LOG_ROOT="$RUN_ROOT/logs/step_${TARGET_STEPS}_$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_ROOT"

mapfile -t JOBS < <("${RUN_PYTHON[@]}" - <<'PY'
for layer in range(28):
    for head in range(4):
        print(layer, head)
PY
)

job_index=0
while ((TARGET_STEPS > CURRENT_MIN_STEP && job_index < ${#JOBS[@]})); do
    wave_pids=()
    wave_labels=()
    for gpu in $(seq 0 $((WORLD_SIZE - 1))); do
        if ((job_index >= ${#JOBS[@]})); then
            break
        fi
        read -r layer head <<<"${JOBS[$job_index]}"
        log_file="$LOG_ROOT/train_L${layer}_H${head}.log"
        (
            export CUDA_VISIBLE_DEVICES="$gpu"
            export KVCOMPRESSION_DATA_ROOT="$DATA_ROOT"
            export DISABLE_TORCH_COMPILER=1
            "${RUN_PYTHON[@]}" \
                src/kvcompression/entrypoints/rl/train_agent_sampler_distributed.py \
                --config configs/train_single_head.yaml \
                target_layer_idx="$layer" \
                kv_head_idx="$head" \
                sweep_name="$SWEEP_NAME" \
                distributed=False \
                device=cuda \
                remote_dir=null \
                compile_agent=False \
                loader.train.batch_size="$TRAIN_BATCH_SIZE" \
                loader.train.dataloader_num_workers=1 \
                loader.eval.batch_size="$EVAL_BATCH_SIZE" \
                loader.eval.dataloader_num_workers=1 \
                training.num_epochs_or_steps="$TARGET_STEPS" \
                training.eval_interval="$EVAL_INTERVAL" \
                training.eval_at_start=False \
                training.eval_episodes=null \
                training.save_best_model=True \
                trainer.ema_burnin_steps=0 \
                trainer.scheduler_config.warmup_steps=1 \
                resume.auto_resume=True \
                resume.checkpoint_interval="$CHECKPOINT_INTERVAL" \
                resume.max_checkpoints_to_keep="$MAX_CHECKPOINTS_TO_KEEP" \
                plotting.enabled=False \
                final_evaluation.enabled=False
        ) >"$log_file" 2>&1 &
        wave_pids+=("$!")
        wave_labels+=("L${layer}_H${head}")
        job_index=$((job_index + 1))
    done

    wave_failed=0
    for i in "${!wave_pids[@]}"; do
        if ! wait "${wave_pids[$i]}"; then
            echo "Training job ${wave_labels[$i]} failed; see $LOG_ROOT/train_${wave_labels[$i]}.log" >&2
            wave_failed=1
        fi
    done
    if ((wave_failed)); then
        exit 1
    fi
done

echo "Validating checkpoint coverage with the official local validator"
"${RUN_PYTHON[@]}" scripts/orchestration/agent_registry.py validate-sweep "$SWEEP_NAME" \
    --local-agents-root "$ROOT_DIR/agents" \
    --expected-layers "$(seq -s, 0 27)" \
    --expected-heads "0,1,2,3" \
    --expected-nagents 112 \
    >"$RUN_ROOT/official_validator_step_${TARGET_STEPS}.log" 2>&1

echo "Writing aggregate training report"
"${RUN_PYTHON[@]}" scripts/validate_smoke_run.py \
    --skip-trace-validation \
    --checkpoint-root "$AGENTS_ROOT" \
    --all-heads \
    --output "$RUN_ROOT/report_step_${TARGET_STEPS}.json" \
    --start-epoch "$START_EPOCH"

TARGET_STEPS="$TARGET_STEPS" RUN_ROOT="$RUN_ROOT" "${RUN_PYTHON[@]}" - <<'PY'
import json
import os
from pathlib import Path

target = os.environ["TARGET_STEPS"]
run_root = Path(os.environ["RUN_ROOT"])
report = json.loads((run_root / f"report_step_{target}.json").read_text())
training = report["training"]
summary = {
    "passed": report["passed"],
    "found_agents": training["found_agents"],
    "aggregate_baseline_cost": training["aggregate_baseline_cost"],
    "aggregate_final_cost": training["aggregate_final_cost"],
    "aggregate_relative_cost_reduction": training["aggregate_relative_cost_reduction"],
    "coverage_valid": training["coverage_valid"],
    "repeated_evaluations_valid": training["repeated_evaluations_valid"],
    "finite_updates_valid": training["finite_updates_valid"],
}
print(json.dumps(summary, indent=2))
PY

echo "Continuation cycle complete: $RUN_ROOT/report_step_${TARGET_STEPS}.json"
