#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
UV=${UV:-$(command -v uv || true)}
HF=${HF:-$(command -v hf || true)}
PYTHON=${PYTHON:-$ROOT_DIR/.venv/bin/python}
START_EPOCH=${START_EPOCH:-$(date +%s)}
SWEEP_NAME=${SWEEP_NAME:-all_heads_30m}
WORLD_SIZE=${WORLD_SIZE:-8}
DATA_ROOT=${DATA_ROOT:-$ROOT_DIR/data/kvp_all_heads_30m}
DATA_PATH="$DATA_ROOT/gqa_safetensors/simonjegou_ruler/Qwen2.5-7B-Instruct/temperature_0.00"
RUN_ROOT="$ROOT_DIR/data/all_heads_30m"
LOG_ROOT="$RUN_ROOT/logs"
MODEL_REVISION=${MODEL_REVISION:-a09a35458c702b33eeacc393d103063234e8bc28}
DATASET_REVISION=${DATASET_REVISION:-24adceac8a0e6532936e8d721cd9e9084d2e4686}

BOOTSTRAP_DEADLINE=$((START_EPOCH + 420))
DATAGEN_DEADLINE=$((START_EPOCH + 900))
TRAIN_DEADLINE=$((START_EPOCH + 1680))
END_DEADLINE=$((START_EPOCH + 1800))

TRAIN_TARGET=${TRAIN_TARGET:-48}
VAL_TARGET=${VAL_TARGET:-16}
MIN_TRAIN=${MIN_TRAIN:-24}
MIN_VAL=${MIN_VAL:-8}
STEPS_PER_HEAD=${STEPS_PER_HEAD:-4}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-4}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-2}
CLEAN_OUTPUTS=${CLEAN_OUTPUTS:-1}

if ((CLEAN_OUTPUTS)); then
    rm -rf "$RUN_ROOT" "$ROOT_DIR/agents/grouped/$SWEEP_NAME"
fi
mkdir -p "$LOG_ROOT"

if [[ -n "$UV" ]]; then
    RUN_PYTHON=("$UV" run python)
    SYNC_ENV=("$UV" sync)
elif [[ -x "$PYTHON" ]]; then
    RUN_PYTHON=("$PYTHON")
    SYNC_ENV=()
else
    echo "Neither uv nor $PYTHON is available; cannot run the smoke workflow." >&2
    exit 1
fi

now_epoch() {
    date +%s
}

remaining_until() {
    local deadline=$1
    local remaining=$((deadline - $(now_epoch)))
    if ((remaining < 1)); then
        remaining=1
    fi
    echo "$remaining"
}

wait_until() {
    local pid=$1
    local deadline=$2
    while kill -0 "$pid" 2>/dev/null; do
        if (( $(now_epoch) >= deadline )); then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
            return 124
        fi
        sleep 2
    done
    wait "$pid"
}

kill_many() {
    for pid in "$@"; do
        kill "$pid" 2>/dev/null || true
    done
    for pid in "$@"; do
        wait "$pid" 2>/dev/null || true
    done
}

echo "M0 bootstrap: syncing environment and model"
bootstrap_pids=()
if [[ ! -x "$ROOT_DIR/.venv/bin/python" ]]; then
    if ((${#SYNC_ENV[@]} == 0)); then
        echo "Project .venv is missing and uv is not available to create it." >&2
        exit 1
    fi
    ("${SYNC_ENV[@]}") >"$LOG_ROOT/bootstrap_uv_sync.log" 2>&1 &
    bootstrap_pids+=("$!")
fi
if [[ ! -f "$ROOT_DIR/models/Qwen2.5-7B-Instruct/model-00004-of-00004.safetensors" ]]; then
    if [[ -z "$HF" ]]; then
        echo "Model is missing and the Hugging Face CLI (hf) is not available." >&2
        exit 1
    fi
    (
        "$HF" download Qwen/Qwen2.5-7B-Instruct \
            --revision "$MODEL_REVISION" \
            --local-dir "$ROOT_DIR/models/Qwen2.5-7B-Instruct" \
            --max-workers 8
    ) >"$LOG_ROOT/bootstrap_model_download.log" 2>&1 &
    bootstrap_pids+=("$!")
fi

for pid in "${bootstrap_pids[@]}"; do
    if ! wait_until "$pid" "$BOOTSTRAP_DEADLINE"; then
        echo "Bootstrap did not complete by minute 7" >&2
        tail -n 80 "$LOG_ROOT"/bootstrap_*.log >&2 || true
        exit 1
    fi
done

rm -rf "$DATA_ROOT"

SAMPLE_INDICES=$(
    ROOT_DIR="$ROOT_DIR" TRAIN_TARGET="$TRAIN_TARGET" VAL_TARGET="$VAL_TARGET" "${RUN_PYTHON[@]}" - <<'PY'
import os
from pathlib import Path

root = Path(os.environ["ROOT_DIR"])
train_target = int(os.environ["TRAIN_TARGET"])
val_target = int(os.environ["VAL_TARGET"])
train = (root / "assets/ruler_split/train.txt").read_text().splitlines()[:train_target]
val = (root / "assets/ruler_split/val.txt").read_text().splitlines()[:val_target]
to_id = lambda value: int(value.rsplit("_", 1)[1])
train, val = list(map(to_id, train)), list(map(to_id, val))
ordered = []
for rank in range(8):
    t = train[rank * (train_target // 8) : (rank + 1) * (train_target // 8)]
    v = val[rank * (val_target // 8) : (rank + 1) * (val_target // 8)]
    ordered.extend(t[:3] + v[:1] + t[3:] + v[1:])
print(",".join(map(str, ordered)))
PY
)

echo "M1 datagen: generating full-head traces until minute 15"
datagen_pids=()
for rank in $(seq 0 $((WORLD_SIZE - 1))); do
    "${RUN_PYTHON[@]}" \
        src/kvcompression/entrypoints/datagen/unroll_and_store.py \
        --config configs/preprocess_ruler.yaml \
        "device=cuda:$rank" \
        output_dir="$DATA_ROOT/gqa_safetensors" \
        remote_dir=null \
        dataset_revision="$DATASET_REVISION" \
        "sample_indices=[$SAMPLE_INDICES]" \
        total_num_chunks="$WORLD_SIZE" \
        current_chunk="$rank" \
        >"$LOG_ROOT/datagen_$rank.log" 2>&1 &
    datagen_pids+=("$!")
done

datagen_failed=0
for pid in "${datagen_pids[@]}"; do
    if ! wait_until "$pid" "$DATAGEN_DEADLINE"; then
        datagen_failed=1
    fi
done
kill_many "${datagen_pids[@]}"

mkdir -p "$DATA_PATH"
ROOT_DIR="$ROOT_DIR" DATA_PATH="$DATA_PATH" RUN_ROOT="$RUN_ROOT" \
TRAIN_TARGET="$TRAIN_TARGET" VAL_TARGET="$VAL_TARGET" \
MIN_TRAIN="$MIN_TRAIN" MIN_VAL="$MIN_VAL" "${RUN_PYTHON[@]}" - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["ROOT_DIR"])
data_path = Path(os.environ["DATA_PATH"])
run_root = Path(os.environ["RUN_ROOT"])
train_target = int(os.environ["TRAIN_TARGET"])
val_target = int(os.environ["VAL_TARGET"])
min_train = int(os.environ["MIN_TRAIN"])
min_val = int(os.environ["MIN_VAL"])
train_candidates = (root / "assets/ruler_split/train.txt").read_text().splitlines()[:train_target]
val_candidates = (root / "assets/ruler_split/val.txt").read_text().splitlines()[:val_target]

def complete(sample: str) -> bool:
    sample_path = data_path / sample
    return (
        (sample_path / "prompt_ntokens.safetensors").is_file()
        and (
            sample_path
            / "layer_000027"
            / "kv_head_003"
            / "attention_tensors.safetensors"
        ).is_file()
    )

train = [sample for sample in train_candidates if complete(sample)]
val = [sample for sample in val_candidates if complete(sample)]
data_path.mkdir(parents=True, exist_ok=True)
(data_path / "train.txt").write_text("\n".join(train) + ("\n" if train else ""))
(data_path / "val.txt").write_text("\n".join(val) + ("\n" if val else ""))
summary = {
    "train_complete": len(train),
    "val_complete": len(val),
    "min_train": min_train,
    "min_val": min_val,
    "passed": len(train) >= min_train and len(val) >= min_val,
}
run_root.mkdir(parents=True, exist_ok=True)
(run_root / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
raise SystemExit(0 if summary["passed"] else 1)
PY

if ((datagen_failed)); then
    echo "Datagen hit the M1 deadline or a worker failed; continuing with completed traces." >&2
fi

"${RUN_PYTHON[@]}" scripts/validate_smoke_run.py \
    --data-path "$DATA_PATH" \
    --all-heads \
    --output "$RUN_ROOT/traces.json" \
    --start-epoch "$START_EPOCH"

echo "M2 training: training 112 heads in 8-GPU single-process waves until minute 28"
mapfile -t JOBS < <("${RUN_PYTHON[@]}" - <<'PY'
for layer in range(28):
    for head in range(4):
        print(layer, head)
PY
)

job_index=0
while ((job_index < ${#JOBS[@]})); do
    if (( $(now_epoch) >= TRAIN_DEADLINE )); then
        echo "Training deadline reached before all heads launched" >&2
        break
    fi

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
                training.num_epochs_or_steps="$STEPS_PER_HEAD" \
                training.eval_interval="$STEPS_PER_HEAD" \
                training.eval_at_start=True \
                training.eval_episodes=null \
                training.save_best_model=True \
                trainer.ema_burnin_steps=0 \
                trainer.scheduler_config.warmup_steps=1 \
                resume.checkpoint_interval="$STEPS_PER_HEAD" \
                plotting.enabled=False \
                final_evaluation.enabled=False
        ) >"$log_file" 2>&1 &
        wave_pids+=("$!")
        wave_labels+=("L${layer}_H${head}")
        job_index=$((job_index + 1))
    done

    wave_failed=0
    for i in "${!wave_pids[@]}"; do
        if ! wait_until "${wave_pids[$i]}" "$TRAIN_DEADLINE"; then
            echo "Training job ${wave_labels[$i]} did not complete before deadline" >&2
            wave_failed=1
        fi
    done
    kill_many "${wave_pids[@]}"

    if ((wave_failed)); then
        break
    fi
done

echo "M3 official local sweep validation and aggregate report"
set +e
"${RUN_PYTHON[@]}" scripts/orchestration/agent_registry.py validate-sweep "$SWEEP_NAME" \
    --local-agents-root "$ROOT_DIR/agents" \
    --expected-layers "$(seq -s, 0 27)" \
    --expected-heads "0,1,2,3" \
    --expected-nagents 112 \
    >"$RUN_ROOT/official_validator.log" 2>&1
validator_status=$?
set -e

"${RUN_PYTHON[@]}" scripts/validate_smoke_run.py \
    --data-path "$DATA_PATH" \
    --checkpoint-root "$ROOT_DIR/agents/grouped/$SWEEP_NAME" \
    --all-heads \
    --output "$RUN_ROOT/report.json" \
    --start-epoch "$START_EPOCH"

if ((validator_status != 0)); then
    echo "Official local sweep validation failed" >&2
    tail -n 120 "$RUN_ROOT/official_validator.log" >&2 || true
    exit "$validator_status"
fi

if (( $(now_epoch) > END_DEADLINE )); then
    echo "Run exceeded the 30-minute budget" >&2
    exit 1
fi

echo "All-head smoke run complete: $RUN_ROOT/report.json"
