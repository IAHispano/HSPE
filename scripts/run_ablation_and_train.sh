#!/usr/bin/env bash
# HSPE controlled ablations and final training. Re-run to resume at epoch boundaries.
set -euo pipefail

PY="${PY:-.venv/bin/python}"
TRAIN_DATA="${TRAIN_DATA:-dataset/train}"
EVAL_HOOK="${EVAL_HOOK:-}"
BATCH_SIZE="${BATCH_SIZE:-16}"
WORKERS="${WORKERS:-4}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [[ -n "$EVAL_HOOK" && ! -x "$EVAL_HOOK" ]]; then
    echo "Evaluation hook is not executable: $EVAL_HOOK" >&2
    exit 1
fi

run_model() {
    local tag="$1" preset="$2" corpora="$3" epochs="$4" samples="$5"
    local dir="runs/$tag"
    local validation_interval=0
    if [[ "$tag" == final_* ]]; then validation_interval=10; fi
    echo "=== $(date -Is) Training $tag ==="
    "$PY" -u -m hspe.train --dataset "$TRAIN_DATA" --corpora "$corpora" --preset "$preset" \
        --out "$dir" --epochs "$epochs" --epoch-samples "$samples" --batch-size "$BATCH_SIZE" \
        --workers "$WORKERS" --validation-corpora full --validate-every "$validation_interval" \
        --resume --keep-epoch-ckpts
    if [[ ! -s "$dir/export.json" || ! -s "$dir/model.onnx" || "$dir/weights.pt" -nt "$dir/model.onnx" ]]; then
        "$PY" -m hspe.export_onnx --weights "$dir/weights.pt" --out "$dir/model.onnx"
    fi
    if [[ -n "$EVAL_HOOK" && ! "$dir/.evaluated" -nt "$dir/model.onnx" ]]; then
        "$EVAL_HOOK" "$dir" "$tag"
        touch "$dir/.evaluated"
    fi
    echo "=== $(date -Is) Finished $tag ==="
}

case "${1:-ablation}" in
    ablation)
        # Keep independent experiments running if an export or external evaluation fails.
        failed=()
        for preset in tcn_offline tcn_bigru tcn_no_phase tcn_b48 base_data; do
            model="$preset"
            mix=full
            if [[ "$preset" == base_data ]]; then model=tcn_offline; mix=base; fi
            set +e
            (set -e; run_model "abl_$preset" "$model" "$mix" 35 12000)
            status=$?
            set -e
            if ((status != 0)); then
                echo "FAILED abl_$preset (status $status)" >&2
                failed+=("$preset")
            fi
        done
        if ((${#failed[@]})); then
            echo "Incomplete ablations: ${failed[*]}" >&2
            exit 1
        fi
        ;;
    final)
        # A failed export or evaluation must not cancel the other training job.
        status=0
        for phase in final_offline final_realtime; do
            if ! bash "$0" "$phase"; then
                echo "FAILED $phase" >&2
                status=1
            fi
        done
        exit "$status"
        ;;
    final_offline) run_model final_offline "${2:-tcn_bigru_sym}" full 160 16000 ;;
    final_realtime) run_model final_realtime tcn_realtime full 160 16000 ;;
    *) echo "Usage: $0 [ablation | final | final_offline [preset] | final_realtime]" >&2; exit 1 ;;
esac
