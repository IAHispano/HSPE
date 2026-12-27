#!/usr/bin/env bash
# Matched offline fine-tuning experiments. Keep the external test set out of model selection.
set -euo pipefail

mode="${1:-}"
source_weights="${2:-}"
if [[ "$mode" != smoke && "$mode" != compare ]] || [[ ! -s "$source_weights" || $# -gt 3 ]]; then
    echo "Usage: $0 {smoke|compare} runs/final_offline/epochs/raw_NNNN.pt [output_root]" >&2
    exit 2
fi
PY="${PY:-.venv/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seed="${DRAW_SEED:-2026}"
root="${3:-runs/v2}/$mode-$seed"
args=(--preset tcn_bigru_sym --init-weights "$source_weights" --dataset "${TRAIN_DATA:-dataset/train}"
      --seed 42 --draw-seed "$seed" --epochs 8 --warmup-epochs 1 --epoch-samples 4000 --lr 0.00005)
if [[ "$mode" == smoke ]]; then
    export CUDA_VISIBLE_DEVICES=""
    args+=(--dry-run --batch-size 2 --workers 0)
else
    args+=(--batch-size "${BATCH_SIZE:-16}" --workers "${WORKERS:-4}" --resume --validate-every 4)
fi

for variant in control teacher interval both; do
    out="$root/$variant"
    extra=()
    if [[ "$variant" == teacher || "$variant" == both ]]; then
        extra+=(--clean-teacher "$source_weights" --teacher-weight 0.2)
    fi
    if [[ "$variant" == interval || "$variant" == both ]]; then
        extra+=(--interval-weight 0.05)
    fi
    echo "=== HSPE v2 $mode / $variant ==="
    "$PY" -u -m hspe.train "${args[@]}" "${extra[@]}" --out "$out"
    if [[ "$mode" == compare ]]; then
        "$PY" -m hspe.export_onnx --weights "$out/weights.pt" --out "$out/model.onnx"
    fi
done
