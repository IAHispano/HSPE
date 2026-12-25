#!/usr/bin/env bash
# HSPE (Harmonic-Spectral Pitch Estimation) Controlled Ablation Ladder + Final Offline & Realtime Training Suite
set -euo pipefail

PY="${PY:-.venv/bin/python}"
TRAIN_DATA="${TRAIN_DATA:-dataset/train}"
EVAL_HOOK="${EVAL_HOOK:-}"

export_and_eval() {
    local run_dir="$1"
    local tag="$2"
    echo "=== Exporting ONNX: ${tag} (${run_dir}) ==="
    "$PY" -m hspe.export_onnx --weights "${run_dir}/weights.pt" --out "${run_dir}/model.onnx"
    if [[ -n "$EVAL_HOOK" && -x "$EVAL_HOOK" ]]; then
        "$EVAL_HOOK" "${run_dir}" "${tag}"
    fi
}

PHASE="${1:-ablation}"

if [[ "$PHASE" == "ablation" ]]; then
    # Phase 1: Fast controlled ablations (35 epochs x 12k samples)
    # 1A: Flagship HSPE-TCN (B=36, phase/IFD, rich confidence head) on full curated corpus
    "$PY" -m hspe.train --dataset "$TRAIN_DATA" --corpora full --preset tcn_offline \
        --out runs/abl_tcn_offline --epochs 35 --epoch-samples 12000 --batch-size 24 --workers 6
    export_and_eval runs/abl_tcn_offline "abl_tcn_offline"

    # 1B: Dilated TCN vs. TCN + Bottleneck BiGRU
    "$PY" -m hspe.train --dataset "$TRAIN_DATA" --corpora full --preset tcn_bigru \
        --out runs/abl_tcn_bigru --epochs 35 --epoch-samples 12000 --batch-size 24 --workers 6
    export_and_eval runs/abl_tcn_bigru "abl_tcn_bigru"

    # 1C: Phase Coherence / IFD ablation (OFF)
    "$PY" -m hspe.train --dataset "$TRAIN_DATA" --corpora full --preset tcn_no_phase \
        --out runs/abl_tcn_no_phase --epochs 35 --epoch-samples 12000 --batch-size 24 --workers 6
    export_and_eval runs/abl_tcn_no_phase "abl_tcn_no_phase"

    # 1D: Finer 25c/bin (B=48) grid vs 33.3c/bin (B=36)
    "$PY" -m hspe.train --dataset "$TRAIN_DATA" --corpora full --preset tcn_b48 \
        --out runs/abl_tcn_b48 --epochs 35 --epoch-samples 12000 --batch-size 24 --workers 6
    export_and_eval runs/abl_tcn_b48 "abl_tcn_b48"

    # 1E: Base speech+music corpus ONLY vs. Full curated singing+synthetic corpus
    "$PY" -m hspe.train --dataset "$TRAIN_DATA" --corpora base --preset tcn_offline \
        --out runs/abl_base_data --epochs 35 --epoch-samples 12000 --batch-size 24 --workers 6
    export_and_eval runs/abl_base_data "abl_base_data"

elif [[ "$PHASE" == "final_offline" ]]; then
    # Phase 2: Full Offline Zero-Lag Model training
    PRESET="${2:-tcn_offline}"
    "$PY" -m hspe.train --dataset "$TRAIN_DATA" --corpora full --preset "$PRESET" \
        --out runs/final_offline --epochs 160 --epoch-samples 16000 --batch-size 24 --workers 6
    export_and_eval runs/final_offline "final_offline_${PRESET}"

elif [[ "$PHASE" == "final_realtime" ]]; then
    # Phase 3: Full Causal Low-Latency Streaming Variant (30-40 ms bounded lookahead)
    "$PY" -m hspe.train --dataset "$TRAIN_DATA" --corpora full --preset tcn_realtime \
        --out runs/final_realtime --epochs 160 --epoch-samples 16000 --batch-size 24 --workers 6
    export_and_eval runs/final_realtime "final_realtime"

else
    echo "Usage: $0 [ablation | final_offline [preset] | final_realtime]"
    exit 1
fi
