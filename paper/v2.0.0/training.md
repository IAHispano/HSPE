# Original v2.0.0 training commands

Run from the repository root with the prepared training data and training dependencies.

```bash
# 3. Reproduce the original v2.0.0 experiments below. Train HSPE (V2 Offline, 65 epochs, clean-audio time-reversal KL)
PYTHONPATH=. .venv/bin/python -m hspe.train \
    --preset v2_clean_flagship --out runs/v2_clean_flagship --seed 137 \
    --split-file paper/release/splits_singer_disjoint.json --eval-seed 42 \
    --epochs 65 --warmup-epochs 5 --decay-frac 0.35 --swa-tail 0.20 \
    --epoch-samples 12000 --batch-size 16 --chunk-seconds 1.8 --lr 1.5e-3 --weight-decay 1.5e-4 \
    --soft-f1-weight 0.20 --clean-rev-prob 0.50 --clean-sym-weight 0.50 \
    --subharm-prob 0.12 --period3-share 0.65 --subharm-min-f0-k2 270 --subharm-min-f0-k3 280 \
    --singing-musdb-prob 0.18 --gain-swell-prob 0.20

# 4. Train HSPE-Fast (V2 Causal, 100 epochs, teacher-distilled + cold-start)
PYTHONPATH=. .venv/bin/python -m hspe.train \
    --preset hspe_v2_fast --out runs/hspe_v2_fast --seed 137 \
    --split-file paper/release/splits_singer_disjoint.json --eval-seed 42 \
    --epochs 100 --warmup-epochs 5 --decay-frac 0.35 --swa-tail 0.20 \
    --epoch-samples 12000 --batch-size 16 --lr 1.8e-3 --weight-decay 1.0e-4 \
    --cold-start-prob 0.25 --soft-f1-weight 0.20 \
    --clean-teacher runs/v2_research/hspe_v2_offline_75ep/weights.pt --teacher-weight 0.35 \
    --subharm-prob 0.12 --period3-share 0.65 --subharm-min-f0-k2 275 --subharm-min-f0-k3 280 \
    --singing-musdb-prob 0.22 --gain-swell-prob 0.20

# 5. Export verified self-contained ONNX graph
PYTHONPATH=. .venv/bin/python -m hspe.export_onnx \
    --weights runs/v2_clean_flagship/weights.pt --out paper/v2.0.0/hspe_offline.onnx
```
