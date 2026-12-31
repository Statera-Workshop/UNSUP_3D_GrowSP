# UNSUP_3D_GrowSP

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `perception.segmentation` |
| Learning paradigm (method) | unsupervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 2/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 4).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI object images + LiDAR scans |
| Verdict | **pass** - converged, above the random-weight reference |
| Metric | point mIoU (4 classes), 32 clusters with majority labels = **0.2001** (reference: chance / trivial baseline = 0.1964) |
| Training loss, first 10 % → last 10 % | 1.2566 → 0.54779 |
| Compute | 0.399 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 2/4 pass |

![training loss](results/curve.png)

## Notes

GrowSP (Zhang et al. 2023): super-points grow by merging while a network is trained on clusters of their features (semantic primitives); class IoU [0.681, 0.109, 0.01, 0.001], reference [0.689, 0.086, 0.01, 0.0]; 12000 steps, batch 8; peak VRAM 6.6 GiB; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/xssl4.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/xssl4.py --model growsp
python - <<'EOF'
import json; print(json.load(open("runs/xss4_growsp/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
