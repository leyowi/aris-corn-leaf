# ARIS - Raspberry Pi 5 benchmark

**Run:** 2026-12-15 00:30 \
**Device:** aarch64, Python 3.13.5 \
**Photos:** 38 test photos x 3 repeats, image size 640 \
**Classifier:** models\disease_classify\mobilenet_v2_v1_wide_s123\best.pt \

| Format | Pipeline ms (median, mean) | Photos per second | Stage 1 ms | Stage 2 ms | Stage 3 ms | Baseline ms (median, mean) | Same labels as PC | CPU temp at end |
|---|---|---|---|---|---|---|---|---|
| onnx | 422 / 440 | 2.27 | 159 | 228 | 52 | 231 / 233 | 37/38 | 75.7'C |
| ncnn | 218 / 238 | 4.21 | 73 | 114 | 51 | 139 / 141 | 36/38 | 72.5'C |

"Same labels as PC" = photos where the Pi gives exactly the same disease labels as
the dev PC pipeline. Small differences can come from numeric precision in export;
large differences mean an export problem.
