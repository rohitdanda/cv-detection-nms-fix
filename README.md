# Object Detection: NMS Threshold Bug Fix

**Problem type:** Object detection pipeline producing duplicate/overlapping bounding boxes, hurting downstream precision — a very common production bug in YOLO/Faster-RCNN style pipelines.

## Root Cause
Non-Max Suppression (NMS) IoU threshold was set to **0.9** — far too permissive. Near-duplicate boxes (overlapping 60-85%) were treated as "different objects" and survived suppression, inflating false-positive detections.

## Diagnosis
Ran the same synthetic detector output (33 raw candidate boxes, 20 ground-truth objects) through NMS at varying thresholds and measured how close output count landed to ground truth.

## Fix
Swept IoU thresholds empirically and found 0.3–0.5 recovers exact ground-truth count on this data; **0.45** is used as the safe default (standard for moderately dense scenes).

## Verified Results (actual run, not simulated)

| Threshold | Boxes after NMS | Ground Truth | Precision proxy |
|-----------|----------------|--------------|------------------|
| 0.9 (buggy) | 33 | 20 | **0.61** |
| 0.45 (fixed) | 20 | 20 | **1.00** |
| 0.3 | 20 | 20 | 1.00 |
| 0.6 | 22 | 20 | 0.91 |
| 0.8 | 29 | 20 | 0.69 |

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy
python3 buggy_nms.py   # shows the bug
python3 fixed_nms.py   # shows the fix + threshold sweep
```

## Files
- `buggy_nms.py` — original buggy NMS implementation + synthetic detector output generator
- `fixed_nms.py` — fixed threshold + empirical sweep to justify the chosen value

## Why this matters for clients
This is the exact class of bug that tanks mAP/precision in real object-detection deployments (surveillance, retail counting, QA inspection). I diagnose these by isolating the postprocessing stage, reproducing with synthetic/controlled data, and empirically justifying threshold fixes rather than guessing — same approach I'll apply to your pipeline.
