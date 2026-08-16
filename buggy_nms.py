"""
Object Detection Pipeline — Non-Max Suppression Bug Demo
Simulates a real-world bug: NMS IoU threshold set too high, causing
duplicate/overlapping boxes to survive suppression, tanking precision.
"""
import numpy as np

def iou(box1, box2):
    x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
    area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0

def nms(boxes, scores, iou_thresh):
    idxs = np.argsort(scores)[::-1]
    keep = []
    while len(idxs) > 0:
        i = idxs[0]
        keep.append(i)
        rest = idxs[1:]
        ious = np.array([iou(boxes[i], boxes[j]) for j in rest])
        idxs = rest[ious < iou_thresh]  # BUG: threshold too high (0.9) keeps near-dupes
    return keep

def generate_synthetic_data(n_objects=20, seed=42):
    rng = np.random.RandomState(seed)
    boxes, scores, gt_count = [], [], n_objects
    for _ in range(n_objects):
        x1, y1 = rng.uniform(0, 400, 2)
        w, h = rng.uniform(20, 80, 2)
        box = [x1, y1, x1+w, y1+h]
        # simulate multiple detections per object (common real-world issue)
        for _ in range(rng.randint(1, 4)):
            jitter = rng.uniform(-5, 5, 4)
            boxes.append([box[k] + jitter[k] for k in range(4)])
            scores.append(rng.uniform(0.5, 0.99))
    return np.array(boxes), np.array(scores), gt_count

def evaluate(iou_thresh, label):
    boxes, scores, gt_count = generate_synthetic_data()
    keep = nms(boxes, scores, iou_thresh)
    detections = len(keep)
    precision = gt_count / detections if detections > gt_count else detections / gt_count
    print(f"[{label}] IoU threshold={iou_thresh} | Raw boxes={len(boxes)} | "
          f"Ground truth objects={gt_count} | Boxes after NMS={detections} | "
          f"Precision proxy={precision:.2f}")
    return detections, gt_count

if __name__ == "__main__":
    print("=== BUGGY: IoU threshold 0.9 (too permissive, keeps near-duplicate boxes) ===")
    evaluate(0.9, "BUGGY")
