"""
Per-image TP / FP / FN check for a YOLO detector against YOLO-format labels.

Usage:
  python check_matches.py --weights best.pt --images dataset/images/val \
      --labels dataset/labels/val --imgsz 1280 --conf 0.25

Saves annotated images to ./match_check/
  green  = true positive (prediction matched a ground-truth box)
  red    = false positive (prediction with no matching ground truth)
  yellow = false negative (ground truth the model missed)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def iou(a, b):
    """IoU between two boxes in xyxy pixel format."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def load_gt(label_path, w, h):
    """Read YOLO txt (cls cx cy bw bh, normalized) -> list of xyxy pixel boxes."""
    boxes = []
    if label_path.exists():
        for line in label_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                          (cx + bw / 2) * w, (cy + bh / 2) * h])
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5, help="IoU needed to count as a match")
    ap.add_argument("--out", default="match_check")
    args = ap.parse_args()

    model = YOLO(args.weights)
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    img_paths = sorted(p for p in Path(args.images).iterdir()
                       if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})

    tot_tp = tot_fp = tot_fn = 0
    print(f"{'image':<14}{'GT':>4}{'pred':>6}{'TP':>5}{'FP':>5}{'FN':>5}   FP confidences")

    for p in img_paths:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = load_gt(Path(args.labels) / f"{p.stem}.txt", w, h)

        res = model.predict(str(p), imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        preds = res.boxes.xyxy.cpu().numpy().tolist()
        confs = res.boxes.conf.cpu().numpy().tolist()

        # Greedy matching, highest confidence first
        order = np.argsort(confs)[::-1]
        gt_used = [False] * len(gt)
        tp_idx, fp_idx = [], []
        for i in order:
            best_j, best_iou = -1, args.iou
            for j, g in enumerate(gt):
                if not gt_used[j]:
                    v = iou(preds[i], g)
                    if v >= best_iou:
                        best_j, best_iou = j, v
            if best_j >= 0:
                gt_used[best_j] = True
                tp_idx.append(i)
            else:
                fp_idx.append(i)
        fn_idx = [j for j, used in enumerate(gt_used) if not used]

        tot_tp += len(tp_idx)
        tot_fp += len(fp_idx)
        tot_fn += len(fn_idx)

        fp_conf_str = ", ".join(f"{confs[i]:.2f}" for i in fp_idx)
        flag = "  <--" if fp_idx or fn_idx else ""
        print(f"{p.stem:<14}{len(gt):>4}{len(preds):>6}{len(tp_idx):>5}"
              f"{len(fp_idx):>5}{len(fn_idx):>5}   {fp_conf_str}{flag}")

        # Draw
        for i in tp_idx:
            x1, y1, x2, y2 = map(int, preds[i])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
        for i in fp_idx:
            x1, y1, x2, y2 = map(int, preds[i])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, f"FP {confs[i]:.2f}", (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        for j in fn_idx:
            x1, y1, x2, y2 = map(int, gt[j])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 255), 2)
            cv2.putText(img, "FN", (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)
        cv2.imwrite(str(out_dir / f"{p.stem}.png"), img)

    prec = tot_tp / (tot_tp + tot_fp + 1e-9)
    rec = tot_tp / (tot_tp + tot_fn + 1e-9)
    print(f"\nTotal  TP={tot_tp}  FP={tot_fp}  FN={tot_fn}   "
          f"precision={prec:.3f}  recall={rec:.3f}  (IoU>={args.iou}, conf>={args.conf})")
    print(f"Annotated images saved to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
