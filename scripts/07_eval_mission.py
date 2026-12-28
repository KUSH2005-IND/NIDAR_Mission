import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trt_yolo26 import YOLO26TRT

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def load_yolo_gt(label_path: Path, w: int, h: int, target_class: int = 0):
    boxes = []
    text = label_path.read_text().strip()
    if not text:
        return np.zeros((0, 4), dtype=np.float32)
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5 or int(float(parts[0])) != target_class:
            continue
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = np.clip((cx - bw * 0.5) * w, 0, w)
        y1 = np.clip((cy - bh * 0.5) * h, 0, h)
        x2 = np.clip((cx + bw * 0.5) * w, 0, w)
        y2 = np.clip((cy + bh * 0.5) * h, 0, h)
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
    return np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)


def match_image(preds: np.ndarray, gts: np.ndarray, iou_thr: float = 0.50):
    if len(preds) == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float32), np.zeros(len(gts), dtype=bool)
    order = np.argsort(-preds[:, 4])
    preds = preds[order]
    matched_gt = np.zeros(len(gts), dtype=bool)
    tp = np.zeros(len(preds), dtype=bool)
    best_ious = np.zeros(len(preds), dtype=np.float32)
    ious = iou_matrix(preds[:, :4], gts)
    for i in range(len(preds)):
        if len(gts) == 0:
            break
        candidates = np.where(~matched_gt, ious[i], -1.0)
        j = int(np.argmax(candidates))
        if candidates[j] >= iou_thr:
            tp[i] = True
            matched_gt[j] = True
            best_ious[i] = candidates[j]
    return tp, best_ious, matched_gt


def compute_ap(records, iou_thr: float):
    total_gt = sum(len(r["gt"]) for r in records)
    if total_gt == 0:
        return float("nan")
    all_preds = []
    for idx, r in enumerate(records):
        for p in r["pred"]:
            all_preds.append((idx, float(p[4]), p[:4]))
    if not all_preds:
        return 0.0
    all_preds.sort(key=lambda x: -x[1])
    matched = [np.zeros(len(r["gt"]), dtype=bool) for r in records]
    tp = np.zeros(len(all_preds), dtype=np.float32)
    fp = np.zeros(len(all_preds), dtype=np.float32)

    for k, (idx, _, box) in enumerate(all_preds):
        gts = records[idx]["gt"]
        if len(gts) == 0:
            fp[k] = 1.0
            continue
        ious = iou_matrix(box[None, :], gts)[0]
        candidates = np.where(~matched[idx], ious, -1.0)
        j = int(np.argmax(candidates))
        if candidates[j] >= iou_thr:
            tp[k] = 1.0
            matched[idx][j] = True
        else:
            fp[k] = 1.0

    tp_c = np.cumsum(tp)
    fp_c = np.cumsum(fp)
    rec = tp_c / total_gt
    pre = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], pre, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    xs = np.linspace(0.0, 1.0, 101)
    idxs = np.searchsorted(mrec, xs, side="left")
    return float(np.mean([mpre[i] if i < len(mpre) else 0.0 for i in idxs]))


def eval_at_conf(records, conf_thr: float, iou_thr: float = 0.50):
    tp_sum = fp_sum = fn_sum = neg_imgs = fp_on_neg = 0
    matched_ious = []
    for r in records:
        p = r["pred"][r["pred"][:, 4] >= conf_thr]
        tp, best_ious, matched_gt = match_image(p, r["gt"], iou_thr)
        n_tp = int(tp.sum())
        n_fp = int((~tp).sum())
        n_fn = int((~matched_gt).sum())
        tp_sum += n_tp
        fp_sum += n_fp
        fn_sum += n_fn
        if n_tp:
            matched_ious.extend(best_ious[tp].tolist())
        if len(r["gt"]) == 0:
            neg_imgs += 1
            fp_on_neg += n_fp
    prec = tp_sum / max(1, tp_sum + fp_sum) if (tp_sum + fp_sum) else float("nan")
    rec = tp_sum / max(1, tp_sum + fn_sum) if (tp_sum + fn_sum) else float("nan")
    f1 = (2 * prec * rec / (prec + rec)) if (not np.isnan(prec) and not np.isnan(rec) and (prec + rec) > 0) else float("nan")
    mean_iou = float(np.mean(matched_ious)) if matched_ious else float("nan")
    return dict(
        tp=tp_sum, fp=fp_sum, fn=fn_sum, prec=prec, rec=rec, f1=f1,
        mean_iou=mean_iou, neg_imgs=neg_imgs, fp_on_neg=fp_on_neg,
        fp_per_neg=(fp_on_neg / neg_imgs) if neg_imgs else float("nan"),
    )


def save_failure_vis(record, conf_thr: float, iou_thr: float, out_path: Path):
    img = cv2.imread(str(record["path"]))
    preds = record["pred"][record["pred"][:, 4] >= conf_thr]
    preds = preds[np.argsort(-preds[:, 4])] if len(preds) else preds
    tp, best_ious, matched_gt = match_image(preds, record["gt"], iou_thr)
    if (~tp).sum() == 0 and (~matched_gt).sum() == 0:
        return False
    # Draw missed GTs in blue
    for g, hit in zip(record["gt"], matched_gt):
        if not hit:
            x1, y1, x2, y2 = g.astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 120, 0), 2)
            cv2.putText(img, "MISS", (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 120, 0), 1)
    # Draw TPs in green, FPs in red
    for p, is_tp, iou in zip(preds, tp, best_ious):
        x1, y1, x2, y2 = p[:4].astype(int)
        col = (0, 220, 0) if is_tp else (0, 0, 255)
        lbl = f"TP {p[4]:.2f} IoU={iou:.2f}" if is_tp else f"FP {p[4]:.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(img, lbl, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    return True


def fmt(v, pct=False):
    if np.isnan(v):
        return "-"
    return f"{v*100:.1f}%" if pct else f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="models/yolo26n_pure.engine")
    ap.add_argument("--images", default="data/eval/images")
    ap.add_argument("--labels", default="data/eval/labels")
    ap.add_argument("--conf", type=float, default=0.25, help="Operating conf for slice report & failure gallery")
    ap.add_argument("--eval-min-conf", type=float, default=0.001, help="Min conf kept for mAP/PR sweep")
    ap.add_argument("--iou", type=float, default=0.50)
    ap.add_argument("--out", default="results/mission_eval")
    ap.add_argument("--missing-as-empty", action="store_true")
    args = ap.parse_args()

    img_root = Path(args.images)
    lbl_root = Path(args.labels)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_paths = sorted(p for p in img_root.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not img_paths:
        raise SystemExit(f"No images found under {img_root}")

    det = YOLO26TRT(args.engine, conf=args.eval_min_conf, target_class=0)
    records = []
    skipped = 0
    try:
        det.warmup(10)
        for p in img_paths:
            rel = p.relative_to(img_root)
            lbl_path = lbl_root / rel.with_suffix(".txt")
            if not lbl_path.exists():
                if not args.missing_as_empty:
                    skipped += 1
                    print(f"[WARN] Missing label, skipping: {lbl_path}")
                    continue
                gts = np.zeros((0, 4), dtype=np.float32)
            im = cv2.imread(str(p))
            if im is None:
                skipped += 1
                continue
            h, w = im.shape[:2]
            if lbl_path.exists():
                gts = load_yolo_gt(lbl_path, w, h, target_class=0)
            preds = det.detect(im)
            slice_name = rel.parent.as_posix() if rel.parent != Path(".") else "all"
            records.append({"path": p, "rel": rel, "slice": slice_name, "gt": gts, "pred": preds})
    finally:
        det.close()

    if not records:
        raise SystemExit("No labeled images evaluated.")

    print(f"\nEvaluated {len(records)} images (skipped {skipped}) | torch loaded: {'torch' in sys.modules}")
    print(f"Operating point: conf={args.conf:.2f}, IoU={args.iou:.2f}\n")

    # Per-slice breakdown
    groups = defaultdict(list)
    for r in records:
        groups[r["slice"]].append(r)
    slice_order = sorted(groups.keys()) + ["ALL"]
    groups["ALL"] = records

    print("| Slice | Imgs | GTs | Recall | Prec | F1 | MeanIoU | FP/neg | mAP50 | mAP75 | mAP50-95 |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    summary_rows = []
    for name in slice_order:
        recs = groups[name]
        m = eval_at_conf(recs, args.conf, args.iou)
        n_gt = sum(len(r["gt"]) for r in recs)
        ap50 = compute_ap(recs, 0.50)
        ap75 = compute_ap(recs, 0.75)
        ap5095 = float(np.nanmean([compute_ap(recs, t) for t in np.arange(0.50, 0.96, 0.05)])) if n_gt > 0 else float("nan")
        print(
            f"| {name} | {len(recs)} | {n_gt} | {fmt(m['rec'], True)} | {fmt(m['prec'], True)} | "
            f"{fmt(m['f1'], True)} | {fmt(m['mean_iou'])} | {fmt(m['fp_per_neg'])} | "
            f"{fmt(ap50)} | {fmt(ap75)} | {fmt(ap5095)} |"
        )
        summary_rows.append([
            name, len(recs), n_gt, m["tp"], m["fp"], m["fn"],
            m["rec"], m["prec"], m["f1"], m["mean_iou"], m["fp_per_neg"],
            ap50, ap75, ap5095,
        ])

    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slice", "images", "gts", "tp", "fp", "fn", "recall", "precision", "f1", "mean_iou", "fp_per_neg", "map50", "map75", "map50_95"])
        w.writerows(summary_rows)

    # Confidence sweep on ALL
    print("\nConfidence sweep (ALL images):")
    print("| conf | TP | FP | FN | Recall | Prec | F1 | FP/neg |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    sweep_rows = []
    for c in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]:
        m = eval_at_conf(records, c, args.iou)
        print(
            f"| {c:.2f} | {m['tp']} | {m['fp']} | {m['fn']} | {fmt(m['rec'], True)} | "
            f"{fmt(m['prec'], True)} | {fmt(m['f1'], True)} | {fmt(m['fp_per_neg'])} |"
        )
        sweep_rows.append([c, m["tp"], m["fp"], m["fn"], m["rec"], m["prec"], m["f1"], m["fp_per_neg"]])

    with open(out_dir / "threshold_sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["conf", "tp", "fp", "fn", "recall", "precision", "f1", "fp_per_neg"])
        w.writerows(sweep_rows)

    saved = 0
    for r in records:
        dest = out_dir / "failures" / r["rel"]
        if save_failure_vis(r, args.conf, args.iou, dest):
            saved += 1
    print(f"\nSaved {saved} failure visualizations to {out_dir / 'failures'}")
    print(f"CSVs written to {out_dir / 'summary.csv'} and {out_dir / 'threshold_sweep.csv'}")


if __name__ == "__main__":
    main()
