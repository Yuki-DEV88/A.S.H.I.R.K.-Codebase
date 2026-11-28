# A.S.H.I.R.K. OpenCV pipeline (runs on your laptop)
#   full image -> quality check -> find white blood cells (WBC) -> crop each -> (optional) classify
#
# Setup (once):  pip install opencv-python numpy      (torch + torchvision only if you use --model)
#
# Examples (run in the folder that holds this file):
#   python cell_pipeline.py --bccd "BCCD_Dataset-master/BCCD" --split test --save 20
#   python cell_pipeline.py --bccd "BCCD_Dataset-master/BCCD" --split test --model ashirk_resnet18_best.pth
#   python cell_pipeline.py --image "BCCD_Dataset-master/example.jpg" --debug
#
# IMPORTANT HONESTY NOTES
#  * BCCD has no normal/abnormal labels. It is used ONLY to test cell DETECTION.
#  * If you classify BCCD crops, the model (trained on C-NMC) is facing different images. Treat that
#    as a pipeline demonstration, not as accuracy.
#  * The detection settings below are starting values. Tune them using the saved debug masks.

import argparse, csv, glob, os, sys
import xml.etree.ElementTree as ET
import cv2
import numpy as np

# ---------------- SETTINGS (tune on your own images) ----------------
BLUR_MIN = 5.0                      # sharpness (Laplacian variance) below this = "blurry". A guess: print the sharpness of
                                     # a few good and a few blurry images, then set this between them.
BRIGHT_MIN, BRIGHT_MAX = 60, 235     # mean gray level outside this range = too dark / too bright
METHOD = "hsv"                     # "green" (two-step Otsu on the green channel) or "hsv"
HSV_LO = (115, 50, 0)                # purple nuclei in OpenCV HSV (hue 0-179). Starting guess.
HSV_HI = (160, 255, 220)
MIN_AREA = 3500                       # pixels: smaller blobs (platelets, debris) are ignored
MAX_AREA = 40000                     # pixels: bigger blobs (clumps) are ignored
CLOSE_KERNEL = 15                # merges lobed nuclei into one blob
PAD = 0.20                         # box padding so the crop includes the cytoplasm
CROP_SIZE = 224                      # model input size
THRESHOLD = 0.50                     # abnormal if probability >= this
# --------------------------------------------------------------------


def quality(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var()), float(gray.mean())


def nuclei_mask(img):
    if METHOD == "hsv":
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(HSV_LO), np.array(HSV_HI))
    else:
        g = cv2.GaussianBlur(img[:, :, 1], (5, 5), 0)
        t1, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark = g[g < t1]
        if dark.size < 100:
            return np.zeros(g.shape, np.uint8)
        t2, _ = cv2.threshold(dark.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = ((g < t2).astype(np.uint8)) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_KERNEL, CLOSE_KERNEL)))
    return mask


def detect_wbc(img):
    mask = nuclei_mask(img)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    H, W = img.shape[:2]
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < MIN_AREA or area > MAX_AREA:
            continue
        px, py = int(w * PAD), int(h * PAD)
        boxes.append((max(0, x - px), max(0, y - py), min(W, x + w + px), min(H, y + h + py)))
    return boxes, mask


def crop_square(img, box):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    s = max(x1 - x0, y1 - y0) // 2
    H, W = img.shape[:2]
    xa, xb, ya, yb = max(0, cx - s), min(W, cx + s), max(0, cy - s), min(H, cy + s)
    return cv2.resize(img[ya:yb, xa:xb], (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)


class Classifier:
    """Loads the saved ResNet18 and returns the abnormal probability for each crop."""
    def __init__(self, model_path, threshold=THRESHOLD):
        import torch, torch.nn as nn
        from torchvision import models
        ckpt = torch.load(model_path, map_location="cpu")
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 2)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        self.torch, self.model, self.threshold = torch, m, threshold
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)

    def predict(self, crops_bgr):
        if not crops_bgr:
            return []
        arr = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops_bgr]).astype(np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        x = self.torch.from_numpy(arr.transpose(0, 3, 1, 2).copy())
        with self.torch.no_grad():
            p = self.torch.softmax(self.model(x), 1)[:, 1].numpy()
        return p.tolist()


def process_image(img, clf=None, single=False):
    """single=True: the image is ONE cell (like the C-NMC crops), so skip detection and classify it whole."""
    sharp, bright = quality(img)
    result = {"sharpness": sharp, "brightness": bright,
              "blurry": (not single) and sharp < BLUR_MIN,
              "bad_light": (not single) and not (BRIGHT_MIN <= bright <= BRIGHT_MAX),
              "cells": []}
    boxes = [(0, 0, img.shape[1], img.shape[0])] if single else detect_wbc(img)[0]
    crops = [crop_square(img, b) for b in boxes]
    probs = clf.predict(crops) if clf else [None] * len(boxes)
    for b, p in zip(boxes, probs):
        label = None if p is None else ("ABNORMAL" if p >= clf.threshold else "NORMAL")
        result["cells"].append({"box": b, "prob": p, "label": label})
    return result, crops


def summarize(result):
    """Turns per-cell results into one status for the LCD. The 50 percent rule is a demo choice, not a validated one."""
    cells = result["cells"]
    if result["blurry"]:
        return "BLURRY", 0, 0
    if not cells:
        return "NOCELLS", 0, 0
    flagged = sum(1 for c in cells if c["label"] == "ABNORMAL")
    return ("ABNORMAL" if flagged / len(cells) >= 0.5 else "NORMAL"), flagged, len(cells)


def annotate(img, result):
    out = img.copy()
    for c in result["cells"]:
        x0, y0, x1, y1 = c["box"]
        color = (0, 0, 255) if c["label"] == "ABNORMAL" else (0, 180, 0) if c["label"] == "NORMAL" else (255, 120, 0)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 2)
        if c["prob"] is not None:
            cv2.putText(out, f'{c["label"][:3]} {c["prob"]:.2f}', (x0, max(15, y0 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    cv2.putText(out, f'sharp {result["sharpness"]:.0f}  bright {result["brightness"]:.0f}  cells {len(result["cells"])}',
                (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1, cv2.LINE_AA)
    return out


# ---------------- evaluation against BCCD annotations ----------------
def load_gt(xml_path, cls="WBC"):
    boxes = []
    for obj in ET.parse(xml_path).getroot().findall("object"):
        if obj.findtext("name") == cls:
            bb = obj.find("bndbox")
            boxes.append(tuple(int(float(bb.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax")))
    return boxes


def iou(a, b):
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(det, gt, thr):
    used, tp = set(), 0
    for d in det:
        best, bj = 0.0, -1
        for j, g in enumerate(gt):
            if j in used:
                continue
            v = iou(d, g)
            if v > best:
                best, bj = v, j
        if best >= thr:
            tp += 1
            used.add(bj)
    return tp, len(det) - tp, len(gt) - tp      # TP, FP, FN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bccd", help='path to the BCCD folder, e.g. "BCCD_Dataset-master/BCCD"')
    ap.add_argument("--split", default="test", help="train, val, trainval or test")
    ap.add_argument("--image", help="process one image instead of a BCCD split")
    ap.add_argument("--model", help="saved model (.pth). Omit to run detection only.")
    ap.add_argument("--single", action="store_true", help="treat each image as one single-cell crop")
    ap.add_argument("--max", type=int, default=0, help="limit the number of images (0 = all)")
    ap.add_argument("--save", type=int, default=20, help="how many annotated images to save")
    ap.add_argument("--out", default="out_pipeline")
    ap.add_argument("--debug", action="store_true", help="also save the nuclei mask (use it to tune settings)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    clf = Classifier(args.model) if args.model else None

    if args.image:
        img = cv2.imread(args.image)
        assert img is not None, f"Could not read {args.image}"
        result, _ = process_image(img, clf, args.single)
        name = os.path.splitext(os.path.basename(args.image))[0]
        cv2.imwrite(os.path.join(args.out, name + "_annotated.jpg"), annotate(img, result))
        if args.debug:
            cv2.imwrite(os.path.join(args.out, name + "_mask.png"), nuclei_mask(img))
        print(f"cells found: {len(result['cells'])} | sharpness {result['sharpness']:.0f} | brightness {result['brightness']:.0f}")
        for c in result["cells"]:
            print(c)
        print("Saved to", args.out)
        return

    assert args.bccd, "Give --bccd or --image"
    list_file = os.path.join(args.bccd, "ImageSets", "Main", args.split + ".txt")
    names = [l.strip() for l in open(list_file) if l.strip()]
    if args.max:
        names = names[:args.max]
    tot = {0.3: [0, 0, 0], 0.5: [0, 0, 0]}
    rows, saved = [], 0
    for name in names:
        img = cv2.imread(os.path.join(args.bccd, "JPEGImages", name + ".jpg"))
        if img is None:
            continue
        result, _ = process_image(img, clf)
        det = [c["box"] for c in result["cells"]]
        gt = load_gt(os.path.join(args.bccd, "Annotations", name + ".xml"))
        for thr in tot:
            tp, fp, fn = match(det, gt, thr)
            tot[thr][0] += tp; tot[thr][1] += fp; tot[thr][2] += fn
        for c in result["cells"]:
            rows.append([name, *c["box"], "" if c["prob"] is None else f'{c["prob"]:.3f}', c["label"] or ""])
        if saved < args.save:
            cv2.imwrite(os.path.join(args.out, name + "_annotated.jpg"), annotate(img, result))
            if args.debug:
                cv2.imwrite(os.path.join(args.out, name + "_mask.png"), nuclei_mask(img))
            saved += 1

    with open(os.path.join(args.out, "detections.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "x0", "y0", "x1", "y1", "abnormal_prob", "label"])
        w.writerows(rows)

    print(f"\nWBC detection on {len(names)} images of split '{args.split}':")
    for thr, (tp, fp, fn) in tot.items():
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        print(f"  IoU >= {thr}: TP {tp} | FP {fp} | FN {fn} | precision {prec:.2f} | recall {rec:.2f}")
    print("Annotated images and detections.csv saved to", args.out)
    if clf:
        print("Reminder: classification of BCCD crops is a pipeline demonstration, not an accuracy result.")


if __name__ == "__main__":
    main()