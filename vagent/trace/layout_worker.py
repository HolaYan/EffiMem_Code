"""TRACE layout prior, detection side (2026-10-30). STANDALONE: runs in .venv-omni (ultralytics + OpenCV), not in
the harness environment, and imports nothing from vagent. Protocol: one JSON object per stdin line
{"path": <image>}, one JSON object per stdout line {"path", "w", "h", "boxes": [[x1, y1, x2, y2, E], ...]} in the
image's own pixel coordinates (or {"path", "error"}).

Following TRACE (arXiv:2609.10297, Sec. 3.2 and App. A.2):
  detector   OmniParser-v2 icon_detect (YOLO), confidence 0.05, NMS IoU 0.1, longer edge resized to 768 px
  energy     E_b = H_b + C_b + G_b + R_b, each in [0, 1]
    H_b  texture entropy: base-2 entropy of a 256-bin Sobel-magnitude histogram of the 32x32 grayscale crop / 8, clipped
    C_b  boundary contrast: ascending rank (over the image's boxes, scaled to [0, 1]) of the euclidean distance between
         the mean CIELAB colours of the 3-px inner and outer boundary rings
    G_b  containment: 1 / (1 + number of strictly smaller boxes inside b)
    R_b  resonance: max(row peers, column peers), peers = other boxes whose centre lies within half the median box
         height (rows) / width (columns); min-max normalised over the image
The scatter onto the token grid and the prior strength happen in the harness (vagent/trace/select.py).

  .venv-omni/bin/python -I vagent/trace/layout_worker.py <icon_detect/model.pt>
"""
import json
import sys

import cv2
import numpy as np


def _entropy_term(gray: np.ndarray, box) -> float:
    x1, y1, x2, y2 = box
    crop = gray[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    crop = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    hist, _ = np.histogram(mag, bins=256, range=(0.0, float(mag.max()) + 1e-6))
    p = hist[hist > 0] / hist.sum()
    return float(min(1.0, max(0.0, -(p * np.log2(p)).sum() / 8.0)))


def _ring_contrast(lab: np.ndarray, box, w: int, h: int, r: int = 3) -> float:
    x1, y1, x2, y2 = box
    mask_in = np.zeros((h, w), bool)
    mask_out = np.zeros((h, w), bool)
    mask_in[y1:y2, x1:x2] = True
    if x2 - x1 > 2 * r and y2 - y1 > 2 * r:
        mask_in[y1 + r:y2 - r, x1 + r:x2 - r] = False
    ox1, oy1, ox2, oy2 = max(0, x1 - r), max(0, y1 - r), min(w, x2 + r), min(h, y2 + r)
    mask_out[oy1:oy2, ox1:ox2] = True
    mask_out[y1:y2, x1:x2] = False
    if not mask_in.any() or not mask_out.any():
        return 0.0
    return float(np.linalg.norm(lab[mask_in].mean(0) - lab[mask_out].mean(0)))


def energies(img_bgr: np.ndarray, boxes: list) -> list:
    h, w = img_bgr.shape[:2]
    if not boxes:
        return []
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0          # OpenCV 8-bit LAB -> CIELAB scale
    lab[..., 1:] -= 128.0
    n = len(boxes)
    H = [_entropy_term(gray, b) for b in boxes]
    craw = np.array([_ring_contrast(lab, b, w, h) for b in boxes])
    order = craw.argsort(kind="stable")
    C = np.empty(n)
    C[order] = np.arange(n) / max(1, n - 1) if n > 1 else 1.0
    area = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
    G = []
    for i, b in enumerate(boxes):
        nb = sum(1 for j, o in enumerate(boxes) if j != i and area[j] < area[i]
                 and o[0] >= b[0] and o[1] >= b[1] and o[2] <= b[2] and o[3] <= b[3])
        G.append(1.0 / (1.0 + nb))
    cx = np.array([(b[0] + b[2]) / 2 for b in boxes])
    cy = np.array([(b[1] + b[3]) / 2 for b in boxes])
    mh = np.median([b[3] - b[1] for b in boxes]) / 2.0
    mw = np.median([b[2] - b[0] for b in boxes]) / 2.0
    rraw = np.array([max(int((np.abs(cy - cy[i]) <= mh).sum()) - 1, int((np.abs(cx - cx[i]) <= mw).sum()) - 1)
                     for i in range(n)], dtype=float)
    R = (rraw - rraw.min()) / (rraw.max() - rraw.min()) if rraw.max() > rraw.min() else np.zeros(n)
    return [float(H[i] + C[i] + G[i] + R[i]) for i in range(n)]


def main():
    from ultralytics import YOLO
    model = YOLO(sys.argv[1])
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        path = None
        try:
            path = json.loads(line)["path"]
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("unreadable image")
            h, w = img.shape[:2]
            res = model.predict(img, imgsz=768, conf=0.05, iou=0.1, verbose=False, device="cpu")[0]
            xyxy = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
            boxes = []
            for x1, y1, x2, y2 in xyxy.tolist():
                b = [max(0, int(round(x1))), max(0, int(round(y1))), min(w, int(round(x2))), min(h, int(round(y2)))]
                if b[2] > b[0] and b[3] > b[1]:
                    boxes.append(b)
            E = energies(img, boxes)
            out = {"path": path, "w": w, "h": h, "boxes": [b + [e] for b, e in zip(boxes, E)]}
        except Exception as e:  # report, keep serving
            out = {"path": path, "error": repr(e)[:300]}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
