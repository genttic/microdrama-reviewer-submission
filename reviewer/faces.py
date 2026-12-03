"""Face detection (SCRFD), identity embeddings (ArcFace) and age/gender, run directly with ONNX Runtime.

Used to (1) group faces into characters across the episode, (2) find appearances of a character that do not
match the rest (face drift between generated shots), and (3) measure framing (face size, position, facing).
"""
import cv2
import numpy as np
import onnxruntime as ort

from .config import MODELS_DIR
from .gpu import ort_providers

ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def _nms(dets, thresh):
    x1, y1, x2, y2, s = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = s.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


class FaceAnalyzer:
    def __init__(self):
        prov = ort_providers()
        d = MODELS_DIR / "buffalo_l"
        so = ort.SessionOptions()
        so.log_severity_level = 3  # silence shape warnings from the fixed-batch ArcFace export
        self.det = ort.InferenceSession(str(d / "det_10g.onnx"), so, providers=prov)
        self.rec = ort.InferenceSession(str(d / "w600k_r50.onnx"), so, providers=prov)
        self.ga = ort.InferenceSession(str(d / "genderage.onnx"), so, providers=prov)
        self.det_in = self.det.get_inputs()[0].name
        self.det_out = [o.name for o in self.det.get_outputs()]
        self._centers = {}

    # ---- detection -------------------------------------------------------------------------------------------
    def detect(self, img, thresh=0.5, size=640):
        h0, w0 = img.shape[:2]
        if h0 / w0 > 1.0:
            nh, nw = size, int(size * w0 / h0)
        else:
            nw, nh = size, int(size * h0 / w0)
        scale = nh / h0
        canvas = np.zeros((size, size, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128, (size, size), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.det.run(self.det_out, {self.det_in: blob})
        scores_l, boxes_l, kps_l = [], [], []
        for i, stride in enumerate((8, 16, 32)):
            sc, bb, kp = outs[i], outs[i + 3] * stride, outs[i + 6] * stride
            if sc.ndim == 3:
                sc, bb, kp = sc[0], bb[0], kp[0]
            fh, fw = size // stride, size // stride
            key = (fh, fw, stride)
            if key not in self._centers:
                c = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32)
                c = (c * stride).reshape(-1, 2)
                self._centers[key] = np.stack([c, c], axis=1).reshape(-1, 2)
            ctr = self._centers[key]
            pos = np.where(sc[:, 0] >= thresh)[0]
            if not len(pos):
                continue
            boxes = np.stack([ctr[:, 0] - bb[:, 0], ctr[:, 1] - bb[:, 1], ctr[:, 0] + bb[:, 2], ctr[:, 1] + bb[:, 3]], -1)
            kps = np.stack([ctr[:, i % 2] + kp[:, i] for i in range(10)], -1).reshape(-1, 5, 2)
            scores_l.append(sc[pos, 0]); boxes_l.append(boxes[pos]); kps_l.append(kps[pos])
        if not scores_l:
            return np.zeros((0, 5)), np.zeros((0, 5, 2))
        scores = np.concatenate(scores_l); boxes = np.concatenate(boxes_l) / scale; kps = np.concatenate(kps_l) / scale
        dets = np.hstack([boxes, scores[:, None]]).astype(np.float32)
        keep = _nms(dets, 0.4)
        return dets[keep], kps[keep]

    # ---- identity / attributes -------------------------------------------------------------------------------
    def embed(self, img, kps_list):
        if not len(kps_list):
            return np.zeros((0, 512), np.float32), []
        aligned = []
        for kps in kps_list:
            M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), ARCFACE_DST, method=cv2.LMEDS)
            aligned.append(cv2.warpAffine(img, M, (112, 112), borderValue=0.0))
        blob = cv2.dnn.blobFromImages(aligned, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        emb = self.rec.run(None, {self.rec.get_inputs()[0].name: blob})[0]
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
        return emb.astype(np.float32), aligned

    def age_gender(self, img, box):
        x1, y1, x2, y2 = box[:4]
        w, h = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        s = 96 / (max(w, h) * 1.5)
        M = np.array([[s, 0, 48 - cx * s], [0, s, 48 - cy * s]], np.float32)
        crop = cv2.warpAffine(img, M, (96, 96), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(crop, 1.0, (96, 96), (0, 0, 0), swapRB=True)
        out = self.ga.run(None, {self.ga.get_inputs()[0].name: blob})[0][0]
        return ("F" if out[0] > out[1] else "M"), float(out[2] * 100)


def facing(kps):
    """Rough yaw from landmarks: 0 = frontal, 1 = full profile."""
    le, re, nose = kps[0], kps[1], kps[2]
    eye_w = np.linalg.norm(re - le) + 1e-6
    mid = (le + re) / 2
    return float(min(1.0, abs(nose[0] - mid[0]) / eye_w * 2))


def cluster_identities(emb, thresh=0.55):
    """Average-linkage agglomerative clustering on cosine distance. Returns label per face."""
    n = len(emb)
    if n == 0:
        return np.zeros(0, int)
    if n == 1:
        return np.zeros(1, int)
    from sklearn.cluster import AgglomerativeClustering
    cl = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=thresh)
    return cl.fit_predict(emb)
