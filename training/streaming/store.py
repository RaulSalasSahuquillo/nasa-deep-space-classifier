"""In-memory image store with de-duplication, quality gates and a fixed val split.

Every accepted image is stored as a 256x256 JPEG (~15-40 KB). 100k images take
roughly 1-3 GB of RAM and never touch the disk.

De-duplication (content based, CURATED groups only)
---------------------------------------------------
Press pictures are republished by many archives with other crops, stretches and resolutions, so
curated groups (nasa / esa / commons / press / apod / pj) are compared against each other.
Survey cutouts, catalogue renderings and spacecraft frames are unique objects/frames by construction
(their ids and ``split_key`` already prevent leakage), and content hashing is *harmful* for them: most
astronomical frames are a bright blob on a dark background, which any coarse hash maps to the same value.

A curated image is a duplicate of a stored one when the cosine similarity of their 32x32
mean-removed grayscale signatures is >= 0.96 and their 4x4 colour thumbnails agree (mean abs diff <= 25).
Measured on real press images: 0 of 68 visually different pairs flagged (the previous 64-bit "canonical"
dHash flagged 40 of them and the 16x16 signature 10; any dHash variant also confuses different globular
clusters), while resized / recompressed / gamma-shifted / brightened copies are caught 100% and 2%-cropped
ones ~90%. Flipped or rotated copies are not detected (rare in press archives, and precision matters more).
A duplicate is dropped, so a picture and its twin cannot end up on opposite sides of the split.
"""

from __future__ import annotations

import hashlib
import io
import random
import threading
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from . import CLASS_NAMES

STORE_SIZE = 256
Image.MAX_IMAGE_PIXELS = 400_000_000  # big press images are fine, we only downscale them

# Press/curated groups get the content-based near-duplicate check.
CURATED_GROUPS = ("nasa", "esa", "commons", "press", "apod", "pj")
# Mean-luminance ceiling per group. Astronomical frames are dark; charts/diagrams/landscapes are not.
# NASA/ESA are curated press images (bright Moon/Mars/infrared frames are legitimate), Commons is not.
BRIGHT_LIMIT = {"commons": 135.0, "nasa": 175.0, "esa": 175.0, "press": 175.0, "apod": 175.0, "pj": 175.0}
DUP_COS = 0.96
DUP_COLOUR = 25.0


def prepare(raw: bytes, max_mean: Optional[float] = None, want_dup_features: bool = False):
    """Decode raw bytes -> (payload, "ok") or (None, reason).

    payload = (jpeg256, dup_features) where dup_features is None or (sig32, colour48).
    """
    try:
        im = Image.open(io.BytesIO(raw))
        if im.format == "JPEG":
            im.draft("RGB", (STORE_SIZE * 2, STORE_SIZE * 2))  # fast DCT-domain downscale
        w, h = im.size
        if min(w, h) < 48 or max(w, h) / min(w, h) > 2.6:
            return None, "shape"
        if w * h > 120_000_000 and im.format != "JPEG":
            return None, "huge"  # giant lossless frame that would blow up RAM when decoded
        im = im.convert("RGB")
    except Exception:
        return None, "decode"
    thumb = np.asarray(im.resize((32, 32), Image.BILINEAR), dtype=np.float32)
    # Reject blank / near-constant frames (outside survey footprint, error placeholders).
    if thumb.std() < 3.0 or thumb.max() < 30:
        return None, "blank"
    if max_mean is not None and float(thumb.mean()) > max_mean:
        return None, "bright"
    feats = None
    if want_dup_features:
        gray = im.convert("L")
        v = np.asarray(gray.resize((32, 32), Image.BILINEAR), dtype=np.float32).flatten()
        v = v - v.mean()
        n = np.linalg.norm(v)
        sig = (v / n).astype(np.float32) if n > 1e-3 else np.zeros(1024, np.float32)
        col = np.asarray(im.resize((4, 4), Image.BILINEAR), dtype=np.float32).reshape(-1)
        feats = (sig, col)
    im = im.resize((STORE_SIZE, STORE_SIZE), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return (buf.getvalue(), feats), "ok"


class ImageStore:
    """Thread-safe store. Items are addressed by integer index."""

    def __init__(self, val_fraction: float = 0.05, seed: int = 0):
        self.lock = threading.Lock()
        self.val_fraction = val_fraction
        self.seed = seed
        self.only_val = False  # evaluation mode: sources skip downloading anything that is not held-out
        self.reject_hook = None  # debug: called as hook(kind, uid, new_jpeg, matched_index) for dup_img / conflict
        self.data: List[bytes] = []
        self.label: List[int] = []
        self.group: List[str] = []
        self.is_val: List[bool] = []
        self.by_cg: Dict[Tuple[int, str], List[int]] = defaultdict(list)  # train indices
        self.val_idx: List[int] = []
        self._uids = set()
        # content features of curated items only
        self._cap = 1024
        self._n_cur = 0
        self._cur_item = np.zeros(self._cap, dtype=np.int64)
        self._cur_sig = np.zeros((self._cap, 1024), dtype=np.float32)
        self._cur_col = np.zeros((self._cap, 48), dtype=np.float32)
        self.stats = defaultdict(int)  # status -> count
        self.counts = defaultdict(int)  # (class_idx, group) -> accepted (train+val)

    # ------------------------------------------------------------------ ingest
    def _is_val(self, key: str) -> bool:
        h = int(hashlib.md5(f"{self.seed}:{key}".encode()).hexdigest()[:8], 16)
        return (h % 10_000) < int(self.val_fraction * 10_000)

    def wants(self, uid: str, split_key: Optional[str] = None) -> bool:
        """True when the image should be downloaded at all (always, unless only_val is set).

        ``split_key`` groups images that must stay on the same side of the train/val split (every
        rendering of one catalogue object, consecutive frames of one spacecraft sequence...).
        It defaults to the unique id.
        """
        return (not self.only_val) or self._is_val(split_key or uid)

    def _find_duplicate(self, feats) -> Optional[int]:
        """Index of a stored curated item that is a near-duplicate of the candidate, else None."""
        if not self._n_cur:
            return None
        sig, col = feats
        n = self._n_cur
        cand = np.nonzero(self._cur_sig[:n] @ sig >= DUP_COS)[0]
        if cand.size:
            cd = np.abs(self._cur_col[cand] - col[None, :]).mean(1)
            ok = cd <= DUP_COLOUR
            if ok.any():
                return int(self._cur_item[cand[int(np.argmax(ok))]])
        return None

    def add_raw(self, cls: int, group: str, uid: str, raw: bytes, split_key: Optional[str] = None) -> str:
        """Prepare + insert. Returns a status (ok / dup_uid / dup_img / conflict / bad)."""
        with self.lock:
            if uid in self._uids:
                self.stats["dup_uid"] += 1
                return "dup_uid"
        curated = group in CURATED_GROUPS
        prep, why = prepare(raw, BRIGHT_LIMIT.get(group), want_dup_features=curated)
        if prep is None:
            with self.lock:
                self.stats["bad"] += 1
                self.stats[f"bad_{why}_{CLASS_NAMES[cls]}"] += 1
            return "bad"
        jpeg, feats = prep
        with self.lock:
            if uid in self._uids:
                self.stats["dup_uid"] += 1
                return "dup_uid"
            self._uids.add(uid)
            if feats is not None and float(feats[0] @ feats[0]) > 0.5:
                hit = self._find_duplicate(feats)
                if hit is not None:
                    key = "dup_img" if self.label[hit] == cls else "conflict"
                    self.stats[key] += 1
                    if self.reject_hook is not None:
                        self.reject_hook(key, uid, jpeg, hit)
                    return key
            idx = len(self.data)
            self.data.append(jpeg)
            self.label.append(cls)
            self.group.append(group)
            if feats is not None and float(feats[0] @ feats[0]) > 0.5:
                if self._n_cur == self._cap:
                    self._cap *= 2
                    self._cur_item = np.concatenate([self._cur_item, np.zeros_like(self._cur_item)])
                    self._cur_sig = np.concatenate([self._cur_sig, np.zeros_like(self._cur_sig)])
                    self._cur_col = np.concatenate([self._cur_col, np.zeros_like(self._cur_col)])
                k = self._n_cur
                self._cur_item[k], self._cur_sig[k], self._cur_col[k] = idx, feats[0], feats[1]
                self._n_cur += 1
            val = self._is_val(split_key or uid)
            self.is_val.append(val)
            if val:
                self.val_idx.append(idx)
            else:
                self.by_cg[(cls, group)].append(idx)
            self.counts[(cls, group)] += 1
            self.stats["ok"] += 1
            return "ok"

    # queries
    def class_totals(self) -> Dict[str, int]:
        with self.lock:
            out = {n: 0 for n in CLASS_NAMES}
            for (c, _g), n in self.counts.items():
                out[CLASS_NAMES[c]] += n
            return out

    def train_counts(self) -> Dict[int, int]:
        with self.lock:
            out: Dict[int, int] = defaultdict(int)
            for (c, _g), idxs in self.by_cg.items():
                out[c] += len(idxs)
            return dict(out)

    def sample_batch(self, n: int, group_weights: Dict[str, float], rng: random.Random) -> Tuple[List[bytes], List[int]]:
        """Class-balanced, group-weighted sampling with replacement from the *current* train pool."""
        with self.lock:
            per_class: Dict[int, List[Tuple[str, List[int]]]] = defaultdict(list)
            for (c, g), idxs in self.by_cg.items():
                if idxs:
                    per_class[c].append((g, idxs))
            classes = sorted(per_class)
            if not classes:
                return [], []
            out_b, out_y = [], []
            for _ in range(n):
                c = rng.choice(classes)
                groups = per_class[c]
                # sqrt(size) keeps tiny curated groups represented without memorising them
                w = [group_weights.get(g, 1.0) * (len(ix) ** 0.5) for g, ix in groups]
                g, idxs = rng.choices(groups, weights=w, k=1)[0]
                i = idxs[rng.randrange(len(idxs))]
                out_b.append(self.data[i])
                out_y.append(c)
            return out_b, out_y

    def val_items(self) -> List[Tuple[bytes, int, str]]:
        with self.lock:
            return [(self.data[i], self.label[i], self.group[i]) for i in self.val_idx]

    def memory_mb(self) -> float:
        with self.lock:
            return sum(len(b) for b in self.data) / 1e6
