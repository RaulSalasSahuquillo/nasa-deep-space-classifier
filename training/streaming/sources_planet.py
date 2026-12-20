"""Planet-class image sources (solar-system bodies and moons), streamed straight into the ImageStore.

Groups (class "planet")
-----------------------
pj       NASA Photojournal. Metadata: science.nasa.gov WordPress REST API (robots: Allow /), labelled with
         the Photojournal *target* taxonomy. Pixels: images-assets.nasa.gov/image/PIAxxxxx/PIAxxxxx~thumb.jpg
         (assets.science.nasa.gov is robots-disallowed and is never touched). uid = ``nasa:PIAxxxxx`` so
         the store's uid check removes exact overlap with NASASource, and the uid is checked *before* the
         download as well.
voyager  Voyager 1/2 ISS (PDS Rings Node): INDEX.TAB -> BROWSE/*_CLEANED.JPG, 800x800 grayscale.
cassini  Cassini ISS (PDS Imaging Node bulk index files): extras/full PNG 1024 grayscale. A geometric
         pre-filter on the index (apparent size of the target body in the frame) removes ring close-ups,
         tiny moonlet specks and frames that are only a patch of cloud before anything is downloaded.
juno     JunoCam public gallery (HTML scrape) - processed colour images, almost all Jupiter.
treks    Solar System Treks WMTS tiles (Moon / Mars / Mercury global mosaics) - procedural surface crops.

Voyager and Cassini are grayscale on purpose; nothing is colourised.

Known limit (measured): the store's dHash near-duplicate check (Hamming <= 6, canonical over the 8 flips/rotations) treats most
"bright disc on a black sky" frames as duplicates of each other, even exact-hash collisions are ~16 % for Cassini. Voyager and
Cassini therefore yield only a few hundred unique images each whatever the quota, and a source stops by itself
(``saturated``) when fewer than 6 of its last 300 downloads were accepted, instead of walking its whole archive.

Every group respects, per body, a share cap (30 % of the group quota, and 30 % of what has been accepted so
far once at least MIN_BODY_DYN images of that body exist). Exceptions, because the group has no choice:
juno (Jupiter only, no per-body cap) and treks (3 bodies, cap 34 %).

Train/validation leakage: every item gets a ``split_key`` that groups near-identical neighbours (consecutive
spacecraft frames, 20 consecutive PIA ids, a 4x4 block of map tiles ...). ``store.wants(uid, split_key)`` is
called before every download so that evaluation mode (``store.only_val``) fetches only held-out items.

Politeness: User-Agent from ``sources.USER_AGENT``; <= 4 concurrent requests to pds-rings.seti.org,
planetarydata.jpl.nasa.gov, missionjuno.swri.edu (+ its CDN) and the science.nasa.gov API; <= 8 to
images-assets.nasa.gov and trek.nasa.gov; http_get retries with exponential backoff and honours Retry-After.
OPUS and assets.science.nasa.gov are not used.
"""

from __future__ import annotations

import collections
import csv
import html
import io
import math
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

from .sources import Source, USER_AGENT, _bounded_pool, _submit, http_get  # noqa: F401  (USER_AGENT re-exported)
from .store import ImageStore

MIN_BODY_DYN = 10  # the dynamic "30 % of what is accepted so far" cap only applies once a body has this many


def _is_rainbow(im: Image.Image) -> bool:
    """False-colour maps (rainbow elevation / composition colour bars) and psychedelic art: a large share of strongly
    saturated pixels spread over at least 4 of the 6 hue sectors. Natural planet colours stay in 1-3 sectors."""
    hsv = np.asarray(im.convert("RGB").resize((96, 96)).convert("HSV"))
    m = (hsv[..., 1] > 110) & (hsv[..., 2] > 90)
    if m.mean() < 0.25:
        return False
    hist = np.bincount((hsv[..., 0][m] // 43).astype(int).clip(0, 5), minlength=6) / m.sum()
    return int((hist > 0.08).sum()) >= 4


def planet_photo_reject(im: Image.Image, min_std=10.0, min_mean=8.0, max_mean=228.0, max_white=0.45,
                        max_dark=0.985, min_ent=2.3, rainbow=False, min_lit=0.0, lit_level=40, min_hp=0.0,
                        banding=False) -> Optional[str]:
    """Cheap pixel check on the in-RAM image. Returns None when the frame looks like a usable planetary
    photograph, else the reason: flat (no contrast / blank), dark, bright (washed out), white (chart or
    white background), empty (almost all black, or less than ``min_lit`` of the pixels above ``lit_level``: a speck or
    nothing in the frame; "lit" means brighter than the background median + 35), lowent (few grey levels),
    rainbow (false-colour map / psychedelic art; only checked when ``rainbow=True``), smooth (high-pass std below ``min_hp``:
    a featureless grey / glare frame, possibly with a dot), gaps / stripes (data-dropout frames: pure-black bars across a
    grey image, or row-noise garbage; only checked when ``banding=True``)."""
    g = np.asarray(im.convert("L").resize((128, 128)), dtype=np.float32)
    mean, std = float(g.mean()), float(g.std())
    mean_med = float(np.median(g))  # background level (a vignetted grey sky is not "lit")
    if std < min_std:
        return "flat"
    if mean < min_mean:
        return "dark"
    if mean > max_mean:
        return "bright"
    if float((g > 240).mean()) > max_white:
        return "white"
    if float((g < 12).mean()) > max_dark or float((g > max(lit_level, mean_med + 35.0)).mean()) < min_lit:
        return "empty"
    h = np.bincount((g // 4).astype(int).ravel(), minlength=64).astype(np.float64)
    p = h[h > 0] / h.sum()
    if float(-(p * np.log2(p)).sum()) < min_ent:
        return "lowent"
    if min_hp > 0.0:
        lo = Image.fromarray(g.astype(np.uint8)).filter(ImageFilter.GaussianBlur(6))
        if float((g - np.asarray(lo, dtype=np.float32)).std()) < min_hp:
            return "smooth"
    if banding:
        zero_rows = g.max(1) < 4
        if zero_rows.mean() >= 0.10 and not zero_rows.all() and float(np.percentile(g[~zero_rows], 10)) > 8.0:
            return "gaps"
        if float(np.abs(np.diff(g, axis=0)).mean() / (np.abs(np.diff(g, axis=1)).mean() + 0.5)) > 1.5:
            return "stripes"
    if rainbow and _is_rainbow(im):
        return "rainbow"
    return None


def keep_planet_photo(im: Image.Image, **kw) -> bool:
    """True when the frame is not blank / white / flat / starfield-like (see planet_photo_reject)."""
    return planet_photo_reject(im, **kw) is None


def _interleave(cands: List["Cand"], rng: random.Random) -> List["Cand"]:
    """Shuffle each body's candidates and emit them round-robin over the bodies (small bodies first drain)."""
    by: Dict[str, List[Cand]] = collections.defaultdict(list)
    for c in cands:
        by[c.body].append(c)
    lists = [by[k] for k in sorted(by)]
    for l in lists:
        rng.shuffle(l)
    out: List[Cand] = []
    depth = 0
    while lists:
        nxt = []
        for l in lists:
            if depth < len(l):
                out.append(l[depth])
                if depth + 1 < len(l):
                    nxt.append(l)
        lists = nxt
        depth += 1
    return out


class Cand(NamedTuple):
    uid: str
    split_key: str
    url: str
    body: str
    title: str = ""


# base class
class _PlanetSource(Source):
    """Common machinery: body caps, accounting, wants() / dup pre-check / download / pixel filter / add_raw."""

    def __init__(self, name: str, group: str, quota: int, body_frac: Optional[float] = 0.30, pix: Optional[dict] = None,
                 min_bytes: int = 800, stall_window: int = 300, stall_min: int = 6):
        super().__init__(name, "planet", group, quota)
        self.body_frac = body_frac
        self.body_cap = None if body_frac is None else max(1, math.ceil(body_frac * quota))
        self.pix = pix or {}
        self.min_bytes = min_bytes
        self._lk = threading.Lock()
        self.by_body: collections.Counter = collections.Counter()  # accepted per body
        self.tried_body: collections.Counter = collections.Counter()  # downloads attempted per body
        self.inflight: collections.Counter = collections.Counter()
        self.drops: collections.Counter = collections.Counter()  # reason -> count
        self.skipped_not_val = 0  # items not downloaded because store.only_val is set and they are not held out
        self.net: Dict[str, List[float]] = collections.defaultdict(lambda: [0, 0, 0.0, None, None])  # kind -> n, bytes, busy s, t0, t1
        self.meta: Dict[str, Tuple[str, str]] = {}  # uid -> (body, title) for accepted items (audit)
        self.unit_failures = 0
        self.rng = random.Random(name)
        # Saturation: the store's perceptual-hash de-duplication (dHash, Hamming <= 6) collapses frames that are a bright disc
        # on black, so a source can keep downloading and get (almost) nothing new. When fewer than ``stall_min`` of the last
        # ``stall_window`` downloads were accepted the source stops by itself (``saturated``) instead of walking its whole archive.
        self._recent: collections.deque = collections.deque(maxlen=stall_window)
        self.stall_min = stall_min
        self.saturated = False
        self.keep_rejects = False  # audit helper: keep a few in-RAM thumbnails of pixel-filter rejects
        self.rejects: Dict[str, list] = collections.defaultdict(list)

    def full(self, store: ImageStore) -> bool:
        return self.saturated or super().full(store)

    def _record(self, ok: bool):
        with self._lk:
            self._recent.append(1 if ok else 0)
            if len(self._recent) == self._recent.maxlen and sum(self._recent) < self.stall_min:
                self.saturated = True

    # ---- accounting
    def _note_net(self, kind: str, nbytes: int, t0: float, t1: float):
        with self._lk:
            s = self.net[kind]
            s[0] += 1
            s[1] += nbytes
            s[2] += t1 - t0
            s[3] = t0 if s[3] is None else min(s[3], t0)
            s[4] = t1 if s[4] is None else max(s[4], t1)

    def _get(self, url: str, kind: str = "img", timeout: float = 40, tries: int = 3):
        t0 = time.time()
        r = http_get(url, timeout=timeout, tries=tries)
        self._note_net(kind, len(r.content) if r is not None else 0, t0, time.time())
        return r

    def net_summary(self) -> Dict[str, dict]:
        out = {}
        with self._lk:
            for k, (n, b, busy, t0, t1) in self.net.items():
                wall = max(1e-6, (t1 or 0) - (t0 or 0))
                out[k] = dict(requests=int(n), MB=round(b / 1e6, 1), wall_s=round(wall, 1),
                              req_per_s=round(n / wall, 2) if n > 1 else None, avg_latency_s=round(busy / max(1, n), 2))
        return out

    # body caps
    def _reserve(self, store: ImageStore, body: str) -> Optional[str]:
        """Returns None when the download may proceed (slot reserved), else "abs" / "dyn" (the cap that blocked)."""
        total = self.accepted(store)
        with self._lk:
            if self.body_frac is not None:
                n = self.by_body[body] + self.inflight[body]
                if n >= self.body_cap:
                    return "abs"
                if n >= MIN_BODY_DYN and n >= self.body_frac * (total + sum(self.inflight.values()) + 1):
                    return "dyn"
            self.inflight[body] += 1
            return None

    def _release(self, body: str):
        with self._lk:
            self.inflight[body] -= 1

    # one item
    def _process(self, store: ImageStore, stop: threading.Event, c: Cand) -> str:
        """Returns ok | drop | skip | deferred | stop. Never raises for network / decode problems."""
        if stop.is_set() or self.full(store):
            return "stop"
        if not store.wants(c.uid, c.split_key):
            with self._lk:
                self.skipped_not_val += 1
            return "skip"
        try:  # already stored (e.g. nasa:PIA... added by NASASource): do not even download
            with store.lock:
                if c.uid in store._uids:
                    dup = True
                else:
                    dup = False
        except AttributeError:  # pragma: no cover
            dup = False
        if dup:
            with self._lk:
                self.drops["dup_uid_precheck"] += 1
            return "skip"
        why = self._reserve(store, c.body)
        if why is not None:
            return "deferred" if why == "dyn" else "capped"
        try:
            self.attempted += 1
            with self._lk:
                self.tried_body[c.body] += 1
            r = self._get(c.url, "img")
            if r is None or len(r.content) < self.min_bytes:
                with self._lk:
                    self.drops["http_fail"] += 1
                return "drop"  # network trouble says nothing about saturation: not recorded
            raw = r.content
            try:
                im = Image.open(io.BytesIO(raw))
                if im.format == "JPEG":
                    im.draft("RGB", (256, 256))
                bad = planet_photo_reject(im, **self.pix)
            except Exception:  # noqa: BLE001
                bad = "decode"
            if bad is not None:
                self._record(False)
                with self._lk:
                    self.drops[f"pix_{bad}"] += 1
                    self.drops[f"pix_{bad}@{c.body}"] += 1
                if self.keep_rejects and len(self.rejects[bad]) < 24:
                    try:
                        b = io.BytesIO()
                        Image.open(io.BytesIO(raw)).convert("RGB").resize((128, 128)).save(b, "JPEG", quality=70)
                        self.rejects[bad].append((b.getvalue(), c.body, c.title))
                    except Exception:  # noqa: BLE001
                        pass
                return "drop"
            status = store.add_raw(self.cls_idx, self.group, c.uid, raw, split_key=c.split_key)
            self._record(status == "ok")
            with self._lk:
                if status == "ok":
                    self.by_body[c.body] += 1
                    self.meta[c.uid] = (c.body, c.title)
                else:
                    self.drops[f"store_{status}"] += 1
            return "ok" if status == "ok" else "drop"
        finally:
            self._release(c.body)

    def summary(self, store: ImageStore) -> dict:
        with self._lk:
            return dict(
                name=self.name, group=self.group, quota=self.quota, accepted=self.accepted(store), attempted=self.attempted,
                body_cap=self.body_cap, by_body=dict(self.by_body.most_common()), drops=dict(sorted(self.drops.items())),
                skipped_not_val=self.skipped_not_val, error=self.error, unit_failures=self.unit_failures, saturated=self.saturated,
            )

    # list-style runner (candidates known up front)
    def _run_list(self, store: ImageStore, stop: threading.Event, cands: List[Cand], workers: int) -> None:
        pool, sem = _bounded_pool(workers)
        todo = cands
        for _round in range(3):  # re-offer candidates deferred by the dynamic share cap once totals have grown
            futs = []
            with pool:
                for c in todo:
                    if stop.is_set() or self.full(store):
                        break
                    futs.append((c, _submit(pool, sem, stop, self._process, store, stop, c)))
            deferred = [c for c, f in futs if f is not None and f.result() == "deferred"]
            if not deferred or stop.is_set() or self.full(store) or len(deferred) == len(todo):
                break
            todo = deferred
            pool, sem = _bounded_pool(workers)


# Photojournal
PJ_API = "https://science.nasa.gov/wp-json/wp/v2/posts"
PJ_IMG = "https://images-assets.nasa.gov/image/{pia}/{pia}~thumb.jpg"
PJ_TARGETS = {
    20048: "Mars", 20049: "Deimos", 20050: "Phobos", 20061: "Saturn", 20080: "Saturn", 20083: "Titan", 20067: "Enceladus",
    20082: "Tethys", 20066: "Dione", 20079: "Rhea", 20074: "Mimas", 20071: "Iapetus", 20078: "Prometheus", 20053: "Neptune",
    20056: "Triton", 20054: "Neptune", 20087: "Uranus", 20089: "Miranda", 20092: "Uranus", 20088: "Ariel", 20090: "Oberon",
    20091: "Titania", 20093: "Umbriel", 20039: "Jupiter", 20045: "Io", 20042: "Europa", 20043: "Ganymede", 20041: "Callisto",
    20046: "Jupiter", 20040: "Amalthea", 20052: "Mercury", 20094: "Venus", 19967: "Moon", 20058: "Pluto", 20059: "Charon",
    20075: "Pan", 20065: "Daphnis", 20068: "Epimetheus", 20077: "Phoebe", 20076: "Pandora", 20063: "Atlas", 20070: "Hyperion",
    20072: "Janus",
}  # science-org term id -> body (ring terms are folded into their planet for the balance counters)
# Ring-only items (a ring term but no planet / moon term) and the ring-shepherd moonlets are not planet photographs: their
# pictures are ring close-ups (measured on a 48-image sheet: ~15 % of the items before this filter).
PJ_RING_TERMS = {20080, 20054, 20092, 20046}
PJ_SKIP_BODIES = {"Pan", "Daphnis", "Atlas", "Prometheus", "Pandora", "Epimetheus", "Janus"}
PJ_BAD = re.compile(
    r"\b(?:maps?|mapping|diagrams?|charts?|graphs?|plots?|artist\w*|concept\w*|illustrations?|animations?|simulat\w*|model\w*|"
    r"spectr\w*|topograph\w*|elevation|infographic|logo|poster|team|engineers?|technicians?|testing|tests?|launch\w*|spacecraft|"
    r"instruments?|antenna|audio|proposed|orbits?|trajector\w*|timeline|comparison|anaglyphs?|3-?d|stereo|profile|gravity|"
    r"magnetic|temperature|sensor|assembly|calibration|cartoon|schematic|apxs|mossbauer|mössbauer|data|results?|"
    r"diagnostic|labeled|annotated|rover|selfie|self-portrait|panorama|landing|lander|astronauts?|crew|sundial|wheel|tracks?|"
    r"scoop|drill\w*|robotic|parachute|heat ?shield|hubble|webb|earth|comet|asteroid|exoplanet|nebula|galaxy|"
    r"occultations?|compositional|composition|colou?r[- ]?coded|false[- ]colou?r|ratio|mineralog\w*|hemispheric|multiple|"
    r"interior|cutaway|cross-?sections?|thermal|infrared|"
    r"moons|three|four|five)\b",
    re.I,
)


class PhotojournalSource(_PlanetSource):
    """NASA Photojournal planet pictures (PIA ids). Mars is capped by the common 30 % rule (~4,000 at full scale)."""

    def __init__(self, quota: int, workers: int = 8, api_workers: int = 4, body_frac: Optional[float] = 0.30):
        super().__init__("planet_photojournal", "pj", quota, body_frac=body_frac, pix=dict(max_mean=200.0, rainbow=True))
        self.workers, self.api_workers = workers, api_workers

    def _page(self, q: dict, n: int, stop: threading.Event):
        if stop.is_set():
            return None
        t0 = time.time()
        r = http_get(PJ_API, params={**q, "page": n}, timeout=60, tries=4)
        self._note_net("api", len(r.content) if r is not None else 0, t0, time.time())
        return r

    def candidates(self, stop: threading.Event, max_pages: Optional[int] = None) -> List[Cand]:
        q = {"categories": 19797, "per_page": 100, "_fields": "id,title,acf.pia_number,science-org",
             "science-org": ",".join(map(str, PJ_TARGETS))}
        first = self._page(q, 1, stop)
        if first is None:
            raise RuntimeError("science.nasa.gov Photojournal query failed")
        total = int(first.headers.get("X-WP-TotalPages", "1"))
        if max_pages:
            total = min(total, max_pages)
        with ThreadPoolExecutor(self.api_workers) as ex:
            pages = list(ex.map(lambda n: first if n == 1 else self._page(q, n, stop), range(1, total + 1)))
        seen, out = set(), []
        for r in pages:
            if r is None:
                self.unit_failures += 1
                continue
            try:
                items = r.json()
            except ValueError:
                self.unit_failures += 1
                continue
            for it in items:
                acf = it.get("acf")
                pia = acf.get("pia_number") if isinstance(acf, dict) else None
                if not pia or not re.fullmatch(r"PIA\d{5}", pia) or pia in seen:
                    continue
                seen.add(pia)
                title = html.unescape((it.get("title") or {}).get("rendered", ""))
                if PJ_BAD.search(title):
                    self.drops["title_filter"] += 1
                    continue
                bodies = [PJ_TARGETS[t] for t in it.get("science-org", []) if t in PJ_TARGETS and t not in PJ_RING_TERMS]
                if not bodies:
                    self.drops["ring_only_or_untargeted"] += 1
                    continue
                if bodies[0] in PJ_SKIP_BODIES:
                    self.drops["ring_moonlet"] += 1
                    continue
                out.append(Cand(f"nasa:{pia}", f"pj:{int(pia[3:]) // 20}", PJ_IMG.format(pia=pia), bodies[0], title))
        return out

    def run(self, store, stop):
        try:
            cands = _interleave(self.candidates(stop), self.rng)
            self._run_list(store, stop, cands, self.workers)
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)
        finally:
            self.done = True


# volume-style sources
class _VolumeSource(_PlanetSource):
    """Archives made of many volumes / pages. Each worker owns one unit at a time: it loads the unit's metadata,
    interleaves the bodies, downloads at most ``budget`` frames, and leaves the remainder for later passes. Units
    are visited in random order and every pass visits every unit with the same budget, so a run that stops early
    (quota reached or stop event) is still spread over the whole archive."""

    WORKERS = 4
    PASS_FRACTION = 0.8  # attempts per pass over all units = PASS_FRACTION * quota
    MIN_BUDGET = 20  # minimum attempts per unit and pass (small quotas then touch only a few units)
    MAX_PASSES = 5
    KEEP_LEFT = 400

    def units(self, stop) -> list:  # pragma: no cover
        raise NotImplementedError

    def load(self, unit, stop) -> List[Cand]:  # pragma: no cover
        raise NotImplementedError

    def _unit(self, store, stop, unit, budget, left, first_pass):
        try:
            if stop.is_set() or self.full(store):
                return
            if first_pass:
                cands = _interleave(self.load(unit, stop), self.rng_for(unit))
            else:
                cands = left.get(unit, [])
            taken, rest = 0, []
            for i, c in enumerate(cands):
                if taken >= budget:
                    rest.extend(cands[i:])
                    break
                res = self._process(store, stop, c) if not (stop.is_set() or self.full(store)) else "stop"
                if res == "stop":
                    rest.extend(cands[i:])
                    break
                if res in ("ok", "drop"):
                    taken += 1
                elif res in ("deferred", "capped"):
                    rest.append(c)
            left[unit] = rest[: self.KEEP_LEFT]
        except Exception as e:  # noqa: BLE001
            with self._lk:
                self.unit_failures += 1
                self.drops["unit_error"] += 1
            self.error = self.error or f"unit {unit!r}: {e!r}"

    def rng_for(self, unit) -> random.Random:
        return random.Random(f"{self.name}:{unit}")

    def run(self, store, stop):
        try:
            units = self.units(stop)
            self.rng.shuffle(units)
            n_used = max(1, min(len(units), math.ceil(self.PASS_FRACTION * self.quota / self.MIN_BUDGET)))
            units = units[:n_used]
            budget = max(self.MIN_BUDGET, math.ceil(self.PASS_FRACTION * self.quota / len(units)))
            left: Dict = {}
            for pass_no in range(self.MAX_PASSES):
                todo = units if pass_no == 0 else [u for u in units if left.get(u)]
                if not todo or stop.is_set() or self.full(store):
                    break
                with ThreadPoolExecutor(self.WORKERS) as pool:
                    list(pool.map(lambda u: self._unit(store, stop, u, budget, left, pass_no == 0), todo))
            if self.unit_failures and self.unit_failures >= max(2, len(units) // 2) and not self.accepted(store):
                self.error = self.error or f"{self.unit_failures} of {len(units)} units failed"
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)
        finally:
            self.done = True


# A bright disc / crescent on a black sky is the archetypal spacecraft planet picture, so the "dark" thresholds are much
# looser than for press images (measured on Cassini reject sheets: the default entropy / mean limits threw away good Rhea,
# Titan and Enceladus discs). A frame must still have a lit object: >= 2 % (Cassini) / 0.5 % (Voyager) of its pixels clearly
# above the sky background, which rejects specks, glare, grey empty-sky frames and cosmic-ray streaks.
SPACECRAFT_PIX = dict(min_std=8.0, min_mean=2.0, min_ent=0.8, max_dark=0.995, min_lit=0.02, min_hp=4.0, banding=True,
                      max_white=0.30)
VOYAGER_PIX = dict(SPACECRAFT_PIX, min_lit=0.005)  # Voyager frames are larger (800 px) and often show a far, small disc


# Voyager
VG_H = "https://pds-rings.seti.org/holdings/volumes"
VG_BODIES = {
    "JUPITER", "IO", "EUROPA", "GANYMEDE", "CALLISTO", "AMALTHEA", "SATURN", "TITAN", "RHEA", "DIONE", "TETHYS", "MIMAS",
    "ENCELADUS", "IAPETUS", "HYPERION", "PHOEBE", "JANUS", "EPIMETHEUS", "PROMETHEUS", "PANDORA", "URANUS", "MIRANDA", "ARIEL",
    "UMBRIEL", "TITANIA", "OBERON", "NEPTUNE", "TRITON",
}  # ring targets (J/S/U/N RING) are left out: ring-only frames are not what "planet" should mean


class VoyagerSource(_VolumeSource):
    """Voyager 1/2 ISS cleaned browse images, one INDEX.TAB (~1.8 MB) per volume, volumes VGISS_5xxx..8xxx."""

    MIN_BUDGET = 25

    def __init__(self, quota: int):
        super().__init__("planet_voyager", "voyager", quota, pix=VOYAGER_PIX)

    def units(self, stop):
        out = []
        for g in ("5xxx", "6xxx", "7xxx", "8xxx"):
            r = self._get(f"{VG_H}/VGISS_{g}/", "dir", timeout=40)
            if r is None:
                self.unit_failures += 1
                continue
            out += [(g, v) for v in sorted(set(re.findall(r'href="(VGISS_\d+)/"', r.text)))]
        if not out:
            raise RuntimeError("could not list the PDS Rings Voyager volumes")
        return out

    def load(self, unit, stop):
        g, v = unit
        r = self._get(f"{VG_H}/VGISS_{g}/{v}/INDEX/INDEX.TAB", "index", timeout=120)
        if r is None:
            raise RuntimeError(f"INDEX.TAB of {v} not available")
        out = []
        for row in csv.reader(io.StringIO(r.text)):
            if len(row) < 12 or "CLEANED_IMAGE" not in row[3]:
                continue
            body = row[6].strip()
            if body not in VG_BODIES:
                continue
            m = re.match(r"DATA/(\w+)/C?(\d+)_CLEANED\.LBL", row[1].strip())
            if not m:
                continue
            idn = int(m.group(2))  # = FDS count * 100 + line: strictly increasing with time (1 count ~ 48 s)
            sc = "2" if row[4].strip().endswith("2") else "1"
            out.append(Cand(
                f"voyager:{sc}:{idn}",
                f"vg:{sc}:{idn // 10000}",  # 100 FDS counts ~ 80 min of one observation sequence
                f"{VG_H}/VGISS_{g}/{v}/BROWSE/{m.group(1)}/C{m.group(2)}_CLEANED.JPG",
                body.title(), f"{row[4].strip()} {row[5].strip()} {row[11].strip()}",
            ))
        return out


# Cassini
CS_B = "https://planetarydata.jpl.nasa.gov/img/data/cassini/cassini_orbiter"
CS_RADIUS_KM = {
    "SATURN": 58232, "TITAN": 2575, "ENCELADUS": 252, "RHEA": 764, "DIONE": 562, "TETHYS": 531, "MIMAS": 198, "IAPETUS": 735,
    "HYPERION": 135, "PHOEBE": 107, "JANUS": 90, "EPIMETHEUS": 58, "PROMETHEUS": 43, "PANDORA": 40, "JUPITER": 69911,
    "IO": 1822, "EUROPA": 1561, "GANYMEDE": 2634, "CALLISTO": 2410, "AMALTHEA": 84,
}  # bodies that are resolved discs at ISS resolution (specks such as Atlas / Pan / Daphnis, rings and SKY are out)
CS_MIN_DISC, CS_MAX_DISC = 0.15, 3.5  # apparent body diameter / frame width accepted on the index geometry


class CassiniSource(_VolumeSource):
    """Cassini ISS full-resolution PNG browse images, one fixed-width index.tab (1.5-16 MB) per volume."""

    MIN_BUDGET = 25
    KEEP_LEFT = 250

    def __init__(self, quota: int):
        super().__init__("planet_cassini", "cassini", quota, pix=SPACECRAFT_PIX)

    def units(self, stop):
        r = self._get(CS_B + "/", "dir", timeout=60)
        vols = sorted(set(re.findall(r'href="(coiss_[12]\d{3})/"', r.text))) if r is not None else []
        if not vols:
            raise RuntimeError("could not list the Cassini ISS volumes")
        return vols

    @staticmethod
    def _spec(lbl: str):
        spec = {}
        for m in re.finditer(r"OBJECT\s*=\s*COLUMN(.*?)END_OBJECT\s*=\s*COLUMN", lbl, flags=re.S):
            b = m.group(1)
            a = int(re.search(r"START_BYTE\s*=\s*(\d+)", b).group(1)) - 1
            spec[re.search(r'NAME\s*=\s*"?(\w+)', b).group(1)] = (a, a + int(re.search(r"\bBYTES\s*=\s*(\d+)", b).group(1)))
        return spec, int(re.search(r"RECORD_BYTES\s*=\s*(\d+)", lbl).group(1))

    def load(self, vol, stop):
        lbl = self._get(f"{CS_B}/{vol}/index/index.lbl", "index", timeout=60)
        tab = self._get(f"{CS_B}/{vol}/index/index.tab", "index", timeout=240, tries=3)
        if lbl is None or tab is None:
            raise RuntimeError(f"index of {vol} not available")
        spec, rb = self._spec(lbl.text)
        need = ("FILE_SPECIFICATION_NAME", "TARGET_NAME", "IMAGE_OBSERVATION_TYPE", "PIXEL_SCALE", "INSTRUMENT_MODE_ID")
        s = {n: spec[n] for n in need}
        raw = tab.content
        del tab
        out = []
        t0, t1 = s["TARGET_NAME"]
        for i in range(0, len(raw) - rb + 1, rb):
            tgt = raw[i + t0: i + t1].decode("latin1").strip().strip('"').strip()
            radius = CS_RADIUS_KM.get(tgt)
            if radius is None:
                continue
            g = lambda n: raw[i + s[n][0]: i + s[n][1]].decode("latin1").strip().strip('"').strip()
            if "SCIENCE" not in g("IMAGE_OBSERVATION_TYPE"):
                continue
            m = re.fullmatch(r"(?i)data/(\d+_\d+)/([NW])(\d{10})_(\d+)\.IMG", g("FILE_SPECIFICATION_NAME"))
            if not m:
                continue
            try:  # geometry: apparent diameter of the target body relative to the frame width
                width = 1024 // {"FULL": 1, "SUM2": 2, "SUM4": 4}.get(g("INSTRUMENT_MODE_ID").upper(), 1)
                d_px = 2.0 * radius / float(g("PIXEL_SCALE"))
                if not (CS_MIN_DISC * width <= d_px <= CS_MAX_DISC * width):
                    with self._lk:
                        self.drops["geom_prefilter"] += 1
                    continue
            except ValueError:
                pass  # no pixel scale in the index: leave it to the pixel filter
            sclk = int(m.group(3))
            fid = f"{m.group(2)}{m.group(3)}_{m.group(4)}"
            out.append(Cand(
                f"cassini:{fid}",
                f"cs:{vol}:{sclk // 7200}",  # SCLK is in seconds: 2 h of observation per bucket
                f"{CS_B}/{vol}/extras/full/{m.group(1)}/{fid}.IMG.png",
                tgt.title(), vol,
            ))
        return out


# JunoCam
JN = "https://www.missionjuno.swri.edu/junocam/processing"
JN_THUMB = "https://d2xkkdgjnsfvb0.cloudfront.net/Vault/Thumb?VaultID={}&Interlaced=1&Mode=R&ResX={}&OutputFormat=jpg&Quality=80"
JN_BAD = re.compile(
    r"\b(?:diagrams?|charts?|graphs?|plots?|maps?|cylindrical|projection|artwork|art|illustrations?|animations?|simulat\w*|test|"
    r"calibration|radiation|monitoring|spacecraft|earth|sun|stars?|cosmic|noise|dark|flat|sequence|gif|movies?|videos?|"
    r"negative|inverted|raw|framelets?|stereo|anaglyph|3-?d|poster|collage|comparison|before|after|rings?|aurorae?|"
    r"transit|shadow of|selfie|logo|surreal|abstract|fantasy|dream\w*|deepstyle|deepdream|painting|drawing|sketch|psychedelic|"
    r"cow|dna|egg|ice ?cream|inception|shattered|kaleidoscope|mosaic|latitude coverage|hot spot search|lightning search)\b",
    re.I,
)
JN_MOON = re.compile(r"\b(io|europa|ganymede|callisto|amalthea)\b", re.I)
JN_OFFICIAL = re.compile(r"\bPJ ?-?\d+|perijove|\bjuno\b", re.I)  # perijove-numbered processing titles


class JunoSource(_VolumeSource):
    """JunoCam public gallery (processed amateur / team images of Jupiter and its moons): one gallery page (100 items) per unit.
    ``pj_only`` keeps only perijove-numbered titles (PJ43, Perijove 57 ...): the free-title entries are mostly digital art,
    selfies and collages (measured on a 48-image sheet, ~20 % junk without the filter)."""

    MIN_BUDGET = 15
    KEEP_LEFT = 100

    def __init__(self, quota: int, res: int = 600, sources: Tuple[str, ...] = ("public",), pj_only: bool = True):
        super().__init__("planet_juno", "juno", quota, body_frac=None, pix=dict(min_std=12.0, max_dark=0.97, rainbow=True))
        self.res, self.sources, self.pj_only = res, tuple(sources), pj_only

    def _page(self, source: str, p: int) -> Optional[str]:
        t0 = time.time()
        r = http_get(JN, params={"source": source, "perpage": 100, "p": p}, timeout=40, tries=4)
        self._note_net("index", len(r.content) if r is not None else 0, t0, time.time())
        return r.text if r is not None else None

    def units(self, stop):
        out = []
        for src in self.sources:
            h = self._page(src, 1)
            if not h:
                self.unit_failures += 1
                continue
            n = max(map(int, re.findall(r'p=\d+">\d+ / (\d+)<', h) or [1]))
            out += [(src, p) for p in range(1, n + 1)]
        if not out:
            raise RuntimeError("JunoCam gallery not reachable")
        return out

    def load(self, unit, stop):
        src, page = unit
        h = self._page(src, page)
        if h is None:
            raise RuntimeError(f"JunoCam page {unit} failed")
        out, seen = [], set()
        for b in re.split(r'(?=<a class=" modal_partial_trigger modal_gallery_item")', h)[1:]:
            m = re.search(r'processing\?id=(\d+)".*?VaultID=(\d+)', b, re.S)
            if not m or m.group(1) in seen:
                continue
            seen.add(m.group(1))
            t = re.search(r'<strong class="uppercase">(.*?)</strong>|<span>(.*?)</span>', b, re.S)
            title = html.unescape(re.sub("<[^>]+>", "", (t.group(1) or t.group(2) or "") if t else "")).strip()
            if JN_BAD.search(title) or (self.pj_only and not JN_OFFICIAL.search(title)):
                with self._lk:
                    self.drops["title_filter"] += 1
                continue
            iid = int(m.group(1))
            mm = JN_MOON.search(title)
            out.append(Cand(f"juno:{iid}", f"juno:{iid // 50}", JN_THUMB.format(m.group(2), self.res),
                            mm.group(1).title() if mm else "Jupiter", title))
        return out


# Solar System Treks
TREKS_URL = "https://trek.nasa.gov/tiles/{path}/1.0.0/default/default028mm/{z}/{r}/{c}.jpg"
TREKS_LAYERS = {
    "Moon": ["Moon/EQ/LRO_WAC_Mosaic_Global_303ppd_v02"],
    "Mars": ["Mars/EQ/Mars_Viking_MDIM21_ClrMosaic_global_232m"],
    # (the 665 m EnhancedColor Mercury mosaic is false colour and blurry: ~25 % of its tiles were saturated blue smears)
    "Mercury": ["Mercury/EQ/Mercury_MESSENGER_MDIS_Basemap_BDR_Mosaic_Global_166m"],
}


class TreksSource(_PlanetSource):
    """Random 256 px tiles of the global Moon / Mars / Mercury mosaics (z=5/6, polar rows skipped)."""

    def __init__(self, quota: int, workers: int = 8, z_choices=(5, 6), lat_band=(0.2, 0.8)):
        super().__init__("planet_treks", "treks", quota, body_frac=0.34, pix=dict(min_std=6.0, min_ent=1.8, max_white=0.6))
        self.workers, self.z_choices, self.lat_band = workers, z_choices, lat_band

    def _tiles(self):
        rnd, seen, bodies, i = random.Random(self.name), set(), sorted(TREKS_LAYERS), 0
        while True:
            body = bodies[i % len(bodies)]
            i += 1
            path = rnd.choice(TREKS_LAYERS[body])
            z = rnd.choice(self.z_choices)
            rows, cols = 2 ** z, 2 ** (z + 1)
            r = rnd.randint(int(rows * self.lat_band[0]), int(rows * self.lat_band[1]))
            c = rnd.randrange(cols)
            if (path, z, r, c) in seen:
                continue
            seen.add((path, z, r, c))
            sh = z - 5  # block key on the z=5 grid so zooms of the same ground share one split key
            yield Cand(f"trek:{path.rsplit('/', 1)[-1][:24]}:{z}:{r}:{c}", f"trek:{body}:{(r >> sh) // 4}:{(c >> sh) // 4}",
                       TREKS_URL.format(path=path, z=z, r=r, c=c), body, path.rsplit("/", 1)[-1])

    def run(self, store, stop):
        try:
            gen = self._tiles()
            budget = self.quota * 4 + 50
            cands = [next(gen) for _ in range(budget)]
            self._run_list(store, stop, cands, self.workers)
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)
        finally:
            self.done = True


# recipe
def build_planet_sources(scale: float = 1.0) -> List[Source]:
    """The five planet sources. Quotas (x scale) are upper bounds, not guarantees: the real yield depends on
    filters, near-duplicate removal and the per-body caps (see module docstring)."""
    q = lambda n: max(1, int(round(n * scale)))  # noqa: E731
    return [
        PhotojournalSource(q(14000)),
        VoyagerSource(q(12000)),
        CassiniSource(q(12000)),
        JunoSource(q(8000)),
        TreksSource(q(2500)),
    ]
