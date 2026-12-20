"""Classified catalogue positions + all-sky survey cutouts (CDS hips2fits). RAM only, nothing is written to disk.

Idea
----
Label = membership of a *curated astronomical catalogue* (Sharpless, RCW, LBN, vdB, Green SNRs, SEPN planetary
nebulae, Harris globulars, Cantat-Gaudin / Dias / OpenNGC open clusters, OpenNGC galaxies...). Pixels = cutouts of
public all-sky surveys (DSS2, 2MASS, Pan-STARRS1, SDSS9, unWISE) rendered on demand by the CDS ``hips2fits`` service
at the catalogue position, with a field of view proportional to the catalogue size of the object.

Classes
-------
nebula  Sharpless / RCW / bright LBN / van den Bergh / Green SNR / SEPN planetary nebulae / OpenNGC
        PN,HII,RfN,SNR,EmN,Neb (+ a handful of strictly gated LDN dark nebulae)
star    Harris + OpenNGC globular clusters, open clusters (OpenNGC OCl, Dias, Cantat-Gaudin) that pass the
        visibility gate (the star class here means "star cluster / stellar field")
galaxy  OpenNGC type G with major axis >= 1 arcmin
(no quasar source: quasars are indistinguishable from stars in these surveys)

Split safety
------------
Every view of every catalogue entry of one object shares ``split_key = "sky:<round(ra/0.2)>:<round(dec/0.2)>"`` so
they all land on the same side of the train/validation split; catalogue duplicates (<3 arcmin) are merged *before*
fetching; ``store.wants(uid, split_key)`` is called before each download (evaluation mode fetches ~5 % of objects).

Politeness
----------
All catalogue sources together never run more than ``MAX_HIPS_PARALLEL`` (16) simultaneous hips2fits requests;
failures trigger a global cool-down with exponential back-off shared by every worker (the CDS service is a shared
public resource).
"""

from __future__ import annotations

import bisect
import csv
import io
import logging
import math
import random
import threading
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter

from .sources import Source, _bounded_pool, _retry_after, _submit, http_get, session
from .store import ImageStore

log = logging.getLogger("astroclass.catalog")

GROUP = "cds"
HIPS2FITS = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
VIZIER_MIRRORS = [
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
    "https://vizier.idia.ac.za/viz-bin/asu-tsv",
]
OPENNGC_URLS = [
    "https://raw.githubusercontent.com/mattiaverga/OpenNGC/master/database_files/NGC.csv",
    "https://raw.githubusercontent.com/mattiaverga/OpenNGC/master/database_files/addendum.csv",
]
MAX_HIPS_PARALLEL = 16
REQUEST_PX = 512  # the store reduces to 256; 512 keeps star images crisp after the downscale
DEDUP_ARCMIN = 3.0
DEDUP_FOV_FRAC = 0.5  # ... or this fraction of the larger field of view: frames overlapping that much are the same picture

# survey id, short name used in the uid
S_DSS2 = ("CDS/P/DSS2/color", "dss2")
S_2MASS = ("CDS/P/2MASS/color", "2mass")
S_PS1 = ("CDS/P/PanSTARRS/DR1/color-z-zg-g", "ps1")
S_SDSS = ("CDS/P/SDSS9/color", "sdss9")
S_WISE = ("CDS/P/unWISE/color-W2-W1W2-W1", "unwise")
S_DECAPS = ("CDS/P/DECaPS/DR1/color", "decaps")  # southern Galactic plane, 0.25"/px: superb for PNe / HII regions
S_LS10 = ("CDS/P/DESI-Legacy-Surveys/DR10/color", "ls10")  # southern extragalactic sky

# Quotas (views) at scale 1.0 - upper bounds
QUOTA_NEBULA, QUOTA_STAR, QUOTA_GALAXY = 9000, 6000, 6000
LBN_MAX_BRIGHT_CLASS = 3  # LBN brightness 1 (brightest) .. 6 (faintest): only the brighter half
LDN_FRACTION = 0.03  # max share of the nebula quota taken by dark nebulae
SNR_FRACTION = 0.05  # same for supernova remnants (radio-selected, the weakest optical labels)


# geometry helpers
def _gal_b(ra: float, dec: float) -> float:
    r, d = math.radians(ra), math.radians(dec)
    rg, dg = math.radians(192.85948), math.radians(27.12825)
    return math.degrees(math.asin(math.sin(d) * math.sin(dg) + math.cos(d) * math.cos(dg) * math.cos(r - rg)))


def _gal_l(ra: float, dec: float) -> float:
    r, d = math.radians(ra), math.radians(dec)
    rg, dg = math.radians(192.85948), math.radians(27.12825)
    y = math.cos(d) * math.sin(r - rg)
    x = math.sin(d) * math.cos(dg) - math.cos(d) * math.sin(dg) * math.cos(r - rg)
    return (122.93192 - math.degrees(math.atan2(y, x))) % 360.0


def _sep_deg(ra1, dec1, ra2, dec2) -> float:
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    c = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(r1 - r2)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


# Local Group neighbours: (ra, dec, radius deg). Globular clusters inside are NOT Milky Way objects; HII regions
# inside are genuine large nebulae and are kept even though they sit at high galactic latitude.
_LMC, _SMC = (80.9, -69.8, 7.0), (13.2, -72.8, 3.5)
_EXTRAGALACTIC_ZONES = [_LMC, _SMC, (10.7, 41.3, 3.5), (23.5, 30.7, 1.5), (39.99, -34.45, 1.0), (296.2, -14.8, 1.0),
                        (284.0, -30.5, 2.5), (323.4, -0.8, 0.3), (298.0, -14.0, 1.0)]


def _in_zone(ra, dec, zones) -> bool:
    return any(_sep_deg(ra, dec, z[0], z[1]) < z[2] for z in zones)


def _fnum(s) -> float:
    try:
        return float(str(s).strip())
    except ValueError:
        return float("nan")


def _clamp(x: float, lo: float, hi: float) -> float:
    return min(max(x, lo), hi)


# catalogue objects
@dataclass
class Obj:
    cat: str  # catalogue short name (used in the uid)
    objid: str
    cls: str  # nebula / star / galaxy
    kind: str  # gate/plan family: hii rn snr pn dark gc oc gal
    ra: float
    dec: float
    fov: float  # arcmin
    prio: int = 0  # catalogue priority (lower wins when two catalogues list the same object)
    weight: float = 1.0  # sampling weight for the shuffle order

    @property
    def split_key(self) -> str:
        return f"sky:{round(self.ra / 0.2)}:{round(self.dec / 0.2)}"


def _parse_asu_tsv(text: str) -> List[Dict[str, str]]:
    """VizieR ASU-TSV: '#' comment lines, header, units row, dashes row, data rows until a blank line."""
    lines = text.splitlines()
    i, n = 0, len(lines)
    while i < n and (not lines[i].strip() or lines[i].startswith("#")):
        i += 1
    if i + 2 >= n or not lines[i + 2].lstrip().startswith("-"):
        return []
    cols = [c.strip() for c in lines[i].split("\t")]
    rows = []
    for ln in lines[i + 3:]:
        if not ln.strip():
            break
        parts = ln.split("\t")
        parts += [""] * (len(cols) - len(parts))
        rows.append({c: p.strip() for c, p in zip(cols, parts)})
    return rows


def _vizier(table: str, cols: Sequence[str], pos: bool = True) -> List[Dict[str, str]]:
    """Fetch selected columns of a VizieR table (ICRS degrees appended as _RAJ2000/_DEJ2000 when ``pos``)."""
    params = {"-source": table, "-out.max": 100000, "-oc.form": "d", "-out": ",".join(cols)}
    if pos:
        params["-out.add"] = "_RAJ,_DEJ"
    for url in VIZIER_MIRRORS:
        r = http_get(url, params=params, timeout=150, tries=3)
        if r is None:
            continue
        rows = _parse_asu_tsv(r.text)
        if rows and (not pos or "_RAJ2000" in rows[0]):
            return rows
    raise RuntimeError(f"VizieR {table}: no usable answer from any mirror")


def _radec_of(row) -> Tuple[float, float]:
    return _fnum(row.get("_RAJ2000")), _fnum(row.get("_DEJ2000"))


def _neb_fov(size: float, default: float = 20.0, k: float = 2.4, lo: float = 4.0, hi: float = 150.0) -> float:
    s = size if size == size and size > 0 else default / k
    return _clamp(k * s, lo, hi)


def _load_sharpless() -> List[Obj]:
    out = []
    for r in _vizier("VII/20/catalog", ["Sh2", "Diam"]):
        ra, dec = _radec_of(r)
        if ra == ra and dec == dec:
            out.append(Obj("sh2", r["Sh2"], "nebula", "hii", ra, dec, _neb_fov(_fnum(r["Diam"]))))
    return out


def _load_rcw() -> List[Obj]:
    out = []
    for r in _vizier("VII/216", ["RCW", "MajAxis"]):
        ra, dec = _radec_of(r)
        if ra == ra and dec == dec:
            out.append(Obj("rcw", r["RCW"], "nebula", "hii", ra, dec, _neb_fov(_fnum(r["MajAxis"]))))
    return out


def _load_lbn() -> List[Obj]:
    out = []
    for r in _vizier("VII/9", ["Seq", "Diam1", "Bright"]):
        ra, dec = _radec_of(r)
        b = _fnum(r.get("Bright"))
        if ra == ra and dec == dec and b == b and b <= LBN_MAX_BRIGHT_CLASS:  # 1 = brightest ... 6 = faintest
            out.append(Obj("lbn", r["Seq"], "nebula", "hii", ra, dec, _neb_fov(_fnum(r["Diam1"]))))
    return out



def _load_vdb() -> List[Obj]:
    out = []
    for r in _vizier("VII/21/catalog", ["VdB", "BRadMax"]):
        ra, dec = _radec_of(r)
        rad = _fnum(r["BRadMax"])
        if ra == ra and dec == dec:
            out.append(Obj("vdb", r["VdB"], "nebula", "rn", ra, dec, _neb_fov(2 * rad, default=12.0, lo=4.0)))
    return out


def _load_snr() -> List[Obj]:
    out = []
    for r in _vizier("VII/278", ["SNR", "MajDiam"]):
        ra, dec = _radec_of(r)
        if ra == ra and dec == dec:
            out.append(Obj("snr", r["SNR"], "nebula", "snr", ra, dec, _neb_fov(_fnum(r["MajDiam"]), default=30.0)))
    return out


PN_MIN_DIAM_ARCSEC = 10.0  # smaller PNe are point sources in DSS2/PS1 seeing: a star picture, not a nebula picture
PN_MIN_DIAM_SOUTH = 20.0  # dec <= -28 outside DECaPS: only DSS2 (poor seeing) resolves them


def _pn_obj(cat: str, objid: str, ra: float, dec: float, diam_arcsec: float, prio: int = 0) -> Optional[Obj]:
    """Planetary nebula with the field of view scaled to its size; None when it is too small to be resolved."""
    if not (diam_arcsec == diam_arcsec and diam_arcsec >= PN_MIN_DIAM_ARCSEC):
        return None
    o = Obj(cat, objid, "nebula", "pn", ra, dec, _clamp(3.5 * diam_arcsec / 60.0, 0.9, 12.0), prio=prio)
    if not (o.dec > -28.0 or _decaps_ok(o)):  # southern, only DSS2 (poor seeing) can resolve it
        if diam_arcsec < PN_MIN_DIAM_SOUTH:
            return None
        o.fov = max(o.fov, 1.5)
    return o


def _load_sepn() -> List[Obj]:
    diam = {r["PNG"]: _fnum(r["oDiam"]) for r in _vizier("V/84/diam", ["PNG", "oDiam"], pos=False)}
    out = []
    for r in _vizier("V/84/main", ["PNG", "Name"]):  # 1,143 confirmed Galactic PNe
        ra, dec = _radec_of(r)
        if ra == ra and dec == dec:
            o = _pn_obj("sepn", r["PNG"], ra, dec, diam.get(r["PNG"], float("nan")))
            if o is not None:
                out.append(o)
    return out


def _load_ldn() -> List[Obj]:
    out = []
    for r in _vizier("VII/7A/ldn", ["LDN", "Area", "Opacity"]):
        ra, dec = _radec_of(r)
        area, op = _fnum(r["Area"]), _fnum(r["Opacity"])
        if ra == ra and dec == dec and area == area and area > 0 and op == op and op >= 5:  # the darkest classes only
            diam = 68.0 * math.sqrt(area)
            if 12.0 <= diam <= 120.0:
                out.append(Obj("ldn", r["LDN"], "nebula", "dark", ra, dec, _clamp(2.0 * diam, 20.0, 150.0), weight=1.0))
    return out


def _load_harris() -> List[Obj]:
    out = []
    for r in _vizier("VII/195/catalog", ["ID", "Rh"]):
        ra, dec = _radec_of(r)
        rh = _fnum(r["Rh"])
        if ra == ra and dec == dec:
            fov = _clamp(12.0 * rh, 8.0, 45.0) if rh == rh and rh > 0 else 10.0
            out.append(Obj("harris", r["ID"].replace(" ", ""), "star", "gc", ra, dec, fov, weight=4.0))
    return out


def _load_cg() -> List[Obj]:
    out = []
    for r in _vizier("J/A+A/640/A1/table1", ["Cluster", "r50"]):
        ra, dec = _radec_of(r)
        r50 = _fnum(r["r50"])  # deg
        if ra == ra and dec == dec and r50 == r50:
            out.append(Obj("cg20", r["Cluster"], "star", "oc", ra, dec, _clamp(5.0 * 60.0 * r50, 15.0, 150.0)))
    return out


def _load_dias() -> List[Obj]:
    out = []
    for r in _vizier("B/ocl", ["Cluster", "Diam"]):
        ra, dec = _radec_of(r)
        d = _fnum(r["Diam"])
        if ra == ra and dec == dec and d == d and d > 0:
            out.append(Obj("dias", r["Cluster"].replace(" ", ""), "star", "oc", ra, dec, _clamp(3.0 * d, 15.0, 150.0)))
    return out


def _parse_hms(s: str) -> float:
    try:
        sign = -1.0 if s.strip().startswith("-") else 1.0
        parts = [abs(float(x)) for x in s.strip().lstrip("+-").split(":")]
        return sign * (parts[0] + parts[1] / 60.0 + parts[2] / 3600.0)
    except (ValueError, IndexError):
        return float("nan")


def _load_openngc() -> List[Obj]:
    """OpenNGC (+ addendum): PN/HII/RfN/SNR/EmN/Neb -> nebula; GCl/OCl -> star; G (MajAx>=1') -> galaxy."""
    out: List[Obj] = []
    neb_types = {"PN": "pn", "HII": "hii", "RfN": "rn", "SNR": "snr", "EmN": "hii", "Neb": "hii"}
    for url in OPENNGC_URLS:
        r = http_get(url, timeout=90, tries=3)
        if r is None:
            if url == OPENNGC_URLS[0]:
                raise RuntimeError("OpenNGC NGC.csv unavailable")
            continue
        for row in csv.DictReader(io.StringIO(r.text), delimiter=";"):
            t = (row.get("Type") or "").strip()
            ra, dec = _parse_hms(row.get("RA", "")) * 15.0, _parse_hms(row.get("Dec", ""))
            if not (ra == ra and dec == dec):
                continue
            name, maj = row["Name"].strip(), _fnum(row.get("MajAx"))
            if t in neb_types:
                kind = neb_types[t]
                # extragalactic HII regions (NGC 604, NGC 5461...) are specks, not nebula pictures:
                # keep the plane, and the Magellanic Clouds where they are real, large nebulae
                if kind != "pn" and abs(_gal_b(ra, dec)) > 20 and not _in_zone(ra, dec, [_LMC, _SMC]):
                    continue
                if kind == "pn":
                    o = _pn_obj("ongc", name, ra, dec, maj * 60.0, prio=5)  # unsized OpenNGC PNe are skipped (NaN)
                    if o is not None:
                        out.append(o)
                else:
                    out.append(Obj("ongc", name, "nebula", kind, ra, dec, _neb_fov(maj, default=10.0, lo=4.0), prio=5))
            elif t == "GCl":
                if _in_zone(ra, dec, _EXTRAGALACTIC_ZONES):
                    continue
                fov = _clamp(2.4 * maj, 8.0, 45.0) if maj == maj and maj > 0 else 10.0
                out.append(Obj("ongc", name, "star", "gc", ra, dec, fov, prio=5, weight=4.0))
            elif t == "OCl":
                if _in_zone(ra, dec, _EXTRAGALACTIC_ZONES):
                    continue
                fov = _clamp(3.0 * maj, 15.0, 150.0) if maj == maj and maj > 0 else 20.0
                out.append(Obj("ongc", name, "star", "oc", ra, dec, fov, prio=5))
            elif t == "G" and maj == maj and maj >= 1.0:
                out.append(Obj("ongc", name, "galaxy", "gal", ra, dec, _clamp(2.4 * maj, 3.0, 150.0), prio=5))
    return out


_LOADERS = [
    ("sharpless", _load_sharpless), ("rcw", _load_rcw), ("lbn", _load_lbn), ("vdb", _load_vdb), ("snr", _load_snr),
    ("sepn", _load_sepn), ("ldn", _load_ldn), ("harris", _load_harris), ("cantat_gaudin", _load_cg),
    ("dias", _load_dias), ("openngc", _load_openngc),
]


class _Near:
    """Tiny angular neighbour index (dec rows + bisect on RA); no scipy needed."""

    ROW = 0.1  # deg

    def __init__(self, objs: Sequence[Obj]):
        self.objs = objs
        self.rows: Dict[int, List[Tuple[float, int]]] = {}
        for i, o in enumerate(objs):
            self.rows.setdefault(int(math.floor(o.dec / self.ROW)), []).append((o.ra, i))
        for v in self.rows.values():
            v.sort()

    def within(self, ra, dec, radius_deg) -> List[int]:
        res = []
        d0, d1 = int(math.floor((dec - radius_deg) / self.ROW)), int(math.floor((dec + radius_deg) / self.ROW))
        cosd = max(0.01, math.cos(math.radians(min(89.9, abs(dec) + radius_deg))))
        dra = min(180.0, radius_deg / cosd)
        for row in range(d0, d1 + 1):
            lst = self.rows.get(row)
            if not lst:
                continue
            for off in (-360.0, 0.0, 360.0):
                lo = bisect.bisect_left(lst, (ra - dra - off, -1))
                hi = bisect.bisect_right(lst, (ra + dra - off, 1 << 60))
                for k in range(lo, hi):
                    j = lst[k][1]
                    o = self.objs[j]
                    if _sep_deg(ra, dec, o.ra, o.dec) <= radius_deg:
                        res.append(j)
        return res


def dedup_objects(objs: List[Obj]) -> Tuple[List[Obj], Counter]:
    """Merge catalogue duplicates across and within catalogues.

    Two entries are the same object when closer than max(3 arcmin, DEDUP_FOV_FRAC x the larger field of view). Greedy by
    catalogue priority. Same class -> the first one wins. Cluster vs nebula -> the nebula wins (nebulosity in a
    cluster frame is the ambiguous case). Any other class clash (galaxy vs nebula...) removes BOTH entries.
    Finally clusters lying inside a large nebula (< 0.5 x its size from the centre) are dropped.
    """
    st: Counter = Counter()
    radius = lambda o: max(DEDUP_ARCMIN, DEDUP_FOV_FRAC * o.fov) / 60.0  # noqa: E731
    order = sorted(range(len(objs)), key=lambda i: (objs[i].prio, i))
    kept: List[Obj] = []
    doomed = set()
    near = _Near(objs)
    taken: Dict[int, int] = {}  # original index -> index in ``kept``
    for i in order:
        o = objs[i]
        hit = None
        for j in near.within(o.ra, o.dec, 80.0 / 60.0):
            if j != i and j in taken and _sep_deg(o.ra, o.dec, objs[j].ra, objs[j].dec) <= max(radius(o), radius(objs[j])):
                hit = taken[j]
                break
        if hit is None:
            taken[i] = len(kept)
            kept.append(o)
            continue
        k = kept[hit]
        if k.cls == o.cls:
            st["dup_same_class"] += 1
        elif {k.cls, o.cls} == {"nebula", "star"}:
            st["dup_cluster_in_nebula"] += 1
            if o.cls == "nebula":  # a nebula arrived after a cluster: the nebula replaces it
                kept[hit] = o
                taken[i] = hit
        else:
            st["dup_class_clash_both_removed"] += 1
            doomed.add(hit)
    out = [o for i, o in enumerate(kept) if i not in doomed]
    nebs = [o for o in out if o.cls == "nebula" and o.fov >= 6.0 * 2.4]
    clusters = [(i, o) for i, o in enumerate(out) if o.cls == "star"]
    if nebs and clusters:
        cra = np.radians(np.array([o.ra for _, o in clusters]))
        cde = np.radians(np.array([o.dec for _, o in clusters]))
        drop = set()
        for n in nebs:
            nr, nd = math.radians(n.ra), math.radians(n.dec)
            c = np.sin(cde) * math.sin(nd) + np.cos(cde) * math.cos(nd) * np.cos(cra - nr)
            sep_arcmin = np.degrees(np.arccos(np.clip(c, -1, 1))) * 60.0
            for idx in np.nonzero(sep_arcmin < 0.5 * n.fov / 2.4)[0]:
                drop.add(clusters[int(idx)][0])
        st["cluster_inside_big_nebula"] = len(drop)
        out = [o for i, o in enumerate(out) if i not in drop]
    return out, st


class _Catalogue:
    """Process-wide lazily built object list shared by the three class sources."""

    def __init__(self):
        self.lock = threading.Lock()
        self.objs: Optional[Dict[str, List[Obj]]] = None
        self.report: Dict[str, object] = {}

    def get(self) -> Dict[str, List[Obj]]:
        with self.lock:
            if self.objs is None:
                self.objs = self._build()
            return self.objs

    def _build(self) -> Dict[str, List[Obj]]:
        t0 = time.time()
        all_objs: List[Obj] = []
        failed: List[str] = []
        raw: Dict[str, int] = {}

        def one(item):
            name, fn = item
            try:
                return name, fn(), None
            except Exception as e:  # noqa: BLE001
                return name, [], repr(e)

        with ThreadPoolExecutor(3) as pool:  # polite to VizieR: 3 simultaneous queries at most
            for name, res, err in pool.map(one, _LOADERS):
                if err:
                    failed.append(f"{name}: {err}")
                    log.warning("catalogue %s failed: %s", name, err)
                raw[name] = len(res)
                all_objs.extend(res)
        # priority = position in the loader list for VizieR catalogues (OpenNGC has prio 5 set explicitly)
        for o in all_objs:
            if o.cat != "ongc":
                o.prio = {"sh2": 0, "rcw": 1, "lbn": 2, "vdb": 2, "snr": 1, "sepn": 3, "ldn": 4, "harris": 0, "cg20": 3,
                          "dias": 4}.get(o.cat, 4)
        if not all_objs:
            raise RuntimeError("no catalogue could be loaded: " + "; ".join(failed))
        uniq, st = dedup_objects(all_objs)
        out: Dict[str, List[Obj]] = {"nebula": [], "star": [], "galaxy": []}
        for o in uniq:
            out[o.cls].append(o)
        self.report = {"raw": raw, "failed": failed, "dedup": dict(st), "unique": {k: len(v) for k, v in out.items()},
                       "unique_by_kind": dict(Counter(o.kind for o in uniq)), "seconds": round(time.time() - t0, 1)}
        log.info("catalogue ready: %s", self.report)
        return out


_CATALOGUE = _Catalogue()


def catalogue_report() -> Dict[str, object]:
    """Raw / unique object counts, dedup statistics and failed catalogues of the (lazily built) object list."""
    _CATALOGUE.get()
    return dict(_CATALOGUE.report)


# hips2fits client with global politeness
_HIPS_SEM = threading.BoundedSemaphore(MAX_HIPS_PARALLEL)
_cool_lock = threading.Lock()
_cool_until = 0.0
_cool_level = 0


def _penalise(wait: float) -> None:
    """Server trouble: every worker waits ``wait`` seconds (exponential on consecutive trouble, capped at 90 s)."""
    global _cool_until, _cool_level
    with _cool_lock:
        _cool_level = min(_cool_level + 1, 6)
        w = min(90.0, max(wait, 2.0 * 2 ** (_cool_level - 1)))
        _cool_until = max(_cool_until, time.time() + w)


def _relax() -> None:
    global _cool_level
    with _cool_lock:
        _cool_level = max(0, _cool_level - 1)


def _wait_cool(stop: threading.Event) -> None:
    while not stop.is_set():
        w = _cool_until - time.time()
        if w <= 0:
            return
        stop.wait(min(w, 5.0))


def hips_cutout(survey: str, ra: float, dec: float, fov_arcmin: float, stop: threading.Event, tries: int = 4) -> Optional[bytes]:
    """JPEG bytes from hips2fits or None. Bounded retries, shared cool-down, never more than 16 in flight."""
    params = {"hips": survey, "width": REQUEST_PX, "height": REQUEST_PX, "fov": f"{fov_arcmin / 60.0:.6f}",
              "projection": "TAN", "coordsys": "icrs", "ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "format": "jpg"}
    for attempt in range(tries):
        _wait_cool(stop)
        if stop.is_set():
            return None
        try:
            with _HIPS_SEM:
                r = session().get(HIPS2FITS, params=params, timeout=60)
            code = r.status_code
            if code == 200 and "image" in r.headers.get("Content-Type", "image") and len(r.content) > 1000:
                _relax()
                return r.content
            if code in (400, 404, 422):
                return None  # permanent for this request
            _penalise(_retry_after(r.headers.get("Retry-After"), 2.0 * 2 ** attempt) if code in (429, 503) else 2.0)
        except Exception:  # noqa: BLE001  (network error / timeout)
            _penalise(3.0)
    return None


# quality + visibility gates (computed on the decoded cutout)
_MASKS: Dict[int, Dict[str, np.ndarray]] = {}


def _masks(n: int) -> Dict[str, np.ndarray]:
    m = _MASKS.get(n)
    if m is None:
        yy, xx = np.mgrid[0:n, 0:n]
        rr = np.hypot(xx - (n - 1) / 2.0, yy - (n - 1) / 2.0) / n  # 0 at centre, 0.5 at the edge midpoints
        m = {"c05": rr < 0.05, "c08": rr < 0.08, "c20": rr < 0.20, "out": rr > 0.28, "halo": (rr > 0.07) & (rr < 0.22),
             "far": rr > 0.35}
        _MASKS[n] = m
    return m


def _block(x: np.ndarray, nb: int = 32) -> np.ndarray:
    k = x.shape[0] // nb
    return x[: nb * k, : nb * k].reshape(nb, k, nb, k).mean((1, 3))


def cutout_metrics(raw: bytes) -> Optional[Dict[str, float]]:
    """Cheap descriptive statistics of one cutout (256 px DCT-scaled decode, ~10 ms)."""
    try:
        im = Image.open(io.BytesIO(raw))
        im.draft("RGB", (256, 256))
        im = im.convert("RGB")
        a = np.asarray(im)
    except Exception:  # noqa: BLE001
        return None
    n = min(a.shape[0], a.shape[1])
    a = a[:n, :n]
    gim = Image.fromarray(a).convert("L")
    g = np.asarray(gim, dtype=np.float32)
    mf = np.asarray(gim.filter(ImageFilter.MedianFilter(5)), dtype=np.float32)  # stars (<~5 px) removed
    hp = g - np.asarray(gim.filter(ImageFilter.GaussianBlur(6)), dtype=np.float32)  # point-source map
    m = _masks(n)
    med = float(np.median(g))
    sig = float(1.4826 * np.median(np.abs(g - med))) + 0.5  # robust sky noise (never 0)
    mmed = float(np.median(mf))
    msig = float(1.4826 * np.median(np.abs(mf - mmed))) + 0.5
    b = _block(mf)
    hsig = float(1.4826 * np.median(np.abs(hp))) + 0.5
    star = hp > 5.0 * hsig
    n_c, a_c = float(star[m["c20"]].sum()), float(m["c20"].sum())
    dens_out = float(star[m["out"]].mean())
    exp_c = dens_out * a_c
    g32 = _block(g)
    g32_med = float(np.median(g32))
    cc_gal = float((g32[_disk32(0.18)].mean() - g32_med) / (1.4826 * float(np.median(np.abs(g32 - g32_med))) + 0.25))
    return {
        "white": float((a.min(2) >= 253).mean()),
        "black": float((a.max(2) <= 2).mean()),
        "std": float(g.std()),
        "mean": float(g.mean()),
        "neb_rng": float(np.percentile(b, 95) - np.percentile(b, 5)),  # large-scale structure, stars removed
        "neb_std": float(b.std()),
        "grain": float(np.abs(g - mf).mean()),  # pixel-scale noise / crowding (salt-and-pepper unWISE or DECaPS mosaics)
        "cc_gal": cc_gal,
        "cc08": float((mf[m["c08"]].mean() - mmed) / msig),  # compact blob at the centre (GC / PN)
        "cc05": float((mf[m["c05"]].mean() - mmed) / msig),
        "halo": float((mf[m["halo"]].mean() - mf[m["far"]].mean()) / msig),  # extended glow around the target (RN)
        "pk_z": float((n_c - exp_c) / math.sqrt(exp_c + 4.0)),  # star over-density inside the central disk (OC)
        "pk_n": float(star.sum()),
        "colour": float(np.mean(np.abs(a[..., 0].astype(np.float32) - a[..., 2].astype(np.float32)))),
    }


_DISKS: Dict[float, np.ndarray] = {}


def _disk32(radius: float) -> np.ndarray:
    d = _DISKS.get(radius)
    if d is None:
        yy, xx = np.mgrid[0:32, 0:32]
        d = np.hypot(xx - 15.5, yy - 15.5) / 32.0 < radius
        _DISKS[radius] = d
    return d


# Visibility thresholds, tuned on contact-sheet audits of thousands of cutouts (see the module report). All metrics
# are in cutout_metrics(). Per-survey overrides use the key "kind@survey". A view is dropped when ANY check fails,
# except the "any_*" pair, which passes when at least one of the two holds.
GATES: Dict[str, Dict[str, float]] = {
    "gal": {"cc_gal_min": 5.0, "std_min": 6.0},  # a visible galaxy-like concentration at the centre
    "gc": {"cc08_min": 4.0, "std_min": 8.0},  # compact bright blob on a star field
    "oc": {"pk_z_min": 15.0, "std_min": 8.0},  # statistically significant star over-density at the centre
    "hii": {"neb_rng_min": 50.0, "std_min": 8.0},  # extended structure after star removal
    "hii@ps1": {"neb_rng_min": 55.0, "std_min": 8.0},
    "hii@decaps": {"neb_rng_min": 70.0, "grain_max": 30.0, "std_min": 8.0},
    "hii@unwise": {"neb_rng_min": 70.0, "grain_max": 22.0, "std_min": 20.0},  # grain: crowded / saturated speckle
    "rn": {"neb_rng_min": 55.0, "std_min": 7.0},  # extended glow around the illuminating star (not just a bright star)
    "rn@ps1": {"neb_rng_min": 75.0, "std_min": 7.0},
    "snr": {"neb_rng_min": 60.0, "std_min": 12.0},  # Green SNRs are mostly invisible in the optical: be strict
    "snr@ps1": {"neb_rng_min": 70.0, "std_min": 12.0},
    "snr@decaps": {"neb_rng_min": 80.0, "grain_max": 30.0, "std_min": 12.0},
    "snr@unwise": {"neb_rng_min": 100.0, "grain_max": 22.0, "std_min": 25.0},
    "pn": {"halo_min": 1.2, "std_min": 5.0},  # resolved nebula around the centre (PNe are sized by the catalogue)
    "dark": {"neb_rng_min": 35.0, "pk_z_max": -4.0, "std_min": 12.0},  # patch with no stars inside a star field
}


def gate(metrics: Optional[Dict[str, float]], kind: str, survey: str = "") -> str:
    """-> 'ok' or the reason the view is dropped."""
    if metrics is None:
        return "decode"
    if metrics["white"] > 0.005:
        return "footprint"  # solid white = outside the survey (or only partly covered)
    if metrics["black"] > (0.35 if survey == "dss2" else 0.05):  # DSS2 skies are legitimately dark; PS1/DECaPS gaps are exact zeros
        return "masked"
    if metrics["std"] < 3.0:
        return "blank"
    g = GATES.get(f"{kind}@{survey}") or GATES[kind]
    if metrics["std"] < g.get("std_min", 0.0):
        return "empty"
    for key, thr in g.items():
        if key.startswith("any_") or key == "std_min":
            continue
        if key.endswith("_min") and metrics[key[: -len("_min")]] < thr:
            return "empty"
        if key.endswith("_max") and metrics[key[: -len("_max")]] > thr:
            return "empty"
    anys = [(k[len("any_"): -len("_min")], t) for k, t in g.items() if k.startswith("any_")]
    if anys and not any(metrics[k] >= t for k, t in anys):
        return "empty"
    return "ok"


# which surveys render which object
def _decaps_ok(o: Obj) -> bool:
    """DECaPS DR1 footprint (approx.): southern Galactic plane |b| < 10, l in [238, 360) U [0, 6]. The gate catches the rest."""
    if o.dec > 5.0 or abs(_gal_b(o.ra, o.dec)) >= 10.0:
        return False
    l = _gal_l(o.ra, o.dec)
    return l >= 238.0 or l <= 6.0


def plan_views(o: Obj) -> List[Tuple[str, str]]:
    """2-3 DIFFERENT surveys, best first (the first one is the footprint / visibility reference)."""
    ps1 = o.dec > -28.0
    b = abs(_gal_b(o.ra, o.dec))
    sdss = (-5.0 < o.dec < 65.0) and b > 25.0
    ls10 = (-68.0 < o.dec < 30.0) and b > 25.0
    k = o.kind
    # deep optical colour: DECaPS in the southern plane (compact fields only: wide mosaics are full of seams), else PS1
    deep = ([S_DECAPS] if o.fov <= 12.0 else []) if _decaps_ok(o) else ([S_PS1] if ps1 else [])
    if k == "gal":
        extra = [s for s, ok in ((S_SDSS, sdss), (S_PS1, ps1), (S_LS10, ls10)) if ok]
        if len(extra) > 1:  # spread the load / diversity over surveys, deterministic per object
            c = zlib.crc32(o.objid.encode()) % len(extra)
            extra = extra[c:] + extra[:c]
        return [S_DSS2] + (extra[:1] if extra else [S_2MASS])
    if k in ("hii", "snr"):  # NIR (2MASS) shows almost nothing of nebulae: not used
        return [S_DSS2] + ([S_WISE] if o.fov >= 8.0 else []) + deep
    if k == "rn":
        return [S_DSS2] + deep
    if k == "pn":  # DSS2 (1"/px, poor seeing) only when the nebula is big enough to be resolved by it
        big = o.fov >= 1.8
        return deep + ([S_SDSS] if sdss and deep == [S_PS1] else []) + ([S_DSS2] if big or not deep else [])
    if k == "dark":
        return [S_DSS2]
    # clusters
    return [S_DSS2, S_2MASS] + deep[:1]


# the sources
class CatalogSource(Source):
    """One class worth of catalogue objects rendered through hips2fits (group 'cds')."""

    def __init__(self, name: str, cls: str, quota: int, workers: int = 5, seed: int = 11):
        super().__init__(name, cls, GROUP, quota)
        self.workers = min(workers, MAX_HIPS_PARALLEL)
        self.seed = seed
        self.stats: Counter = Counter()
        self._slock = threading.Lock()
        self.kind_cap: Dict[str, int] = {}
        self.kind_ok: Counter = Counter()
        self.metrics_sink = None  # optional callable(obj, survey_short, metrics, verdict) for calibration/audits

    def _bump(self, key: str, n: int = 1) -> None:
        with self._slock:
            self.stats[key] += n

    def _order(self, objs: List[Obj]) -> List[Obj]:
        rng = random.Random(self.seed ^ zlib.crc32(self.name.encode()))
        keyed = [(rng.random() ** (1.0 / max(o.weight, 1e-3)), i) for i, o in enumerate(objs)]  # weighted shuffle
        keyed.sort(reverse=True)
        return [objs[i] for _, i in keyed]

    def _one(self, store: ImageStore, stop: threading.Event, o: Obj) -> None:
        if stop.is_set() or self.full(store):
            return
        cap = self.kind_cap.get(o.kind)
        if cap is not None and self.kind_ok[o.kind] >= cap:
            return
        sk = o.split_key
        views = plan_views(o)
        self._bump("objects")
        saved_any = False
        for vi, (survey, short) in enumerate(views):
            if stop.is_set() or self.full(store):
                break
            uid = f"cds:{short}:{o.cat}:{o.objid}"
            if not store.wants(uid, sk):
                self._bump("skipped_not_wanted")
                if vi == 0:  # same split_key for every view: the whole object is not wanted
                    self._bump("objects_not_wanted")
                    self.stats["objects"] -= 1
                    break
                continue
            self.attempted += 1
            raw = hips_cutout(survey, o.ra, o.dec, o.fov, stop)
            if raw is None:
                self._bump("fetch_error")
                if vi == 0:
                    break  # footprint reference unreachable: don't hammer with the other surveys
                continue
            met = cutout_metrics(raw)
            verdict = gate(met, o.kind, short)
            if self.metrics_sink is not None:
                self.metrics_sink(o, short, met, verdict)
            if verdict != "ok":
                self._bump(f"drop_{verdict}")
                self._bump(f"drop_{verdict}_{short}")
                if vi == 0 and verdict != "footprint":
                    self._bump("objects_dropped_by_gate")
                    break  # the reference view shows nothing usable: the object is dropped entirely
                continue
            res = store.add_raw(self.cls_idx, self.group, uid, raw, split_key=sk)
            self._bump(f"store_{res}")
            if res == "ok":
                saved_any = True
                self._bump(f"ok_{short}")
                with self._slock:
                    self.kind_ok[o.kind] += 1
        if saved_any:
            self._bump("objects_with_images")

    def run(self, store: ImageStore, stop: threading.Event) -> None:
        try:
            objs = _CATALOGUE.get()[self.cls]
            if self.cls == "nebula":
                self.kind_cap["dark"] = max(0, int(self.quota * LDN_FRACTION))
                self.kind_cap["snr"] = max(0, int(self.quota * SNR_FRACTION))
            pool, sem = _bounded_pool(self.workers)
            with pool:
                for o in self._order(objs):
                    if stop.is_set() or self.full(store):
                        break
                    _submit(pool, sem, stop, self._one, store, stop, o)
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)
        finally:
            self.done = True
            log.info("%s finished: accepted=%d error=%s stats=%s", self.name, self.accepted(store), self.error,
                     dict(sorted(self.stats.items())))


def build_catalog_sources(scale: float = 1.0) -> List[Source]:
    """Nebula / star(cluster) / galaxy sources. Quotas are upper bounds in *views*; 16 hips2fits requests max in total."""
    def q(n):
        return max(1, int(round(n * scale)))

    return [
        CatalogSource("cds_nebula", "nebula", q(QUOTA_NEBULA), workers=7),
        CatalogSource("cds_star", "star", q(QUOTA_STAR), workers=4),
        CatalogSource("cds_galaxy", "galaxy", q(QUOTA_GALAXY), workers=5),
    ]
