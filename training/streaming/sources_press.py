"""Press-release / outreach image sources (streamed straight into the ImageStore, RAM only).

Groups
------
"press"  ESA/Hubble, ESO, ESA/Webb, NOIRLab (Djangoplicity archives with AVM metadata, CC BY 4.0),
         Chandra photo album (HTML) and NASA Science posts (WordPress REST, science.nasa.gov uploads).
"apod"   Astronomy Picture of the Day: Hugging Face daphneblum/APOD + APODV2 (256 px thumbnails with a
         multi-label taxonomy) and, only when enabled, the science.nasa.gov WordPress APOD articles.
"gz"     Galaxy Zoo Hubble / CANDELS (mwalmsley/gz_hubble, gz_candels): HST galaxy cutouts, class galaxy.

All three groups except "gz" are *curated* groups in the store (strong near-duplicate check + brightness
gate), so the same picture republished by two archives is dropped before it can land on both sides of the
train/val split.

Politeness: User-Agent = sources.USER_AGENT, <= 3 parallel requests per host for listing/JSON pages (with a
small gap between request starts), <= 8 for image CDNs (hosts that serve both pages and images share one
limit of 3), exponential back-off, only the reduced renditions (<= ~1300 px) are ever requested and every
image download is capped at MAX_IMG_BYTES. Astrobin is never used (robots.txt forbids AI training).

Robots note: ``assets.science.nasa.gov`` serves ``Disallow: /`` for every user agent. Every source that
needs that host (APOD WordPress articles; NASA Science posts whose featured image is a dynamicimage /
content/dam rendition) is therefore OFF unless ``ALLOW_NASA_ASSETS_CDN`` is set to True explicitly.

uids: djp:{site}:{id}  chandra:{slug}  nasasci:{id}  apodwp:{date}  apodhf:{md5[:16]}  gz:{dataset}:{id}
split_key is the uid (each picture is independent).
"""

from __future__ import annotations

import hashlib
import html
import math
import random
import re
import threading
import time
from collections import Counter, defaultdict
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple
from urllib.parse import urljoin, urlsplit

import requests

from . import CLASS_TO_IDX
from .sources import Source, _bounded_pool, _retry_after, _submit, http_get, http_json, session
from .store import ImageStore

# Set to True only after deciding that fetching from assets.science.nasa.gov is acceptable despite its
# blanket "Disallow: /" robots.txt. Left False: APOD WP is not built and NASA Science only uses the
# science.nasa.gov/wp-content/uploads images.
ALLOW_NASA_ASSETS_CDN = False

MAX_IMG_BYTES = 6_000_000  # reduced renditions are 0.1-1 MB; anything bigger is not what we asked for
PAGE_PER_HOST = 3
IMG_PER_HOST = 8
_SHARED_HOSTS = {"science.nasa.gov", "chandra.harvard.edu"}  # pages and images on one host: one limit of 3

_sems: Dict[str, threading.BoundedSemaphore] = {}
_sems_lock = threading.Lock()
_gap_lock = threading.Lock()
_last_start: Dict[str, float] = {}


def _host(url: str) -> str:
    return urlsplit(url).netloc.lower()


def _sem(url: str, kind: str) -> threading.BoundedSemaphore:
    host = _host(url)
    if host in _SHARED_HOSTS:
        key, limit = host, PAGE_PER_HOST
    elif kind == "img":
        key, limit = "img:" + host, IMG_PER_HOST
    else:
        key, limit = "page:" + host, PAGE_PER_HOST
    with _sems_lock:
        if key not in _sems:
            _sems[key] = threading.BoundedSemaphore(limit)
        return _sems[key]


def _page_gap(url: str, gap: float = 0.3) -> None:
    """At least ``gap`` seconds between the *starts* of two listing requests to the same host."""
    host = _host(url)
    with _gap_lock:
        wait = _last_start.get(host, 0.0) + gap - time.time()
        _last_start[host] = time.time() + max(wait, 0.0)
    if wait > 0:
        time.sleep(wait)


def _get_page(url: str, **kw):
    """Politely fetch a listing/HTML/JSON page. Returns the Response or None."""
    with _sem(url, "page"):
        _page_gap(url)
        return http_get(url, timeout=kw.pop("timeout", 120), tries=kw.pop("tries", 3), **kw)


def _get_json(url: str, **kw):
    r = _get_page(url, **kw)
    if r is None:
        return None
    try:
        return r.json()
    except ValueError:
        return None


def _get_image(url: str, tries: int = 3) -> Tuple[Optional[bytes], str]:
    """Download one reduced image (RAM only). Returns (bytes, "ok") or (None, reason)."""
    sem = _sem(url, "img")
    delay = 1.0
    why = "fail"
    for _ in range(tries):
        retry_sleep = 0.0
        try:
            with sem:
                r = session().get(url, timeout=(15, 60), stream=True)
                try:
                    if r.status_code == 200:
                        cl = r.headers.get("Content-Length")
                        if cl and cl.isdigit() and int(cl) > MAX_IMG_BYTES:
                            return None, "too_big"
                        buf = bytearray()
                        for chunk in r.iter_content(65536):
                            buf += chunk
                            if len(buf) > MAX_IMG_BYTES:
                                return None, "too_big"
                        return (bytes(buf), "ok") if len(buf) > 2000 else (None, "tiny")
                    if r.status_code in (403, 404, 410):
                        return None, f"http{r.status_code}"
                    if r.status_code == 429:
                        retry_sleep = _retry_after(r.headers.get("Retry-After"), delay * 2)
                    why = f"http{r.status_code}"
                finally:
                    r.close()
        except requests.RequestException:
            why = "net"
        time.sleep(max(delay, retry_sleep))
        delay = min(delay * 2, 20)
    return None, why


def _clean(s):
    """The Djangoplicity JSON carries python-repr artefacts: b'...' with \\xe2\\x80\\x94 escapes."""
    if not isinstance(s, str):
        return s
    m = re.match(r"^b(['\"])(.*)\1$", s, re.S)
    if m:
        s = m.group(2)
        try:
            s = s.encode("latin-1", "backslashreplace").decode("unicode_escape").encode("latin-1").decode("utf-8")
        except Exception:  # noqa: BLE001
            pass
    return s


def _strip_html(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


#  base class
class _PressBase(Source):
    """Multi-class source (like ESASource): class decided per item, ``full`` is always False and the
    quota is enforced on ``n_ok`` (images this source got accepted)."""

    def __init__(self, name: str, group: str, quota: int, workers: int, class_caps: Optional[Dict[str, int]] = None):
        super().__init__(name, "galaxy", group, max(1, int(quota)))
        self.workers = workers
        self.class_caps = class_caps or {}
        self.n_by_class: Dict[str, int] = {}
        self.n_ok = 0
        self.stats: Counter = Counter()  # add_raw status / download failure reasons
        self.n_candidates = 0  # items that passed the label rules (before wants / download)
        self._lock = threading.Lock()

    def full(self, store):  # never "full": the class is decided per item
        return False

    def _reached(self) -> bool:
        return self.n_ok >= self.quota

    def _cap_hit(self, cls: str) -> bool:
        cap = self.class_caps.get(cls)
        return cap is not None and self.n_by_class.get(cls, 0) >= cap

    def _ingest(self, store: ImageStore, cls: str, uid: str, raw: bytes) -> str:
        st = store.add_raw(CLASS_TO_IDX[cls], self.group, uid, raw)
        with self._lock:
            self.stats[st] += 1
            if st == "ok":
                self.n_ok += 1
                self.n_by_class[cls] = self.n_by_class.get(cls, 0) + 1
        return st

    def _download_item(self, store: ImageStore, stop: threading.Event, cls: str, uid: str, url: str) -> None:
        if stop.is_set() or self._reached() or self._cap_hit(cls):
            return
        if not store.wants(uid):  # evaluation mode: only the held-out ~5 % is ever downloaded
            self.stats["skipped_not_val"] += 1
            return
        self.attempted += 1
        raw, why = _get_image(url)
        if raw is None:
            with self._lock:
                self.stats[f"dl_{why}"] += 1
            return
        self._ingest(store, cls, uid, raw)


# Djangoplicity
# ESA/Hubble, ESA/Webb, ESO and NOIRLab share one CMS: <base>/images/archive/category/<cat>/json/[page|list]/N/
# returns 100 records with full AVM metadata (CC BY 4.0).
DJP = {
    "esahubble": dict(base="https://esahubble.org", pager="page",
                      cats={"galaxies": 1888, "nebulae": 711, "starclusters": 314, "stars": 621, "solarsystem": 841, "blackholes": 198}),
    "eso": dict(base="https://www.eso.org/public", pager="list",
                cats={"galaxies": 725, "nebulae": 591, "starclusters": 204, "stars": 818, "solarsystem": 595, "blackholes": 189}),
    "esawebb": dict(base="https://esawebb.org", pager="page",
                    cats={"galaxies": 275, "nebulae": 132, "stars": 105, "solarsystem": 60, "quasarsblackholes": 4}),
    "noirlab": dict(base="https://noirlab.edu/public", pager="page",
                    cats={"galaxies": 750, "nebulae": 436, "starclusters": 156, "stars": 365, "solarsystem": 408, "blackholes": 69}),
}
OK_TYPES = {"Observation", "Planetary", "Photographic"}  # drops Artwork, Chart, Collage, Simulation, ...
PLANET_RE = re.compile(r"\b(Mercury|Venus|Mars|Jupiter|Saturn|Uranus|Neptune|Pluto|Titan|Europa|Io|Enceladus|Ganymede|Callisto|Triton|Charon|Ceres|Vesta|Rhea|Dione|Mimas|Tethys|Iapetus)\b")
BAD_TITLE = re.compile(
    r"\b(unlabell?ed|labell?ed|annotated|compass|chart|spectrum|spectra|diagram|comparison|artist|illustration|"
    r"ground-based|instrument|telescope dome|observatory|crew|team|first light|trails?|fringes|Lyman|sample galaxy|"
    r"full disk|the Sun|solar|eclipse|sunset|Milky Way over|panorama)\b", re.I)


def avm_classes(codes) -> set:
    """AVM Subject.Category (A solar system, B Milky Way, C local universe, D distant universe)."""
    out = set()
    for c in codes or []:
        if c.startswith("B.4"):
            out.add("nebula")
        elif c.startswith("B.3.6.4"):
            out.add("star")  # star clusters
        elif re.match(r"[CD]\.5\.3\.2", c):
            out.add("quasar_agn")
        elif re.match(r"[CD]\.5\.[12]", c) or c in ("C.5", "D.5"):
            out.add("galaxy")
        elif c.startswith("B.3"):
            out.add("star")
        elif c.startswith("A.1"):
            out.add("planet")
    return out


CLUSTER_CODE = re.compile(r"^[A-E]\.3\.6\.4")  # AVM star clusters (some archives mistype the leading letter)
SUPERNOVA_CODE = re.compile(r"^[A-E]\.3\.1\.8")
STAR_OK = re.compile(r"cluster|globular|star[- ]field|stellar (field|population|swarm)|star-studded|swarm|\bstars\b|"
                     r"pleiades|\bM ?\d{1,3}\b|messier|omega centauri|terzan|tucanae|palomar \d", re.I)
STAR_BAD = re.compile(r"supernova|\bSN ?\d|\bjet|bow shock|protostar|nebula|remnant|binary|planet|fomalhaut|\bdisk|\bdisc|"
                      r"outburst|\bnova\b|\bGOODS\b|deep field", re.I)
PLANET_BAD = re.compile(r"\b(over|above|conjunction|dance|party|transit|map|spectral|fingerprint|orbital|orbit|view from|mirror|"
                        r"astronaut|landing|apollo|desert|telescope|observatory|site|portrait)\b", re.I)


def djp_label(rec: dict, cats: set) -> Optional[str]:
    """Class of one Djangoplicity record, or None when ambiguous / not a plain observation."""
    typ = rec.get("Type")
    if typ not in OK_TYPES:
        return None
    title = _clean(rec.get("Title")) or ""
    if BAD_TITLE.search(title):
        return None
    codes = rec.get("Subject.Category") or []
    avm = avm_classes(codes)
    if any(re.match(r"[CD]\.5\.3\.2\.1", c) for c in codes):
        return "quasar"  # AVM leaf 'Quasar'
    labs = set()
    if "nebulae" in cats:
        labs.add("nebula")
    if "galaxies" in cats:
        labs.add("galaxy")
    if "starclusters" in cats:
        labs.add("star")
    if "stars" in cats and not ({"nebulae", "galaxies"} & cats) and not (avm & {"nebula", "galaxy", "quasar_agn"}) \
            and (not avm or "star" in avm):
        labs.add("star")
    if "solarsystem" in cats and (avm == {"planet"} or (not codes and PLANET_RE.search(title))):
        labs.add("planet")
    if len(labs) != 1:
        return None  # ambiguous multi-category items are dropped
    lab = labs.pop()
    # AVM cross-check (tightening): drop items where the curators' own subject code names another class.
    # A galaxy whose AVM says AGN/quasar stays a galaxy.
    if avm and lab not in avm and not (lab == "galaxy" and avm <= {"quasar_agn", "galaxy"}):
        return None
    # Type tightening (visual audit): 'Photographic' = astrophotography / night-sky scenery with observatories,
    # landscapes, constellation sky charts -> only wide-field nebula photographs are kept; 'Planetary' = planets only.
    if typ == "Photographic" and lab != "nebula":
        return None
    if typ == "Planetary" and lab != "planet":
        return None
    if lab == "planet" and PLANET_BAD.search(title):
        return None
    if lab == "star":
        names = " ".join(str(n) for n in (rec.get("Subject.Name") or []))
        if any(SUPERNOVA_CODE.match(c) for c in codes) or STAR_BAD.search(title):
            return None
        if not (any(CLUSTER_CODE.match(c) for c in codes) or STAR_OK.search(title + " " + names)):
            return None  # the project's 'star' class is clusters / star fields, not single stars or sky charts
    return lab


class DjangoplicitySource(_PressBase):
    """One Djangoplicity archive. Phase 1 lists every category page (<= 3 parallel), phase 2 downloads the
    reduced 'screen' rendition (~1280 px) of the items that got exactly one class."""

    def __init__(self, name: str, site: str, quota: int, workers: int = 6, max_pages: Optional[int] = None):
        super().__init__(name, "press", quota, workers)
        self.site, self.max_pages = site, max_pages
        self.n_records = 0

    def _page(self, cat: str, page: int, stop) -> list:
        if stop.is_set():
            return []
        cfg = DJP[self.site]
        b = cfg["base"]
        url = f"{b}/images/archive/category/{cat}/json/" if page == 1 else f"{b}/images/archive/category/{cat}/json/{cfg['pager']}/{page}/"
        j = _get_json(url)
        return j if isinstance(j, list) else []

    def crawl(self, stop: threading.Event) -> List[Tuple[str, str, str, str]]:
        cfg = DJP[self.site]
        jobs = [(c, p) for c, n in cfg["cats"].items() for p in range(1, math.ceil(n / 100) + 3)]  # +2 pages slack
        if self.max_pages:
            jobs = [(c, p) for c, p in jobs if p <= self.max_pages]
        recs: Dict[str, dict] = {}
        cats: Dict[str, set] = defaultdict(set)
        pool, sem = _bounded_pool(PAGE_PER_HOST)
        with pool:
            futs = []
            for c, p in jobs:
                f = _submit(pool, sem, stop, self._page, c, p, stop)
                if f is None:
                    break
                futs.append((c, f))
            for c, f in futs:
                for rec in f.result():
                    rid = rec.get("ResourceID")
                    if rid:
                        recs.setdefault(rid, rec)
                        cats[rid].add(c)
        self.n_records = len(recs)
        out = []
        for rid, rec in recs.items():
            lab = djp_label(rec, cats[rid])
            if not lab:
                continue
            small = next((x["URL"] for x in rec.get("Resources", []) if x.get("ResourceType") == "Small"), None)
            if not small:  # 'Small' == the 'screen' variant, 1280 px wide
                continue
            out.append((lab, f"djp:{self.site}:{rid}", small, _clean(rec.get("Title")) or ""))
        return out

    def run(self, store, stop):
        try:
            cands = self.crawl(stop)
            random.Random(f"djp-{self.site}").shuffle(cands)  # a quota < everything is a random subset
            self.n_candidates = len(cands)
            pool, sem = _bounded_pool(self.workers)
            with pool:
                for lab, uid, url, _t in cands:
                    if stop.is_set() or self._reached():
                        break
                    _submit(pool, sem, stop, self._download_item, store, stop, lab, uid, url)
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)
        finally:
            self.done = True


# Chandra
CH = "https://chandra.harvard.edu"
# stars / whitedwarf_pne are scanned (a page listed there AND elsewhere is ambiguous) but never used: visual audit showed
# single X-ray stars, white dwarfs and Mira tails, not star clusters / nebulae.
CH_CAT = {"quasars": "quasar", "galaxies": "galaxy", "snr": "nebula", "whitedwarf_pne": None, "stars": None}
CH_ILLU_PAGE = re.compile(r"Illustration:|artist.s (illustration|concept|impression|rendering)|\bsimulation", re.I)
CH_BAD_IMG = re.compile(r"illus|artist|concept|spectr|chart|plot|graph|_still|_(?:\d{2}|100|115|150|200)\.jpg$|_sm\.jpg|logo")
CH_BAD_ALT = re.compile(r"illustration|artist|concept|animation|simulation|spectrum|chart|plot|graph|diagram|poster", re.I)


class ChandraSource(_PressBase):
    """Chandra photo album: pages that appear in exactly one mappable category."""

    def __init__(self, name: str, quota: int, workers: int = 3):
        super().__init__(name, "press", quota, workers)

    @staticmethod
    def _img_url(href: str) -> Tuple[Optional[str], str]:
        """First content image of a photo page (names are not uniform: *_525.jpg, <slug>.jpg, ... 420-864 px).
        Pages whose credits/text mention an illustration or simulation are rejected (the picture is then a graphic)."""
        r = _get_page(CH + href, timeout=60)
        if r is None:
            return None, "no_img_url"
        if CH_ILLU_PAGE.search(r.text):
            return None, "illustration"
        srcs = re.findall(r'src="([^"]+\.jpg)"', r.text)
        srcs = [u for u in srcs if "/graphics/" not in u and "_thm" not in u and "thm100" not in u and "_115" not in u
                and "podcasts" not in u and "icon" not in u and not CH_BAD_IMG.search(u)]
        return (urljoin(CH + href, srcs[0]), "ok") if srcs else (None, "no_img_url")

    def _one(self, store, stop, href: str, lab: str, alt: str) -> None:
        if stop.is_set() or self._reached():
            return
        uid = "chandra:" + href.strip("/").removeprefix("photo/")
        if not store.wants(uid):
            self.stats["skipped_not_val"] += 1
            return
        url, why0 = self._img_url(href)
        if not url:
            with self._lock:
                self.stats[why0] += 1
            return
        self.attempted += 1
        raw, why = _get_image(url)
        if raw is None:
            with self._lock:
                self.stats[f"dl_{why}"] += 1
            return
        self._ingest(store, lab, uid, raw)

    def run(self, store, stop):
        try:
            seen: Dict[str, list] = {}
            for cat, lab in CH_CAT.items():
                r = _get_page(f"{CH}/photo/category/{cat}.html", timeout=60)
                if r is None:
                    continue
                for href, alt in re.findall(r'<a href="(/photo/\d{4}/[^"]+/)">\s*<img src="[^"]+"[^>]*alt="([^"]*)"', r.text):
                    seen.setdefault(href, [set(), alt])[0].add(lab)
            cands = [(h, next(iter(v[0])), re.sub(r"^Photo of ", "", v[1])) for h, v in seen.items()
                     if len(v[0]) == 1 and None not in v[0] and not CH_BAD_ALT.search(v[1])]
            random.Random("chandra").shuffle(cands)
            self.n_candidates = len(cands)
            pool, sem = _bounded_pool(self.workers)
            with pool:
                for href, lab, alt in cands:
                    if stop.is_set() or self._reached():
                        break
                    _submit(pool, sem, stop, self._one, store, stop, href, lab, alt)
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)
        finally:
            self.done = True


# WordPress REST
def _wp_pages(url: str, params: dict, stop: threading.Event, max_pages: int = 200) -> Iterator[list]:
    """Yield the JSON list of every page of a WP REST collection (stops at X-WP-TotalPages)."""
    page, total = 1, None
    while page <= max_pages and (total is None or page <= total):
        if stop.is_set():
            return
        r = _get_page(url, params={**params, "page": page}, timeout=90)
        if r is None:
            return
        if total is None:
            try:
                total = int(r.headers.get("X-WP-TotalPages", "1"))
            except ValueError:
                total = 1
        try:
            data = r.json()
        except ValueError:
            return
        if not isinstance(data, list) or not data:
            return
        yield data
        page += 1


# NASA Science posts (taxonomy ids of science.nasa.gov categories) -> class
NS = "https://science.nasa.gov/wp-json/wp/v2"
NS_CATS = {3473: "quasar", 3467: "quasar", 5387: "star", 6462: "star", 6463: "star", 1950: "planet",
           6456: "nebula", 5385: "nebula", 6459: "nebula", 2036: "nebula",
           3475: "galaxy", 3470: "galaxy", 6454: "galaxy", 2025: "galaxy"}
NS_ILLU = re.compile(r"artist|illustration|concept|infographic|annotat|diagram|animation|simulation|visuali[sz]ation|rendering|"
                     r"chart|graph|spectrum|\bvideo\b|time-?lapse|podcast|\bmap\b|poster|comparison", re.I)
# per-class vocabulary: a post is accepted only when its (single) class is named in the title or excerpt and no
# other class is named in the title.
NS_EVIDENCE = {
    "quasar": re.compile(r"quasar|blazar|active galactic|\bAGN\b|radio galax|seyfert|supermassive black hole|3C ?273", re.I),
    "galaxy": re.compile(r"galax|andromeda|whirlpool|sombrero|spiral|\bM ?\d{2,3}\b|\bNGC ?\d+", re.I),
    "nebula": re.compile(r"nebula|supernova remnant|star-forming (region|cloud)|stellar nurser|H ?II|pillars of creation|molecular cloud|dust cloud|cosmic cliffs", re.I),
    "star": re.compile(r"globular|star cluster|open cluster|stellar cluster|pleiades|omega centauri|star-studded|\bcluster\b", re.I),
    "planet": re.compile(r"\b(mercury|venus|mars|jupiter|saturn|uranus|neptune|pluto|titan|europa|enceladus|ganymede|callisto|io|triton|charon|ceres|vesta|rhea|dione|mimas|tethys|iapetus)\b|\bplanet\b", re.I),
}
NS_PLANET_NOT = re.compile(r"exoplanet|earth|\bsun\b|solar|eclipse|moon|aurora|hurricane|storm on earth|rover|lander|\bhelicopter\b", re.I)


def ns_label(cat_ids: Iterable[int], title: str, excerpt: str) -> Optional[str]:
    classes = {NS_CATS[c] for c in cat_ids if c in NS_CATS}
    if not classes:
        return None
    in_title = {k for k, rx in NS_EVIDENCE.items() if rx.search(title)}
    if len(classes) > 1:
        classes &= in_title
        if len(classes) != 1:
            return None
    cls = next(iter(classes))
    if in_title - {cls} - ({"galaxy"} if cls == "quasar" else set()):  # title names another class -> ambiguous
        return None
    if not (NS_EVIDENCE[cls].search(title) or NS_EVIDENCE[cls].search(excerpt)):
        return None
    if cls == "planet" and NS_PLANET_NOT.search(title):
        return None
    return cls


def ns_image_url(src: str, size: int = 800) -> Optional[str]:
    """Reduced rendition URL of a NASA Science featured image, or None when the host is not allowed."""
    if "/wp-content/uploads/" in src and _host(src) == "science.nasa.gov":
        return src.split("?")[0] + f"?w={size}"  # originals can be > 5 MB
    if not ALLOW_NASA_ASSETS_CDN:
        return None
    if "/dynamicimage/" in src:
        return src.split("?")[0] + f"?w={size}&h={size}&fit=clip"
    if "/content/dam/" in src:
        return re.sub(r"/renditions/.*$", "/renditions/cq5dam.web.1280.1280.jpeg", src)
    return None


class NASAScienceSource(_PressBase):
    """science.nasa.gov posts filed under astronomy-object categories, featured image only."""

    def __init__(self, name: str, quota: int, workers: int = 3):
        super().__init__(name, "press", quota, workers)

    def run(self, store, stop):
        try:
            seen = set()
            pool, sem = _bounded_pool(self.workers)
            with pool:
                for cid in NS_CATS:
                    for page in _wp_pages(f"{NS}/posts", dict(categories=cid, per_page=50, _embed="wp:featuredmedia",
                                                              _fields="id,title,excerpt,categories,_links,_embedded"), stop):
                        for x in page:
                            if x["id"] in seen:
                                continue
                            seen.add(x["id"])
                            if stop.is_set() or self._reached():
                                return
                            fm = ((x.get("_embedded") or {}).get("wp:featuredmedia") or [{}])[0]
                            src = fm.get("source_url") or ""
                            alt = (fm.get("alt_text") or "") + " " + _strip_html((fm.get("caption") or {}).get("rendered") or "")
                            title = html.unescape(x["title"]["rendered"])
                            if not src or NS_ILLU.search(alt) or NS_ILLU.search(title):
                                continue
                            lab = ns_label(x.get("categories") or [], title, _strip_html(x["excerpt"]["rendered"]))
                            url = ns_image_url(src)
                            if not lab or not url:
                                continue
                            self.n_candidates += 1
                            _submit(pool, sem, stop, self._download_item, store, stop, lab, f"nasasci:{x['id']}", url)
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)
        finally:
            self.done = True


# APOD (WordPress)
APOD_CAT = 22766  # category 'APOD' of image-article on science.nasa.gov
APOD_RULES = [  # ordered: the first title match wins
    ("quasar", re.compile(r"\b(quasar|blazar|active galactic|radio galax|BL Lac)", re.I)),
    ("star", re.compile(r"\b(star cluster|globular|open cluster|Pleiades|Omega Centauri|47 Tuc|Hyades|Beehive)", re.I)),
    ("nebula", re.compile(r"\b(nebula|nebulae|supernova remnant|HII region|molecular cloud|dark cloud|Pillars of Creation)", re.I)),
    ("galaxy", re.compile(r"\b(galaxy|galaxies|Andromeda|Whirlpool|Sombrero|Magellanic|Antennae)", re.I)),
    ("planet", re.compile(r"\b(Mars|Jupiter|Saturn|Venus|Mercury|Neptune|Uranus|Pluto|Titan|Europa|Enceladus|Ganymede|Callisto|Triton|Charon|Ceres|Vesta)\b")),
]
APOD_NEG = re.compile(
    r"\b(Moon|meteor|aurora|eclipse|comet|sunset|sunrise|rainbow|illustration|artist|ISS|transit|conjunction|occultation|"
    r"over|above|behind|panorama|timelapse|animation|simulation|map|diagram)\b", re.I)


def apod_wp_label(title: str) -> Optional[str]:
    lab = next((l for l, p in APOD_RULES if p.search(title)), None)
    if not lab or APOD_NEG.search(title):
        return None
    # a title that names two classes ("Galaxy and Nebula") is ambiguous
    if sum(1 for l, p in APOD_RULES if p.search(title)) > 1 and lab != "quasar":
        return None
    return lab


class APODWPSource(_PressBase):
    """APOD articles on science.nasa.gov (strict title rules). Needs assets.science.nasa.gov, which robots.txt
    disallows: only built when ALLOW_NASA_ASSETS_CDN is True."""

    def __init__(self, name: str, quota: int, planet_cap: int, workers: int = 3, size: int = 800):
        super().__init__(name, "apod", quota, workers, class_caps={"planet": planet_cap})
        self.size = size

    def run(self, store, stop):
        try:
            if not ALLOW_NASA_ASSETS_CDN:
                self.error = "disabled: assets.science.nasa.gov robots.txt is Disallow: / (ALLOW_NASA_ASSETS_CDN=False)"
                return
            pool, sem = _bounded_pool(self.workers)
            with pool:
                for page in _wp_pages(f"{NS}/image-article", dict(categories=APOD_CAT, per_page=100, orderby="date", order="desc",
                                                                  _fields="id,slug,date,title,content"), stop):
                    for x in page:
                        if stop.is_set() or self._reached():
                            return
                        title = html.unescape(re.sub(r"^APOD:\s*\d{4} \w+ \d+\s*[–-]\s*", "", html.unescape(x["title"]["rendered"])))
                        lab = apod_wp_label(title)
                        if not lab or self._cap_hit(lab):
                            continue
                        m = re.search(r'<img[^>]+src="(https://assets\.science\.nasa\.gov/dynamicimage/assets/science/cds/apod/[^"?]+)',
                                      x["content"]["rendered"])
                        if not m:  # video day or missing image
                            continue
                        self.n_candidates += 1
                        uid = "apodwp:" + str(x.get("date", ""))[:10]
                        _submit(pool, sem, stop, self._download_item, store, stop, lab, uid,
                                f"{m.group(1)}?w={self.size}&h={self.size}&fit=clip")
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)
        finally:
            self.done = True


# Hugging Face
_hf_tls = threading.local()


def _hf_parquet(path: str):
    """Per-thread ParquetFile (a file handle is not thread safe)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    cache = getattr(_hf_tls, "pf", None)
    if cache is None:
        cache = _hf_tls.pf = {}
    if path not in cache:
        if len(cache) > 6:
            cache.clear()
        cache[path] = pq.ParquetFile(HfFileSystem().open(path, "rb"))
    return cache[path]


_APOD_BAD_NEB = {"galaxy", "galaxy_cluster", "planet", "moon", "earth_observation", "spacecraft", "solar_phenomena",
                 "comet", "asteroid", "astronaut", "meteor", "sun", "aurora", "volcano", "crater", "lunar_eclipse",
                 "meteor_shower", "telescope", "cloud", "mountain", "black_hole"}


def apod_class(labels) -> Optional[str]:
    """Single-class rule on the daphneblum multi-label taxonomy."""
    L = set(labels or [])
    if "nebula" in L and not (L & _APOD_BAD_NEB) and "star_cluster" not in L:
        return "nebula"  # nebula, nebula+star
    if L <= {"star_cluster", "star"} and "star_cluster" in L:
        return "star"  # the project's 'star' class = clusters / star fields
    if L == {"planet"}:
        return "planet"
    if L == {"galaxy"}:
        return "galaxy"
    if "quasar" in L and not (L & {"planet", "moon", "nebula"}):
        return "quasar"  # ~7 rows
    return None


class APODHFSource(_PressBase):
    """daphneblum/APOD or APODV2 (256 px APOD thumbnails; ~100 row groups of ~100 rows)."""

    def __init__(self, name: str, version: str, quota: int, workers: int = 3, class_caps: Optional[Dict[str, int]] = None):
        super().__init__(name, "apod", quota, workers, class_caps=class_caps)
        self.version = version
        self._seen_rows = 0  # candidate rows enumerated, independent of the store (same set in only_val mode)

    def _row_group(self, store, stop, path: str, gi: int) -> None:
        if stop.is_set() or self._seen_rows >= self.quota * 1.15:
            return
        try:
            tb = _hf_parquet(path).read_row_group(gi, columns=["image", "labels", "label_confidence"])
            ims, labs = tb.column("image").to_pylist(), tb.column("labels").to_pylist()
            conf = tb.column("label_confidence").to_pylist()
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)
            return
        for im, lab, cf in zip(ims, labs, conf):
            if stop.is_set() or self._reached():
                return
            cls = apod_class(lab) if cf == "high" else None  # medium/low confidence rows (2 %) are skipped
            if cls is None or not im or not im.get("bytes") or self._cap_hit(cls):
                continue
            with self._lock:
                self._seen_rows += 1
                self.n_candidates += 1
            uid = "apodhf:" + hashlib.md5(im["bytes"]).hexdigest()[:16]  # content hash: exact-duplicate safe
            if not store.wants(uid):  # (the row group had to be read to know the hash; nothing is stored)
                self.stats["skipped_not_val"] += 1
                continue
            self.attempted += 1
            self._ingest(store, cls, uid, im["bytes"])

    def run(self, store, stop):
        try:
            path = f"datasets/daphneblum/{self.version}/data/train-00000-of-00001.parquet"
            n = _hf_parquet(path).metadata.num_row_groups
            groups = list(range(n))
            random.Random(f"apodhf-{self.version}").shuffle(groups)
            pool, sem = _bounded_pool(self.workers)
            with pool:
                for gi in groups:
                    if stop.is_set() or self._reached() or self._seen_rows >= self.quota * 1.15:
                        break
                    _submit(pool, sem, stop, self._row_group, store, stop, path, gi)
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)
        finally:
            self.done = True


class GZSource(_PressBase):
    """Galaxy Zoo Hubble / CANDELS cutouts (HST, class galaxy). Row groups are sampled across *all* shards so
    that the ``quota`` images come from many different parts of the survey; the sample is a fixed function of
    the dataset (same candidate set in only_val mode). The images must be read to be seen: ``wants`` is applied
    per row after the row group came in."""

    ROWS_PER_RG = 100  # measured: 100 rows/row group (gz_hubble 12,860/129; gz_candels 3,498/35)

    # artifact-fraction ceiling (volunteers' "star/artifact" vote) and the measured share of rows that pass it:
    # gz_hubble 0.25 -> 88 %, gz_candels (noisier, median 0.38) 0.40 -> ~55 %
    FILTER = {"gz_hubble": (0.25, 0.88), "gz_candels": (0.40, 0.55)}

    def __init__(self, name: str, dataset: str, quota: int, workers: int = 3):
        super().__init__(name, "gz", quota, workers)
        self.dataset = dataset
        self.short = dataset.replace("gz_", "")
        self.max_artifact, self.pass_rate = self.FILTER.get(dataset, (0.3, 0.7))
        self.cls_idx = CLASS_TO_IDX["galaxy"]

    def _shard(self, store, stop, path: str, rng_seed: str, per_shard: int) -> None:
        if stop.is_set():
            return
        try:
            pf = _hf_parquet(path)
            names = pf.schema_arrow.names
            art = f"smooth-or-featured-{self.short}_artifact_fraction"
            cols = [c for c in ("image", "id_str", art) if c in names]
            groups = list(range(pf.metadata.num_row_groups))
            random.Random(rng_seed).shuffle(groups)
            for gi in groups[:per_shard]:
                if stop.is_set() or self._reached():
                    return
                d = pf.read_row_group(gi, columns=cols).to_pydict()
                for k, (im, i) in enumerate(zip(d["image"], d["id_str"])):
                    if stop.is_set() or self._reached():
                        return
                    if art in d and (d[art][k] is None or d[art][k] > self.max_artifact):
                        self.stats["artifact"] += 1
                        continue
                    if not im or not im.get("bytes"):
                        continue
                    self.n_candidates += 1
                    uid = f"gz:{self.dataset}:{i}"
                    if not store.wants(uid):
                        self.stats["skipped_not_val"] += 1
                        continue
                    self.attempted += 1
                    self._ingest(store, "galaxy", uid, im["bytes"])
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)

    def run(self, store, stop):
        try:
            from huggingface_hub import HfFileSystem

            root = f"datasets/mwalmsley/{self.dataset}/data"
            files = sorted(p for p in HfFileSystem().ls(root, detail=False) if p.endswith(".parquet"))
            per_shard = max(1, math.ceil(self.quota * 1.25 / (self.ROWS_PER_RG * self.pass_rate) / max(1, len(files))))
            pool, sem = _bounded_pool(self.workers)
            with pool:
                for p in files:
                    if stop.is_set() or self._reached():
                        break
                    _submit(pool, sem, stop, self._shard, store, stop, p, f"{self.dataset}:{p}", per_shard)
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)
        finally:
            self.done = True


# recipe
def build_press_sources(scale: float = 1.0, include_apod: bool = True) -> List[Source]:
    """Press / APOD / Galaxy-Zoo sources. Caps are upper bounds (take everything available, except gz and the
    APOD-WP planet class); all are multiplied by ``scale``. ``include_apod=False`` drops the "apod" group.

    With ``scale <= 0.1`` the Djangoplicity listing is limited to the first 2 pages of every category (quick
    runs): cross-category conflicts are then only detected among those pages (the AVM cross-check still applies).
    """
    s = max(0.0, float(scale))

    def q(n: int) -> int:
        return max(1, int(round(n * s)))

    crawl = None if s > 0.1 else 2
    out: List[Source] = [
        DjangoplicitySource("press_esahubble", "esahubble", q(3200), workers=6, max_pages=crawl),
        DjangoplicitySource("press_eso", "eso", q(1900), workers=6, max_pages=crawl),
        DjangoplicitySource("press_esawebb", "esawebb", q(450), workers=6, max_pages=crawl),
        DjangoplicitySource("press_noirlab", "noirlab", q(1400), workers=6, max_pages=crawl),
        ChandraSource("press_chandra", q(500)),
        NASAScienceSource("press_nasa_science", q(1500)),
    ]
    if include_apod:
        out.append(APODHFSource("apod_hf_v1", "APOD", q(10_400)))
        out.append(APODHFSource("apod_hf_v2", "APODV2", q(9_900)))
        if ALLOW_NASA_ASSETS_CDN:
            out.append(APODWPSource("apod_wp", q(9_000), planet_cap=q(1500)))
    out.append(GZSource("gz_hubble", "gz_hubble", q(3000)))
    out.append(GZSource("gz_candels", "gz_candels", q(3000)))
    return out
