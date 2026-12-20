"""Source recipe v3: replay of the v2 sources (so the model does not forget) plus the new providers.

v2 replay keeps the same uids as the 1.2 Flash run, so the held-out split (md5 of the uid) is *identical*:
nothing in that held-out set was ever trained on, by either model.

New providers (all streamed into RAM, nothing is written to disk):
  sources_catalog  catalogue positions (VizieR/OpenNGC) rendered through CDS hips2fits  -> nebula, star clusters, galaxy
  sources_press    ESA/Hubble, ESO, ESA/Webb, NOIRLab, Chandra, NASA Science, APOD, Galaxy Zoo (HST) -> all classes
  sources_planet   Photojournal, Voyager, Cassini, JunoCam, Solar System Treks               -> planet
"""

from __future__ import annotations

import importlib
from typing import List

from .sources import Source, build_recipe

# v2 replay quotas (smaller than in 1.2 Flash: the model already knows these sources)
REPLAY_QUOTAS = {
    "decals_galaxies": 8000,
    "sdss_galaxy": 7000,
    "sdss_star_bright": 4500,
    "sdss_star_crowded": 4500,
    "sdss_star_faint": 6000,
    "sdss_quasar": 16000,
}
# Dropped: the HF ESA/Hubble dump costs ~12 GB of traffic for ~600 images and spikes RAM; the press module
# fetches the same pictures from esahubble.org in reduced size.
DROPPED = {"esa_hubble"}


def _load(module: str, builder: str, **kw) -> List[Source]:
    try:
        mod = importlib.import_module(f"{__package__}.{module}")
    except ImportError as e:  # a provider module that is not written yet must not break the others
        print(f"[recipe] WARNING: {module} unavailable ({e}); skipping it")
        return []
    return getattr(mod, builder)(**kw)


def build_recipe_v3(target: int = 20000, include_apod: bool = True, scale: float = 1.0) -> List[Source]:
    sources: List[Source] = []
    for s in build_recipe(target):
        if s.name in DROPPED:
            continue
        if s.name in REPLAY_QUOTAS:
            s.quota = int(REPLAY_QUOTAS[s.name] * scale)
        sources.append(s)
    sources += _load("sources_catalog", "build_catalog_sources", scale=scale)
    sources += _load("sources_press", "build_press_sources", scale=scale, include_apod=include_apod)
    sources += _load("sources_planet", "build_planet_sources", scale=scale)
    return sources
