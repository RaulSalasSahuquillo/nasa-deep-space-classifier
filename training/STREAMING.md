# Streaming training (v3 recipe)

Fine-tunes the ResNet-34 AstroClass model on images that are **streamed from remote archives into RAM and never written to disk**. Every image is reduced to a 256x256 JPEG (~15 KB) inside the Python process; when the process ends, everything is gone.

The v3 run **continued from the released AstroClass 1.2 Flash weights** (kept in `training/trained_net_stream.pth`) and wrote its result to `training/trained_net_stream_v3.pth` (stage 1) and `training/trained_net_stream_v3_final.pth` (final, **AstroClass 1.3 Flash**). Since the promotion on 2026-12-20, `training/trained_net.pth` is identical to the 1.3 Flash weights, which is also the default `--init` of `stream_train.py`; pass `--out` explicitly so the next run does not overwrite released weights.

> Status: the v3 recipe was run in full and produced **AstroClass 1.3 Flash** (see `MODEL_CHANGELOG.md`). Run artefacts: `training/stream_runs/20261220_090208/` (stage 1) and `training/stream_runs/20261220_103602/` (stage 2).

## How to run

```bash
# 1. environment (already created): ~/.venvs/nasa-train (PyTorch 2.15 + CUDA, requests, pyarrow, huggingface_hub...)
# 2. close heavy applications: the process can peak at 12-16 GB of RAM
~/.venvs/nasa-train/bin/python training/stream_train.py --recipe v3 --target 20000 \
    --out training/trained_net_stream_v3.pth
```

Useful flags: `--stall-min 15` (start the decay phase when the image count grows <0.5% in that many minutes; slow providers such as Voyager/Cassini otherwise keep dripping for hours), `--no-apod` (drop the APOD groups), `--scale 0.05` (tiny smoke test), `--res-early 176` (training resolution while streaming; the decay phase always uses 224), `--only name1 name2` (restrict to some sources), `--max-fetch-min 240` (hard limit of the download phase).

Expected duration (estimates, not measured at full scale): streaming 1-1.5 h (Voyager and Cassini are the slow providers, polite rates), training runs at the same time (~830 img/s at 176 px, ~530 img/s at 224 px on the RTX 4060 Laptop GPU, which is the bottleneck), then 6,000 cosine-decay steps at 224 px (~25 min) and the final evaluation. Checkpoints are written atomically to `training/stream_runs/<timestamp>/`.

## What the v3 recipe streams

| Provider (group) | Classes | What it is | Notes |
| :--- | :--- | :--- | :--- |
| SDSS, DECaLS, NASA API, Commons (replay, `sdss*`, `decals`, `nasa`, `commons`) | all | The v2 sources of 1.2 Flash with smaller quotas, so the model does not forget. Same uids, therefore the **same held-out split** as the 1.2 Flash run. | The HF ESA/Hubble dump was dropped (12 GB of traffic for ~600 images); `press` covers it. |
| Catalogue renderings (`cds`) | nebula, star (clusters), galaxy | Positions from VizieR/OpenNGC (Sharpless, RCW, LBN, vdB, Green SNR, SEPN PNe, LDN, Harris, Cantat-Gaudin, Dias, OpenNGC) rendered through CDS `hips2fits` in 2-3 surveys (DSS2, 2MASS, PanSTARRS, SDSS9, DESI-LS, DECaPS, unWISE). | SIMBAD TAP was down; VizieR works through its ASU interface. Visibility gates drop empty fields. |
| Observatory press archives (`press`) | all | ESA/Hubble, ESO, ESA/Webb, NOIRLab (Djangoplicity JSON, reduced 1280 px renditions), Chandra, NASA Science. | CC BY 4.0 for the Djangoplicity archives. |
| APOD (`apod`) | nebula, star, planet, galaxy | `daphneblum/APOD` and `APODV2` on Hugging Face (256 px thumbnails, high-confidence labels only). | **Included on the owner's decision.** Many pictures are owned by their photographers; the weights are published as CC BY-NC-SA 4.0. |
| Galaxy Zoo HST (`gz`) | galaxy | `mwalmsley/gz_hubble` and `gz_candels` (CC BY-NC-SA 4.0). | |
| Photojournal, Voyager, Cassini, JunoCam, Solar System Treks (`pj`, `voyager`, `cassini`, `juno`, `treks`) | planet | NASA Photojournal (via images-assets.nasa.gov), PDS Rings (Voyager), PDS Imaging (Cassini ISS, geometry pre-filter), JunoCam gallery, WMTS surface tiles. | Voyager/Cassini are grayscale: random-grayscale augmentation is applied to all classes and the groups get a lower sampling weight. |

Expected unique images per class (**extrapolated from small runs**, not verified at full scale): star ~19k, galaxy ~30k, quasar ~16k, nebula ~6k (about 4.3k without APOD), planet ~18k.

Deliberately **not** used: `assets.science.nasa.gov` (its robots.txt disallows everything), OPUS (its API is disallowed), Astrobin (forbids AI training), Flickr (needs a key), Mars rover raw images (mostly hardware shots).

## Design decisions worth knowing

- **Content de-duplication only for curated press groups** (`nasa`, `esa`, `commons`, `press`, `apod`, `pj`): cosine of a 32x32 mean-removed grayscale signature >= 0.96 plus a colour check. The earlier 64-bit dHash flagged visually different pictures as duplicates (most astronomical frames are a bright blob on a dark background) and silently dropped more than 14,000 images in the 1.2 Flash run; it also wiped 70% of Voyager and 45% of Cassini frames. Survey cutouts, catalogue renderings and spacecraft frames are unique by id.
- **Splits are by `split_key`, not by image**: all renderings of one sky position, consecutive frames of a Voyager/Cassini/Juno sequence and neighbouring Treks tiles stay on the same side of the 5% held-out split, so near-identical frames cannot leak into validation.
- **Source threads retry transient network errors** (SSL/connect/5xx) with back-off. In the smoke test all Hugging Face sources died at start-up with a transient TLS error and the run continued without them silently.
- **Class-balanced sampling**, group weights in `GROUP_WEIGHTS` (`stream_train.py`), probability proportional to `sqrt(group size)`.

## After the run

```bash
# the run's own evaluation is in training/stream_runs/<timestamp>/ (log.txt, metrics.json, plots)
# compare 1.2 Flash (trained_net_stream.pth) and the current weights (trained_net.pth) on the held-out sets (only the ~5% held-out items are streamed)
python training/eval_streamed_holdout.py --recipe v2  --weights training/trained_net_stream.pth training/trained_net.pth   # sources of 1.2 Flash
python training/eval_streamed_holdout.py --recipe new --weights training/trained_net_stream.pth training/trained_net.pth   # new sources only
# real pictures with independent labels (85 usable)
python training/eval_real_images.py --weights training/trained_net_stream.pth training/trained_net.pth --show-errors   # 1.2 Flash vs the current weights
```

Results of the first full v3 run (1.3 Flash, ~100,600 images, 2 stages of 22.7k + 14.5k steps; stage 1 was interrupted after 91 min because the download phase stalled on Voyager/Cassini, which is why `--stall-min` exists now). On the 85 real pictures 1.3 Flash scores 92.9% (1.2 Flash 87.1%); on held-out images of the new sources 98.5% (93.8%); on held-out images of the old sources it ties (93.5% vs 93.6%). `quasar` is still not recognised on real pictures (0/3). Details and per-class tables are in `MODEL_CHANGELOG.md`.

Pitfalls met during the run: keep `--val-fraction 0.05` (the held-out evaluations assume the same split); a mistyped weights path now raises an error instead of silently evaluating an untrained network; in zsh a variable holding several paths is not word-split, so pass `--weights` paths explicitly.
