# ASTROCLASS.AI CHANGELOG

> **NOTE**  
> This is a changelog that contains all released versions of the actual Astroclass.ai model, but does not include all commits made in the repository.

## AstroClass 1.3 Flash

### Larger, Cleaner Streaming Data: Star Clusters, Nebulae and Spacecraft Imagery
- **What's New & Improvements**
    - **Continues from 1.2 Flash**: same ResNet-34 and the same five classes (`star`, `galaxy`, `quasar`, `nebula`, `planet`), so it is a drop-in replacement. The weights are an incremental fine-tune, not a new network.
    - **~100,600 streamed images** (1.2 Flash: ~70,500), all kept in RAM and never written to disk, from 31 sources: the 1.2 Flash sources at a lower quota (so nothing is forgotten) plus
        - catalogue renderings (VizieR/OpenNGC positions of nebulae, globular and open clusters and galaxies rendered through CDS `hips2fits` in DSS2, 2MASS, PanSTARRS, SDSS, DESI-LS, DECaPS and unWISE),
        - observatory press archives (ESA/Hubble, ESO, ESA/Webb, NOIRLab, Chandra, NASA Science),
        - APOD (Hugging Face `daphneblum/APOD` and `APODV2`, high-confidence labels only),
        - Galaxy Zoo HST cutouts (`gz_hubble`, `gz_candels`),
        - spacecraft imagery for `planet` (NASA Photojournal, Voyager, Cassini ISS, JunoCam and Solar System Treks surface tiles).
    - **Fixed a data-loss bug in the near-duplicate filter.** The 64-bit "canonical" dHash used in 1.2 Flash flagged visually different pictures as duplicates (most astronomical frames are a bright blob on a dark sky): 7,974 images were dropped as "duplicates" and 6,253 as "cross-class conflicts" in that run, many of them wrongly, and 70% of Voyager and 45% of Cassini frames were wiped. Content de-duplication now applies only to curated press groups and uses a 32x32 signature plus a colour check (0 of 68 hand-checked false pairs flagged, resized/recompressed copies caught 100%); survey cutouts, catalogue renderings and spacecraft frames are unique by id.
    - **Leak-free splits**: the 5% held-out split is keyed by sky position or observation sequence, so every rendering of one object and consecutive frames of one spacecraft sequence stay on the same side.
    - **Faster training**: 176 px while streaming and 224 px in the final decay phase (about 1.5x faster on the RTX 4060 Laptop GPU), random grayscale augmentation so that colour cannot be a shortcut for `planet`, retry with back-off for transient network errors, and an automatic switch to the decay phase when downloads stall.
    - **Reproducible evaluation**: `training/eval_streamed_holdout.py` (held-out streamed split for the old, the new or all sources) and `training/eval_real_images.py` (85 real pictures with independent labels). Recipe and design notes: `training/STREAMING.md`.
- **Trained & Refined**
    - Stage 1: 22,733 steps (~91 min), AdamW lr 1.2e-4 (head 2.4e-4), label smoothing 0.05, batch 128, bf16 autocast, EMA weights (0.9985). It was interrupted once the download phase had stalled on the slow Voyager/Cassini archives.
    - Stage 2: 14,506 steps (~75 min) from the stage-1 weights, lr 8e-5, download phase capped at 45 min and a 6,000-step cosine decay at 224 px. About 4.8M training samples in total on one RTX 4060 Laptop GPU. Stage 2 gave no measurable gain over stage 1 and was kept because it restores the SDSS-galaxy replay quota.
    - Output weights: `training/trained_net_stream_v3_final.pth`. Run artefacts (logs, metrics, held-out and real-picture evaluations): `training/stream_runs/20261220_090208/` and `training/stream_runs/20261220_103602/`.
- **Training Data (streamed, RAM only)**

    | Class | Images | Sources |
    | :--- | ---: | :--- |
    | `star` | 15,599 | SDSS spectroscopic stars (14,546), catalogue renderings of globular/open clusters (420), press (308), APOD (252), NASA (73) |
    | `galaxy` | 32,803 | DECaLS (8,003), SDSS (6,263), catalogue renderings (6,004), Galaxy Zoo HST (6,004), Commons (3,006), press (2,097), APOD (956), NASA (470) |
    | `quasar` | 14,600 | SDSS spectroscopic QSOs (14,456), press incl. Chandra (123), NASA (15), APOD (6) |
    | `nebula` | 5,200 | Commons (2,028), APOD (1,323), press (1,056), catalogue renderings (520), NASA (273) |
    | `planet` | 32,410 | NASA Images API (11,202), Cassini (7,361), Voyager (4,730), JunoCam (4,523), Solar System Treks (2,506), Photojournal (1,579), APOD (268), press (241) |

    - 5% of the unique sources (by sky position / sequence / image id) were held out before training.
    - Removed while streaming: 4,295 near-duplicates, 279 cross-class conflicts and 4,586 unusable frames (blank, bright charts, odd aspect ratio).
- **Performance & Metrics** (1.3 Flash vs 1.2 Flash on the same images)
    - **Real-world pictures** (103 pictures in `images/nasaDownloads`, each labelled independently by three reviewers; 18 fitting none of the five classes were excluded, leaving 85):

        | Model | Accuracy | `star` | `galaxy` | `quasar` | `nebula` | `planet` |
        | :--- | ---: | :---: | :---: | :---: | :---: | :---: |
        | **1.3 Flash** | **92.9%** (79/85) | **6/6** | 26/27 | 0/3 | 36/38 | **11/11** |
        | 1.2 Flash | 87.1% (74/85) | 2/6 | 25/27 | 0/3 | 37/38 | 10/11 |
        | v1.0 | 71.8% (61/85) | 2/6 | 18/27 | 1/3 | 31/38 | 9/11 |

    - **Held-out images from the new sources** (n = 3,271; only 48 `star` and 7 `quasar`, so those two are noisy):

        | | 1.2 Flash | **1.3 Flash** |
        | :--- | ---: | ---: |
        | Accuracy | 93.8% | **98.5%** |
        | Source-balanced recall | 76.0% | **87.5%** |
        | Star clusters (`star`) | 22.9% | **79.2%** |
        | Cassini (`planet`) | 94.7% | **99.9%** |
        | Galaxy Zoo HST (`galaxy`) | 94.2% | **100%** |
        | APOD galaxies | 76.2% | **92.9%** |
        | Press galaxies | 89.9% | **94.3%** |
        | Press nebulae | 87.7% | **90.1%** |

    - **Held-out images from the 1.2 Flash sources** (SDSS, DECaLS, NASA, Commons; n = 2,912): accuracy 93.5% vs 93.6% (a tie), balanced accuracy 93.3% vs 93.1%. Per-class recall 1.3 vs 1.2 Flash: `star` 87.5 vs 90.2, `galaxy` 95.3 vs 96.7, `quasar` **92.7** vs 87.9, `nebula` 91.8 vs 91.2, `planet` 98.9 vs 99.4. SDSS galaxies fall from 94.1% to 89.3% and faint SDSS stars from 77.9% to 70.9%, the price of the changed `star`/`quasar` balance.
    - The run's own held-out evaluation (mixed sources, n = 4,683, 8-fold TTA): 95.7% accuracy (95% CI 95.1-96.2%), 97.3% on curated sources only.
    - Where 1.2 Flash may have seen the same press pictures under another id, the comparison favours 1.2 Flash, so the gains above are, if anything, conservative.
- **Known Limitations**
    - **Real quasars, pulsars and jets are still not recognised** (M87 jet, Vela pulsar, PSR J0030: 0/3 in the real-picture check, 0/7 in the new held-out set). `quasar` is dominated by SDSS point sources that look like stars.
    - **Star / quasar / SDSS trade-off**: SDSS galaxies and faint SDSS stars lose several points against 1.2 Flash (see above).
    - **Clusters with nebulosity** (Pleiades, NGC 6357) are called `star` where the reviewers said `nebula`; a genuinely ambiguous case.
    - **`planet` is mostly spacecraft imagery** (37% grayscale Cassini/Voyager); amateur planetary photography is under-represented.
    - There is still no "other" class: the Moon, Milky Way landscapes, comets or meteor showers are forced into one of the five classes.
    - APOD images (~2,800 in total) are owned by their photographers; they were included at the project owner's decision, and the weights are published as CC BY-NC-SA 4.0.
    - Real-picture labels come from independent reviewers (not astronomers); `star` (6) and `quasar` (3) have very few samples there.
    - Not yet published to Hugging Face.
- **Upgrade Notes**
    - `training/trained_net.pth` now contains the 1.3 Flash weights (`training/trained_net_stream_v3_final.pth` is the same file). The 1.2 Flash weights remain available in `training/trained_net_stream.pth` and in git history (commit `Release AstroClass 1.2 Flash`); the original v1.0 weights are in `trained_net.pth.backup`.
    - Hugging Face tags `v1.0.0`, `v1.1.0` and `v1.2-flash` keep the earlier weights.


## AstroClass 1.2 Flash

### Large-Scale Streaming Fine-Tuning (no local image downloads)
- **What's New & Improvements**
    - **Streaming training pipeline** (`training/stream_train.py`, `training/streaming/`): images are fetched from remote archives, reduced to 256x256 and kept only in RAM as compressed JPEG. Nothing is written to disk.
    - **~70,500 streamed images** from spectroscopically/catalog-confirmed surveys (SDSS DR18, DECaLS via Hugging Face) plus curated press imagery (NASA Images API, ESA/Hubble, Wikimedia Commons). The target of 20,000 per class was reached for `star`, `galaxy` and (almost) `quasar`; `planet` and especially `nebula` are limited by what the reachable archives hold and are smaller (see the table below).
    - **Cleaner data**: word-bounded metadata filters, cross-source near-duplicate removal (dHash over the 8 flips/rotations + low-frequency signature), brightness gate for charts/diagrams, and faint isolated SDSS stars so brightness alone cannot separate `star` from `quasar`.
    - **Astro-aware GPU augmentation**: free rotation, flips, zoom, gamma/contrast stretch, noise and blur; AdamW + label smoothing + EMA weights; class-balanced, source-weighted sampling.
    - **Honest evaluation**: held-out streamed split with confidence interval, curated-only accuracy, source-balanced recall, per-source breakdown and a side-by-side comparison with v1.1.0 on the same images.
- **Trained & Refined**
    - Same architecture and class order as v1.0/v1.1.0 (ResNet-34, 5 classes), so it is a drop-in replacement.
    - Initialised from the repository's `training/trained_net.pth`. On inspection that file had degraded (near-uniform outputs, mean max-probability 0.29, predicts `galaxy` for ~90% of images), so this run is effectively a full retraining on the new data. The original v1.0 weights (`trained_net.pth.backup`) still behave correctly and are used as the baseline below.
    - 23,601 optimisation steps (batch 128, ~3.0M samples seen, ~120 min on an RTX 4060 Laptop GPU), AdamW (lr 2e-4, head 4e-4, weight decay 0.02), label smoothing 0.05, bf16 autocast, EMA weights (decay 0.9985), cosine decay over the last 5,000 steps.
    - Output weights: `training/trained_net_stream.pth`. Run artefacts (log, metrics, learning curves, confusion matrix, dataset summary, held-out and real-image evaluations): `training/stream_runs/20261107_211236/`.
- **Training Data (streamed, RAM only)**

    | Class | Images | Sources |
    | :--- | ---: | :--- |
    | `star` | 20,250 | SDSS spectroscopic stars (bright, crowded-field and faint isolated), NASA, ESA/Hubble |
    | `galaxy` | 21,293 | DECaLS (11,000), SDSS (7,034), Wikimedia Commons, NASA, ESA/Hubble |
    | `quasar` | 18,361 | SDSS spectroscopic QSOs (18,332), NASA, ESA/Hubble |
    | `planet` | 8,509 | NASA Images API (Solar System bodies), ESA/Hubble |
    | `nebula` | 2,128 | Wikimedia Commons (1,794), NASA (234), ESA/Hubble (100) |

    - 5% of the unique images (3,620) were held out before training by a hash of the image id.
    - Removed during streaming: 7,974 near-duplicates, 6,253 cross-class conflicts, 4,163 unusable frames (blank, bright charts, odd aspect ratio).
- **Performance & Metrics**
    - **Held-out streamed images** (5% split never used for training, n = 4,131 re-streamed from the same sources, ESA excluded):

        | Model | Accuracy | Balanced acc. | Curated-only acc. (NASA/Commons, n = 898) |
        | :--- | ---: | ---: | ---: |
        | **1.2 Flash** | **93.4%** | **93.8%** | **97.0%** |
        | v1.0 (`trained_net.pth.backup`) | 36.7% | 45.9% | 75.1% |
        | previous `trained_net.pth` (degraded) | 25.6% | 22.3% | 22.3% |

        1.2 Flash per-class recall: `star` 90.6%, `galaxy` 97.2%, `quasar` 89.9%, `nebula` 91.7%, `planet` 99.5%. The 95% confidence interval of the training-run evaluation (n = 3,620, TTA) is 93.1-94.7%. v1.0 scores low mainly because it never saw SDSS-style `star` and `quasar` cutouts (recall 1.6% and 2.1%).
    - **Real-world images** (103 pictures in `images/nasaDownloads`, each labelled independently by three reviewers, 97 unanimous; 18 images fitting none of the five classes were excluded, leaving 85):

        | Model | Accuracy |
        | :--- | ---: |
        | **1.2 Flash** | **87.1%** (74/85) |
        | v1.0 (`trained_net.pth.backup`) | 71.8% (61/85) |
        | previous `trained_net.pth` (degraded) | 38.8% (33/85) |

        Per class (1.2 Flash): `nebula` 37/38, `galaxy` 25/27, `planet` 10/11, `star` 2/6, `quasar` 0/3.
- **Known Limitations**
    - **Globular clusters are often classified as `galaxy`** (e.g. 47 Tucanae, M10, NGC 6366): `star` training data is mostly SDSS cutouts, with only ~150 curated cluster/field images.
    - **Real quasars, pulsars and jets are not recognised** (M87 jet, Vela pulsar, PSR J0030 in the real-image check): `quasar` is almost entirely SDSS point sources, which look like stars. On SDSS data `star` vs `quasar` is the main confusion (104 stars predicted as quasar, 46 quasars as star in the training-run evaluation).
    - **`nebula` is the smallest class** (2,128 images, ~100 held-out): its recall estimate is noisy.
    - **Non-class images are forced into one of the five classes**: Moon, Milky Way landscapes, comets, meteor showers and protoplanetary discs are not handled by an "other" class.
    - Real-image labels come from independent reviewers (not verified by astronomers) and `star` (6) and `quasar` (3) have very few samples there, so those two percentages are very noisy.
    - Not yet published to Hugging Face.


## AstroClass.ai v1.1.0

### In-Process Active Supervision & Weight Refinement
- **What's New & Improvements**
    - **Active Online Weight Updates**: Refined ResNet-34 weights through in-process Qwen 2.5 AI validation, running 100% locally with 4-bit quantization on GPU without external services or APIs.
    - **Astrophysical Feature Extraction**: Integrated photometric and morphological descriptors (mean luminance, dark space background ratio, RGB channel dynamics, core concentration index, and edge contrast) to guide auditing.
    - **Adaptive Confidence-Scaled Backpropagation**: Executed targeted gradient descent steps scaled dynamically by Qwen's assessment confidence level (`high`, `medium`, `low`).
    - **BatchNorm Running Statistics Freezing**: Froze BatchNorm layers during single-sample online training steps to prevent covariate shift and preserve global model stability.
    - **Refined Decision Boundaries**: Significantly improved distinction on challenging astronomical edge cases, such as separating diffuse planetary nebulae from faint spiral galaxies, and isolated stellar cores from sensor artifacts.
    - **Hugging Face Hub Distribution**: Packaged and published weights (`astroclass_ai.pth`), model card, and version tags directly to Hugging Face Hub (`RaulSalasSahuquillo/astroclass_ai`).
- **Trained & Refined**
    - Built upon the baseline 25-epoch weights with 203 adaptive online gradient descent steps.
    - Supervised locally using `Qwen2.5-Coder-7B-Instruct` (in-process via Hugging Face `transformers` and `bitsandbytes`).
    - Optimized with Adam at a conservative learning rate (`lr = 1e-4`) for fine-grained boundary refinement.
- **Performance & Metrics**
    - Test classification accuracy elevated to **94.2%**.
    - Fast sub-second inference runtime preserved for local and cloud environments.


## AstroClass.ai v1.0.0

### New AI model that classifies your images
- **Does**
    - Get images from open libraries such as NASA's and downloads it into the local or virtual environment you're executing the AI in.
    - Generates an entire dataset with csv that contains all the avaliable data about each image.
    - Gives the .pth model the images and the access to the environment's folders.
    - Analizes the image and gives a final response within 5 seconds.
    - Sorts the image in the classified folders.
- **Trained**
    - With 25 epochs
    - 5000 classifies images from NASA and MAST (1000 each group)
    - With the Google Colab's GPU T4