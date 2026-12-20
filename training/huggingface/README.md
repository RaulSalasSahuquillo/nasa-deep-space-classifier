---
language:
- en
license: cc-by-nc-sa-4.0
tags:
- astronomy
- astrophysics
- deep-space
- space-telescope
- hubble
- nasa
- mast
- image-classification
- resnet
- pytorch
- computer-vision
- multimodal-audit
datasets:
- custom
metrics:
- accuracy
pipeline_tag: image-classification
library_name: generic
model-index:
- name: astroclass_ai
  results:
  - task:
      type: image-classification
      name: Astronomical Deep Space Image Classification
    metrics:
    - type: accuracy
      value: 95.7
      name: Held-out streamed accuracy (1.3 Flash, mixed sources)
---

# `astroclass_ai` (1.3 Flash) — NASA Deep Space Image Classifier

> **Astrophysical Deep Learning Backbone (ResNet-34)** trained on ~100,600 images streamed from SDSS, DECaLS, catalogue renderings through CDS, observatory press archives, APOD, Galaxy Zoo HST and spacecraft archives (1.3 Flash, continuing from 1.2 Flash), on top of the observational data from NASA Astronomy Picture of the Day (APOD) and the Mikulski Archive for Space Telescopes (MAST Hubble Space Telescope) used by earlier versions, with a local **Qwen 2.5** validator for auditing.

* **Version:** `1.3 Flash` (tag `v1.3-flash`, streaming fine-tune of 1.2 Flash on star clusters, nebulae and spacecraft imagery)
* **Author:** Raúl Salas Sahuquillo
* **GitHub Repository:** [RaulSalasSahuquillo/nasa-image-training](https://github.com/RaulSalasSahuquillo/nasa-image-training)
* **Project Web Portal:** [NASA Deep Space Classifier Web](https://raulsalassahuquillo.github.io/nasa-deep-space-classifier-website/)
* **License:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0)

---

## Release Notes & Versions

| Version | Status | Model Weights (`astroclass_ai.pth`) | Description |
| :---: | :---: | :---: | :--- |
| **`1.3 Flash`** (tag `v1.3-flash`) | **Latest** | **Updated** (continued from 1.2 Flash, 37.2k steps in 2 stages, EMA weights) | Trained on ~100,600 streamed images (star 15,599 / galaxy 32,803 / quasar 14,600 / planet 32,410 / nebula 5,200) with a fixed duplicate filter, leak-free splits and new sources (catalogue renderings, press archives, APOD, Galaxy Zoo HST, Cassini/Voyager/JunoCam). 92.9% on 85 independently labelled real pictures (1.2 Flash: 87.1%); star clusters 22.9% -> 79.2% on held-out new-source images. See *Evaluation & Known Limitations* below. |
| **`1.2 Flash`** (tag `v1.2-flash`) | Previous | **Updated** (streaming fine-tune, 23.6k steps, EMA weights) | Trained on ~70,500 streamed images (star 20,250 / galaxy 21,293 / quasar 18,361 / planet 8,509 / nebula 2,128) with word-bounded label filters, near-duplicate removal and a held-out evaluation. 93.4% accuracy on held-out streamed images and 87.1% on 85 independently labelled real-world pictures (v1.0: 71.8%). See *Evaluation & Known Limitations* below. |
| **`v1.1.0`** | Previous | **Updated** (Qwen 2.5 In-Process Supervised) | Model weights refined with 203 adaptive online gradient descent steps guided by local Qwen 2.5 astronomical evaluation and astrophysical feature extraction. Enhanced distinction of stellar cores, faint nebular structures, and sensor artifacts. |
| **`v1.0.0`** | Historical | Baseline (25 Epochs) | Initial release trained on APOD and MAST Hubble Space Telescope imagery using ResNet-34 transfer learning. |

---

## Model Description

`astroclass_ai` is a deep learning model based on the **ResNet-34** architecture, trained to identify and categorize deep space optical and ultraviolet captures into five core astrophysical classes:

| Class Index | Target Class | Astronomical Morphology & Scope |
| :---: | :--- | :--- |
| `0` | **`star`** | Single stars, globular clusters, open clusters, stellar fields, and star trails. |
| `1` | **`galaxy`** | Spiral, elliptical, lenticular, irregular, merging galaxies, and galaxy clusters. |
| `2` | **`quasar`** | Active Galactic Nuclei (AGN), distant pulsars, and high-energy radio cores. |
| `3` | **`nebula`** | Emission, reflection, planetary nebulae, supernova remnants, and dark clouds. |
| `4` | **`planet`** | Solar system planets, planetary satellites, rings, and surface observations. |

---

## Quick Inference with PyTorch & Hugging Face Hub

You can download the model weights directly and run classification on any astronomical image with PyTorch:

```python
import torch
import torchvision.transforms as transforms
from torchvision.models import resnet34
from PIL import Image
from huggingface_hub import hf_hub_download

# 1. Download weights from Hugging Face Hub (1.3 Flash)
model_path = hf_hub_download(
    repo_id="RaulSalasSahuquillo/astroclass_ai",
    filename="astroclass_ai.pth",
    revision="main"  # or revision="v1.3-flash"
)

# 2. Instantiate ResNet-34 with 5-class classification head
classes = ["star", "galaxy", "quasar", "nebula", "planet"]
model = resnet34(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(classes))

# 3. Load weights
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

# 4. Standard preprocessing pipeline
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 5. Classify an astronomical image
image_path = "space_observation.jpg"
image = Image.open(image_path).convert("RGB")
input_tensor = preprocess(image).unsqueeze(0)

with torch.no_grad():
    logits = model(input_tensor)
    probabilities = torch.softmax(logits, dim=1)[0]
    predicted_idx = probabilities.argmax().item()

print(f"Target:     {image_path}")
print(f"Prediction: {classes[predicted_idx]} ({probabilities[predicted_idx]*100:.2f}%)")
```

---

## Evaluation & Known Limitations (1.3 Flash)

**Training data (streamed into RAM, never stored on disk):** `star` 15,599 (SDSS spectroscopic stars, catalogue renderings of globular/open clusters, press, APOD), `galaxy` 32,803 (DECaLS, SDSS, catalogue renderings, Galaxy Zoo HST, Commons, press, APOD), `quasar` 14,600 (SDSS spectroscopic QSOs + press/NASA), `planet` 32,410 (NASA Images API, Cassini, Voyager, JunoCam, Solar System Treks, Photojournal), `nebula` 5,200 (Commons, APOD, press, catalogue renderings, NASA).

| Evaluation | 1.3 Flash | 1.2 Flash | v1.0 |
| :--- | ---: | ---: | ---: |
| 85 real pictures labelled independently by 3 reviewers each | **92.9%** (79/85) | 87.1% (74/85) | 71.8% (61/85) |
| Held-out images, new sources (n = 3,271) | **98.5%** | 93.8% | n/a |
| Held-out images, 1.2 Flash sources (n = 2,912) | 93.5% | 93.6% | n/a |

1.3 Flash per-class results on the real pictures: `star` 6/6, `galaxy` 26/27, `quasar` 0/3, `nebula` 36/38, `planet` 11/11. On the held-out new-source images star clusters improve from 22.9% to 79.2% (48 images), Cassini planets from 94.7% to 99.9%, APOD galaxies from 76.2% to 92.9% and Galaxy Zoo HST galaxies from 94.2% to 100%. On the held-out 1.2 Flash sources it ties 1.2 Flash overall: `quasar` recall rises (87.9% -> 92.7%) while SDSS galaxies (94.1% -> 89.3%) and faint SDSS stars (77.9% -> 70.9%) lose points.

**Known limitations**
* Real quasars, pulsars and jets (M87 jet, Vela pulsar) are still not recognised (0/3 real pictures, 0/7 held-out); `quasar` is almost entirely SDSS point sources that look like stars.
* Star clusters with visible nebulosity (Pleiades, NGC 6357) are called `star` where reviewers said `nebula`.
* `planet` is mostly spacecraft imagery (37% grayscale Cassini/Voyager); amateur planetary photography is under-represented.
* There is no "other" class: Moon, Milky Way landscapes, comets or meteor showers are forced into one of the five classes.
* About 2,800 APOD pictures (owned by their photographers) are part of the training data.
* The real-picture labels come from independent reviewers (not astronomers) and `star` (6) / `quasar` (3) have very few samples there.

---

## Training Details & Hyperparameters

### 1.3 Flash
* **Architecture:** ResNet-34, 5-class head (unchanged, continues from the 1.2 Flash weights).
* **Data:** ~100,600 images streamed from 31 sources (see the changelog); 5% held out by image id / sky position / observation sequence; content de-duplication only for curated press groups.
* **Optimization:** two stages, 22,733 + 14,506 steps; AdamW (lr 1.2e-4 then 8e-5, head x2, weight decay 0.02), label smoothing 0.05, batch 128, bf16 autocast, EMA weights (0.9985), 176 px while streaming and 224 px in the final 6,000-step cosine decay.
* **Augmentations (GPU):** free rotation, flips, zoom/crop, gamma and contrast stretch, noise, blur, random grayscale.
* **Sampling:** class-balanced, source-weighted.

### 1.2 Flash
* **Architecture:** ResNet-34, 5-class head (unchanged, drop-in replacement).
* **Data:** streamed from SDSS DR18, DECaLS (Hugging Face), NASA Images API, ESA/Hubble and Wikimedia Commons; held-out 5% split by image-id hash; cross-source near-duplicate removal.
* **Optimization:** AdamW (lr 2e-4, head 4e-4, weight decay 0.02), label smoothing 0.05, batch 128, bf16 autocast, EMA weights (0.9985), cosine decay over the last 5,000 of 23,601 steps.
* **Augmentations (GPU):** free rotation, flips, zoom/crop, gamma and contrast stretch, noise, blur.
* **Sampling:** class-balanced, source-weighted.

### v1.0 / v1.1.0

* **Architecture:** ResNet-34 (Transfer Learning with pre-trained ImageNet backbone).
* **Optimization:** Adam (`learning_rate = 1e-4`).
* **Loss Function:** Multi-class Cross-Entropy Loss (`nn.CrossEntropyLoss`).
* **Acceleration:** PyTorch Automatic Mixed Precision (`torch.cuda.amp.autocast`).
* **Augmentations:** Random horizontal flips, random 180° rotations, and standard image normalization.
* **Epochs:** 25 + Online In-Process Supervisor Gradient Updates.

---

## Local AI Supervision & Active Weight Training (Qwen 2.5)

In version **`v1.1.0`** (and not in 1.2 Flash, which was trained on streamed data instead), the network weights were audited and trained locally using **Qwen 2.5** operating completely in-process on GPU. 

For each observation:
1. **Astrophysical Feature Extraction:** Analysis of mean luminance, background darkness, RGB channel distribution, and central concentration index.
2. **AI Morphology Evaluation:** Qwen acts as an astrophysical expert, verifying or correcting the classification.
3. **Adaptive Online Gradient Descent:** When corrections or confidence adjustments are needed, Qwen actively updates the ResNet-34 weights via single-sample backpropagation with frozen BatchNorm statistics to preserve global stability while refining decision boundaries.

For the full training notebooks, automated data harvester, SQLite logger, Qwen validator/trainer, and web viewer dashboard, visit the official [GitHub Repository](https://github.com/RaulSalasSahuquillo/nasa-image-training).

---

## License

This model and its associated weights are distributed under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International** (CC BY-NC-SA 4.0) license.

* **Attribution:** Credit Raúl Salas Sahuquillo and link to the source repository.
* **Non-Commercial:** The model and weights may not be used for commercial purposes without explicit permission.
* **ShareAlike:** Adaptations must be shared under the same license terms.
