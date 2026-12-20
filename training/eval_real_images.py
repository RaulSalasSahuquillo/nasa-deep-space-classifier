#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Score ResNet-34 AstroClass weights on the project's real-world pictures with independent labels.

The labels (`training/stream_runs/20261107_211236/real_images_labels.json`) were produced for the 103 pictures in
`images/nasaDownloads` by three independent reviewers per picture (majority vote). Pictures that fit none of
the five classes ("other") or without a 2-of-3 majority are excluded, leaving 85 pictures. They are NOT
verified by astronomers and `star` (6) / `quasar` (3) have very few samples: read those two rows as noisy.

Usage: python training/eval_real_images.py --weights training/trained_net.pth training/trained_net_stream_v3.pth
"""

import argparse
import collections
import json
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from torchvision.models import resnet34

ROOT = Path(__file__).resolve().parent.parent
CLASS_NAMES = ["star", "galaxy", "quasar", "nebula", "planet"]
TF = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
DEFAULT_LABELS = ROOT / "training" / "stream_runs" / "20261107_211236" / "real_images_labels.json"


def load(path: Path, device) -> nn.Module:
    net = resnet34(weights=None)
    net.fc = nn.Linear(net.fc.in_features, len(CLASS_NAMES))
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(device).eval()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    ap.add_argument("--images-dir", type=Path, default=ROOT / "images" / "nasaDownloads")
    ap.add_argument("--show-errors", action="store_true", help="list the misclassified pictures of every weights file")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    labels = json.loads(args.labels.read_text())
    usable = {f: v["label"] for f, v in labels.items() if v["label"] != "other" and v["agree"] >= 2}
    support = collections.Counter(usable.values())
    print(f"{len(labels)} labelled pictures, {len(usable)} usable (class label with 2-of-3 majority): {dict(support)}")
    batch = torch.stack([TF(Image.open(args.images_dir / f).convert("RGB")) for f in usable]).to(dev)
    names = list(usable)
    for w in args.weights:
        pred = [CLASS_NAMES[int(i)] for i in load(w, dev)(batch).argmax(1)]
        ok = sum(p == usable[n] for p, n in zip(pred, names))
        per = {c: f"{sum(p == usable[n] == c for p, n in zip(pred, names))}/{support[c]}" for c in CLASS_NAMES if support[c]}
        print(f"{w.name:32s} {ok}/{len(usable)} = {100 * ok / len(usable):5.1f}%   per class: {per}")
        if args.show_errors:
            for p, n in zip(pred, names):
                if p != usable[n]:
                    print(f"    {n:46s} truth={usable[n]:7s} predicted={p}")


if __name__ == "__main__":
    main()
