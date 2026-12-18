"""Train the joint model or evaluate one category from a CSV manifest."""

import argparse
import csv
import math
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from network import ScaleTrace, Trunk
from ssid_decoder import segmentation_loss


def sample(root, row, device):
    with Image.open(root / row["image"]) as im:
        x = (
            np.array(
                im.convert("RGB").resize((518, 518), Image.Resampling.BICUBIC),
                dtype=np.float32,
            )
            / 255
        )
    x = (x - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
    mask = np.zeros((518, 518), np.float32)
    if row["mask"]:
        with Image.open(root / row["mask"]) as im:
            mask = (
                np.asarray(
                    im.convert("L").resize((518, 518), Image.Resampling.BILINEAR)
                )
                > 127
            ).astype(np.float32)
    return torch.tensor(x, dtype=torch.float32, device=device).permute(2, 0, 1)[
        None
    ], torch.tensor(mask, device=device)[None, None]


def train(a, rows, trunk, model, device):
    if a.checkpoint.exists():
        raise FileExistsError(a.checkpoint)
    a.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for e in range(1, 7):
        if e in (1, 4):
            rates = [0.001, 0.0001, 0.0001, 0.0001, 0.0005]
            modules = [
                [model.core.tokens],
                model.core.post.parameters(),
                model.core.sca.parameters(),
                model.core.saf.parameters(),
                model.decoder.parameters(),
            ]
            opt = torch.optim.AdamW(
                [
                    dict(params=p, base_lr=r * (1 if e == 1 else 0.15))
                    for p, r in zip(modules, rates)
                ],
                weight_decay=0.01,
            )
        order = np.random.default_rng(a.seed + e).permutation(len(rows))
        n = math.ceil(len(rows) / 8)
        for j in range(n):
            torch.manual_seed(111 + e * 1000 + j)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * (
                    0.75
                    + 0.25 * math.cos(math.pi * ((e - 1) % 3 * n + j) / (3 * n - 1))
                )
            opt.zero_grad(set_to_none=True)
            ids = order[j * 8 : j * 8 + 8]
            for i in ids:
                x, y = sample(a.csv.parent, rows[i], device)
                with torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=device == "cuda"
                ):
                    z = model(trunk, x)
                    score = z.flatten().topk(math.ceil(0.01 * 518**2)).values.mean()
                    loss = segmentation_loss(
                        z, y
                    ) + 0.5 * F.binary_cross_entropy_with_logits(score.float(), y.max())
                (loss / len(ids)).backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        print("Epoch", e, flush=True)
    torch.save(
        dict(source=a.source, seed=a.seed, model=model.state_dict()), a.checkpoint
    )


@torch.no_grad()
def evaluate(a, rows, trunk, model, device):
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    if state["source"] != a.source:
        raise ValueError("Checkpoint source mismatch")
    model.load_state_dict(state["model"])
    model.eval()
    if a.rgis:
        from rgis import image_scores, statistics, metrics

        def collect(path):
            with path.open(encoding="utf-8-sig", newline="") as f:
                records = list(csv.DictReader(f))
            features = []
            for row in records:
                x, y = sample(path.parent, row, device)
                levels = []
                hook = model.core.post.register_forward_hook(
                    lambda mod, args, out: levels.append(
                        out[0, 2].float().cpu().clone()
                    )
                )
                try:
                    with torch.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=device == "cuda"
                    ):
                        z = model(trunk, x)
                finally:
                    hook.remove()
                raw = z.flatten().topk(2684).values.float().mean().item()
                sm = gaussian_filter(z[0, 0].float().cpu().numpy(), 4)
                features.append(
                    (
                        levels[-1].numpy().astype(float),
                        raw,
                        int(y.max()),
                        row["category"],
                        statistics(sm),
                    )
                )
            return tuple(np.array(col) for col in zip(*features))

        trainset, valid, target = map(collect, [*a.rgis, a.csv])
        print(
            "RGIS AUROC, AP, F1-max (%)",
            metrics(target[2], image_scores(trainset, valid, target)),
        )
        return
    masks, scores = [], []
    for row in rows:
        x, y = sample(a.csv.parent, row, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            z = model(trunk, x, base_only=a.base_only)
        masks.append(y.cpu().numpy().ravel().astype(bool))
        scores.append(gaussian_filter(z[0, 0].float().cpu().numpy(), 4).ravel())
    print(
        "Pixel AP (%)",
        100 * average_precision_score(np.concatenate(masks), np.concatenate(scores)),
    )
    print(
        "Image AP (%)",
        100
        * average_precision_score(
            [m.any() for m in masks],
            [np.partition(s, -2684)[-2684:].mean() for s in scores],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "eval"])
    p.add_argument("csv", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--clip", required=True, type=Path)
    p.add_argument("--source", required=True, choices=["mvtec", "visa"])
    p.add_argument("--seed", type=int, default=111)
    p.add_argument("--base-only", action="store_true")
    p.add_argument("--rgis", nargs=2, type=Path, metavar=("TRAIN", "VALID"))
    a = p.parse_args()
    if a.rgis and (a.mode != "eval" or a.base_only):
        p.error("RGIS requires decoded evaluation")
    if a.base_only and a.mode == "train":
        p.error("--base-only is for evaluation")
    with a.csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"image", "mask"} <= rows[0].keys():
        p.error("Expected image,mask rows")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    trunk = Trunk(a.clip)
    model = ScaleTrace(trunk, a.source, a.seed).to(device)
    (train if a.mode == "train" else evaluate)(a, rows, trunk, model, device)
