"""STAT 440 Project 2: Kilns (zigzag = 1 vs fixed chimney = 0).

Fine-tunes an ImageNet-pretrained CNN (via the open-source `timm` library,
Apache-2.0 licence: https://github.com/huggingface/pytorch-image-models) with
the 8x rotate/flip (dihedral) augmentation from lecture 14, using stratified
k-fold cross-validation. Test predictions are averaged over the 8 dihedral
orientations (test-time augmentation) and over the k fold models.

Usage examples:
    python train.py                         # resnet18, 5 folds
    python train.py --model efficientnet_b0 --folds 5 --epochs 10
    python train.py --folds 1               # quick single 80/20 split

Outputs (in out/<model>/):
    oof.csv         out-of-fold validation predictions (for CV AUC / ensembling)
    test.csv        test predictions
    log.txt         per-epoch validation AUC
and submission.csv (index,score, sorted by index) in the project folder.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(HERE, "train", "train")
TEST_DIR = os.path.join(HERE, "test", "test")

p = argparse.ArgumentParser()
p.add_argument("--model", default="resnet18")
p.add_argument("--folds", type=int, default=5, help="1 = single 80/20 split")
p.add_argument("--epochs", type=int, default=8)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--size", type=int, default=224, help="input resolution")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--no-submission", action="store_true")
args = p.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
torch.set_num_threads(os.cpu_count())
device = "cuda" if torch.cuda.is_available() else "cpu"
out_dir = os.path.join(HERE, "out", f"{args.model}_s{args.size}_seed{args.seed}")
os.makedirs(out_dir, exist_ok=True)
log_f = open(os.path.join(out_dir, "log.txt"), "w")


def log(msg):
    print(msg, flush=True)
    log_f.write(msg + "\n")
    log_f.flush()


# ---------------------------------------------------------------- data
def load_dir(d, ids):
    # uint8 tensor N x 3 x 256 x 256 (kept in memory; ~0.5 GB for all images)
    arr = np.stack([np.array(Image.open(os.path.join(d, f"{k}.png")).convert("RGB")) for k in ids])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


labels = pd.read_csv(os.path.join(TRAIN_DIR, "data.csv"))
test_ids = sorted(f[:-4] for f in os.listdir(TEST_DIR) if f.endswith(".png"))
t0 = time.time()
X = load_dir(TRAIN_DIR, labels["index"])
y = labels["label"].values.astype(np.float32)
X_test = load_dir(TEST_DIR, test_ids)
log(f"loaded train {tuple(X.shape)} test {tuple(X_test.shape)} in {time.time()-t0:.0f}s; device={device}")

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def prep(xb):
    xb = (xb.float() - MEAN) / STD
    if args.size != xb.shape[-1]:
        xb = F.interpolate(xb, size=args.size, mode="bilinear", antialias=True, align_corners=False)
    return xb


def dihedral(xb, k):
    """k in 0..7: rotate by 90*(k%4), flipped left-right if k>=4 (as in lecture 14)."""
    if k >= 4:
        xb = xb.flip(-1)
    return torch.rot90(xb, k % 4, dims=(-2, -1))


def augment(xb):
    # random dihedral transform per image + mild brightness/contrast jitter
    xb = torch.stack([dihedral(x, np.random.randint(8)) for x in xb])
    b = 1 + 0.2 * (torch.rand(len(xb), 1, 1, 1) - 0.5)
    c = 1 + 0.2 * (torch.rand(len(xb), 1, 1, 1) - 0.5)
    m = xb.mean(dim=(1, 2, 3), keepdim=True)
    return ((xb - m) * c + m) * b


@torch.no_grad()
def predict(model, Xs, tta=True):
    model.eval()
    out = []
    for i in range(0, len(Xs), 64):
        xb = prep(Xs[i:i + 64]).to(device)
        ks = range(8) if tta else [0]
        logits = torch.stack([model(dihedral(xb, k)).squeeze(1) for k in ks])
        out.append(torch.sigmoid(logits).mean(0).cpu())
    return torch.cat(out).numpy()


# ---------------------------------------------------------------- CV loop
if args.folds == 1:
    tr, va = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=args.seed)
    splits = [(tr, va)]
else:
    splits = list(StratifiedKFold(args.folds, shuffle=True, random_state=args.seed).split(X, y))

oof = np.full(len(y), np.nan)
test_pred = np.zeros(len(test_ids))
for fold, (tr, va) in enumerate(splits):
    model = timm.create_model(args.model, pretrained=True, num_classes=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(tr) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    yt = torch.from_numpy(y)
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        perm = np.random.permutation(tr)
        tot = 0.0
        for i in range(0, len(perm), args.bs):
            idx = perm[i:i + args.bs]
            xb = prep(augment(X[idx].float())).to(device)
            loss = F.binary_cross_entropy_with_logits(model(xb).squeeze(1), yt[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        pv = predict(model, X[va], tta=False)
        log(f"fold {fold} epoch {ep+1}/{args.epochs} loss {tot/len(tr):.4f} "
            f"val AUC {roc_auc_score(y[va], pv):.4f} ({time.time()-t0:.0f}s)")
    oof[va] = predict(model, X[va], tta=True)
    log(f"fold {fold} final val AUC with 8x TTA: {roc_auc_score(y[va], oof[va]):.4f}")
    test_pred += predict(model, X_test, tta=True) / len(splits)

mask = ~np.isnan(oof)
log(f"OVERALL CV AUC ({args.model}, {args.folds} folds): {roc_auc_score(y[mask], oof[mask]):.4f}")
pd.DataFrame({"index": labels["index"], "label": y, "oof": oof}).to_csv(os.path.join(out_dir, "oof.csv"), index=False)
sub = pd.DataFrame({"index": test_ids, "score": test_pred}).sort_values("index")
sub.to_csv(os.path.join(out_dir, "test.csv"), index=False)
if not args.no_submission:
    sub.to_csv(os.path.join(HERE, "submission.csv"), index=False)
    log("wrote submission.csv")
