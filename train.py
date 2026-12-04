"""Train and evaluate the lightweight finger vein PAD network on one protocol and one seed.

Examples
  python train.py --dataset fvpad --data /data/FVPAD-USM --train-materials glossy,hq,display --seed 0
  python train.py --dataset scut  --data /data/SCUT-SFVD --seed 0
  python train.py --dataset idiap --data /data/IDIAP --seed 0
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from fvpad.data import INDEXERS, SHORT_SIDE, PADDataset, split_groups
from fvpad.metrics import report
from fvpad.model import FVPADNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def oversample_bona_fide(samples: list[dict], seed: int) -> list[dict]:
    """Repeat bona fide samples (randomly, with replacement) until they match the attack count."""
    bona = [s for s in samples if s["label"] == 1]
    attack = [s for s in samples if s["label"] == 0]
    extra = len(attack) - len(bona)
    if extra > 0 and bona:
        rng = random.Random(seed)
        bona = bona + [rng.choice(bona) for _ in range(extra)]
    return bona + attack


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, float]:
    """Return the bona fide probability of every sample and the mean cross-entropy loss."""
    model.eval()
    probs, total, n = [], 0.0, 0
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += loss_fn(logits, y).item()
        n += len(y)
        probs.append(torch.softmax(logits, 1)[:, 1].cpu())
    return torch.cat(probs).numpy(), total / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(INDEXERS), required=True)
    ap.add_argument("--data", required=True, help="dataset root folder")
    ap.add_argument("--train-materials", default="glossy,hq,display",
                    help="FVPAD-USM only: attack materials used for training and validation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--save-weights", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = INDEXERS[args.dataset](args.data)
    split = split_groups(samples, seed=args.seed)

    name = args.dataset
    if args.dataset == "fvpad":
        mats = sorted(args.train_materials.split(","))
        name += "_" + "+".join(mats)
        keep = lambda s: s["label"] == 1 or s["material"] in mats  # noqa: E731
        split["train"] = [s for s in split["train"] if keep(s)]
        split["val"] = [s for s in split["val"] if keep(s)]
        # the test split keeps every material, seen and unseen
    run_dir = Path(args.out) / f"{name}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    augment = v2.RandomAffine(degrees=10, translate=(0.2, 0.2), scale=(0.8, 1.2), shear=11.46)
    trim = SHORT_SIDE[args.dataset]
    train_ds = PADDataset(oversample_bona_fide(split["train"], args.seed), transform=augment, short_side=trim)
    val_ds = PADDataset(split["val"], short_side=trim)
    test_ds = PADDataset(split["test"], short_side=trim)
    g = torch.Generator().manual_seed(args.seed)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=256)
    test_dl = DataLoader(test_ds, batch_size=256)

    model = FVPADNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.max_lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.max_lr,
                                                epochs=args.epochs, steps_per_epoch=len(train_dl))
    loss_fn = nn.CrossEntropyLoss()

    best_loss, best_epoch, best_state, waited = float("inf"), -1, None, 0
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
        _, val_loss = predict(model, val_dl, device)
        print(f"epoch {epoch + 1:2d}  train loss {loss.item():.4f}  val loss {val_loss:.4f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch, waited = val_loss, epoch + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= args.patience:
                break

    model.load_state_dict(best_state)
    p_bona, _ = predict(model, test_dl, device)
    result = report(test_ds.labels.numpy(), p_bona, [s["material"] for s in split["test"]])
    result.update(dataset=args.dataset, protocol=name, seed=args.seed, parameters=n_params,
                  best_epoch=best_epoch, best_val_loss=best_loss, train_seconds=round(time.time() - t0, 1),
                  n_train=len(train_ds), n_val=len(val_ds),
                  train_groups=len({s["group"] for s in split["train"]}),
                  val_groups=len({s["group"] for s in split["val"]}),
                  test_groups=len({s["group"] for s in split["test"]}))
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    if args.save_weights:
        torch.save(best_state, run_dir / "model.pt")
    print(f"{name} seed {args.seed}: BPCER {result['bpcer']:.2f}  APCER {result['apcer']:.2f}  "
          f"ACER {result['acer']:.2f}  (best epoch {best_epoch}) -> {run_dir}")


if __name__ == "__main__":
    main()
