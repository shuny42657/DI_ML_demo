from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

from vit.vit_model import ViT
from common.util import progress_bar, build_transforms, accuracy_top1

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    progress_desc: str = "eval",
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0

    pbar = progress_bar(loader, enabled=True, desc=progress_desc, unit="batch", leave=False)
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, targets)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total += batch_size

        if hasattr(pbar, "set_postfix"):
            pbar.set_postfix(loss=total_loss / max(total, 1), acc=total_correct / max(total, 1))

    return {
        "loss": total_loss / max(total, 1),
        "acc": total_correct / max(total, 1),
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    progress_desc: str = "train",
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    total = 0

    pbar = progress_bar(loader, enabled=True, desc=progress_desc, unit="batch", leave=False)
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_acc += accuracy_top1(logits.detach(), targets) * batch_size
        total += batch_size

        if hasattr(pbar, "set_postfix"):
            pbar.set_postfix(loss=total_loss / max(total, 1), acc=total_acc / max(total, 1))

    return {
        "loss": total_loss / max(total, 1),
        "acc": total_acc / max(total, 1),
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_acc: float,
    config: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_acc": best_acc,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ViT (vit_model.py) on CIFAR-10.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download", dest="download", action="store_true")
    parser.set_defaults(download=True)

    # ViT hyperparameters
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--mlp-dim", type=int, default=256)

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf, test_tf = build_transforms(args.image_size)

    data_dir = Path(__file__).resolve().parent / "data"
    out_dir = Path(__file__).resolve().parent / "runs" / "cifar10_vit"

    train_set = datasets.CIFAR10(root=data_dir, train=True, transform=train_tf, download=args.download)
    test_set = datasets.CIFAR10(root=data_dir, train=False, transform=test_tf, download=args.download)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    ## - - - - - - - - - - - - - - - - ここまで、全てのtrainコードで共通の処理 - - - - - - - - - - - - - - - - ##

    ##モデルを作る
    model = ViT(
        image_size=args.image_size,
        patch_size=args.patch_size,
        n_classes=10,
        dim=args.dim,
        depth=args.depth,
        n_heads=args.n_heads,
        channels=3,
        mlp_dim=args.mlp_dim,
    ).to(device)

    ##ロス関数の定義
    criterion = nn.CrossEntropyLoss()

    ##Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    start_epoch = 0
    best_acc = 0.0

    ## 全体の訓練ループ
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        ##モデルの訓練をする
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            progress_desc=f"train epoch {epoch}",
        )

        ##モデルの評価をする
        test_metrics = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            progress_desc=f"eval epoch {epoch}",
        )
        dt = time.time() - t0

        ##ログを取る。
        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['acc']:.4f} "
            f"test_loss={test_metrics['loss']:.4f} test_acc={test_metrics['acc']:.4f} "
            f"time={dt:.1f}s"
        )

        ##モデルをセーブする。
        save_checkpoint(
            path=out_dir / "checkpoint.pt",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_acc=best_acc,
            config=vars(args),
        )

if __name__ == "__main__":
    main()