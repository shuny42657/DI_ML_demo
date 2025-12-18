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
from common.abstraction.train_unit import TrainUnit
from common.abstraction.eval_unit import EvalUnit
from common.abstraction.logger import WandbLogger
from common.abstraction.checkpoint_saver import TarCheckpointSaver
from common.trainer import BasicTriner

def main() -> None:
    parser = argparse.ArgumentParser(description="Train ViT (vit_model.py) on CIFAR-10.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "runs" / "cifar10_vit")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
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

    train_set = datasets.CIFAR10(root=args.data_dir, train=True, transform=train_tf, download=args.download)
    test_set = datasets.CIFAR10(root=args.data_dir, train=False, transform=test_tf, download=args.download)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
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

    train_unit = TrainUnit(
        model, 
        train_loader, 
        criterion, 
        optimizer,
        device, 
        progress_desc='train'
    )

    eval_unit = EvalUnit(
        model, 
        test_loader, 
        criterion, 
        device, 
        progress_desc='eval'
    )

    logger = WandbLogger(max_epoch=args.epochs)

    checkpoint_saver = TarCheckpointSaver()

    trainer = BasicTriner(
        args, 
        train_unit,
        eval_unit,
        logger,
        checkpoint_saver
    )

    trainer.execute()

if __name__ == "__main__":
    main()
