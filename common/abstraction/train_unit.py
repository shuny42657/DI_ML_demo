import torch.nn as nn
import torch
from torch.utils.data import DataLoader
from common.util import progress_bar, accuracy_top1

class TrainUnit:
    def __init__(
            self,
            model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    progress_desc: str = "train",
    ):
        self.model = model
        self.loader = loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.progress_desc = progress_desc

    def train_one_epoch(self):
        self.model.train()
        total_loss = 0.0
        total_acc = 0.0
        total = 0

        pbar = progress_bar(self.loader, enabled=True,desc=self.progress_desc, unit='batch',leave=False)
        for image, targets, in pbar:
            images = image.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(images)
            loss = self.criterion(logits, targets)
            loss.backward()
            self.optimizer.step()

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_acc += accuracy_top1(logits.detach(), targets) * batch_size
            total += batch_size

            if hasattr(pbar, 'set_postfix'):
                pbar.set_postfix(loss=total_loss / max(total, 1), acc=total_acc / max(total, 1))
        return {
            'loss':total_loss / max(total, 1),
            'acc' : total_acc / max(total, 1),
        } 