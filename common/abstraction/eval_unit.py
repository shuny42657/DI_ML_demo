from common.util import progress_bar, accuracy_top1

class EvalUnit:
    def __init__(self, model, loader, criterion, device, progress_desc='eval'):
        self.model = model
        self.loader = loader
        self.criterion = criterion
        self.device = device
        self.progress_desc = progress_desc
    
    def evaluate(self):
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total = 0

        pbar = progress_bar(self.loader, enabled=True, desc=self.progress_desc, unit='batch',leave=False)

        for images, targets in pbar:
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            logits = self.model(images)
            loss = self.criterion(logits, targets)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == targets).sum().item()
            total += batch_size

            if hasattr(pbar, 'set_postfix'):
                denom = max(int(total), 1)
                pbar.set_postfix(loss=total_loss / denom, acc=total_correct / denom)
        return {
            'loss': total_loss / max(int(total), 1),
            'acc': total_correct / max(int(total), 1),
        }
