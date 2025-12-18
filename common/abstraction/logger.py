import wandb
from datetime import datetime

class LoggerBase:
    def log_epoch(self, epoch, train_loss, train_acc, test_loss, test_acc, time):
        pass


class PrintLogger(LoggerBase):
    def log_epoch(self, epoch, train_loss,train_acc,  test_loss, test_acc, dt):
        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.4f} "
            f"time={dt:.1f}s"
        )

class WandbLogger(LoggerBase):
    def __init__(self, max_epoch):
        self.max_epoch = max_epoch
    def log_epoch(self, epoch, train_loss, train_acc, test_loss, test_acc, dt):
        if wandb.run is None:
            now = datetime.now()
            wandb.init(
                project='Dependency Inversion Demo',
                name = f'Run_{now.year}/{now.month}/{now.day}_{now.hour}:{now.minute}'
                )
        wandb.log({
            'train_loss' : train_loss,
            'train_acc' : train_acc,
            'test_loss' : test_loss,
            'test_acc' : test_acc
            }
        )

        if epoch + 1 == self.max_epoch:
            wandb.finish()


