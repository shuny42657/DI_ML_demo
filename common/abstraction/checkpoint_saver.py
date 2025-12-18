import io
import json
import tarfile
from pathlib import Path

import torch
import torch.nn as nn

def _json_default(obj):
    if isinstance(obj, Path):
        return str(obj)
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return item()
        except Exception:
            pass
    return str(obj)

class CheckPointSaverBase:
    def save_checkpoint(
            self,
            path : Path,
            model : nn.Module,
            optimizer : torch.optim.Optimizer,
            epoch : int,
            best_acc : float,
            config:dict):
        pass

class TorchCheckpointSaver(CheckPointSaverBase):
    def save_checkpoint(self, 
                        path : Path, 
                        model : nn.Module, 
                        optimizer : torch.optim.Optimizer, 
                        epoch : int, 
                        best_acc : float, 
                        config:dict
    ):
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


class TarCheckpointSaver(CheckPointSaverBase):
    """
    Save a checkpoint as a real `.tar` archive.

    The archive contains:
      - `checkpoint.pt`: torch-serialized checkpoint dict
      - `config.json`: JSON dump of `config` (non-JSON values are stringified)
    """

    def __init__(
        self,
        checkpoint_member_name: str = "checkpoint.pt",
        config_member_name: str = "config.json",
    ) -> None:
        self.checkpoint_member_name = checkpoint_member_name
        self.config_member_name = config_member_name

    def save_checkpoint(
        self,
        path: Path,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        best_acc: float,
        config: dict,
    ) -> None:
        if path.suffix != ".tar":
            path = path.with_suffix(".tar")

        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "epoch": epoch,
            "best_acc": best_acc,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
        }

        checkpoint_buffer = io.BytesIO()
        torch.save(checkpoint, checkpoint_buffer)
        checkpoint_size = checkpoint_buffer.tell()
        checkpoint_buffer.seek(0)

        config_bytes = json.dumps(
            config,
            ensure_ascii=False,
            indent=2,
            default=_json_default,
        ).encode("utf-8")

        with tarfile.open(path, mode="w") as tf:
            checkpoint_info = tarfile.TarInfo(name=self.checkpoint_member_name)
            checkpoint_info.size = checkpoint_size
            tf.addfile(checkpoint_info, fileobj=checkpoint_buffer)

            config_info = tarfile.TarInfo(name=self.config_member_name)
            config_info.size = len(config_bytes)
            tf.addfile(config_info, fileobj=io.BytesIO(config_bytes))
