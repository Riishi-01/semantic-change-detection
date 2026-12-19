"""Tests for the training engine, checkpointing, and LR schedule."""

import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from scd.config import Config
from scd.logging_utils import setup_logging
from scd.losses import stage2_loss
from scd.training.checkpoint import build_manifest, load_checkpoint, save_checkpoint
from scd.training.engine import make_warmup_cosine, train


class TinyHead(nn.Module):
    def __init__(self, num_classes: int = 11):
        super().__init__()
        self.head = nn.Conv2d(4, num_classes, 1)

    def forward(self, x):
        return self.head(x)


def _loader(n: int = 8, size: int = 8) -> DataLoader:
    x = torch.randn(n, 4, size, size)
    y = torch.randint(0, 11, (n, size, size))
    return DataLoader(TensorDataset(x, y), batch_size=4)


def _manifest() -> dict:
    return build_manifest(module="stage2", seed=0, config={}, band_order=["B2", "B3", "B4", "B8"],
                          norm_stats=None, label_map=None)


def test_engine_runs_and_saves(tmp_path):
    logger = setup_logging(None)
    cfg = Config(module="stage2", num_classes=11, epochs=2, batch_size=4, warmup_epochs=1,
                 amp=False, early_stop_patience=5)
    model = TinyHead()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss_fn = stage2_loss(num_classes=11)

    def val_fn(m):
        return {"mIoU": 0.5, "pixel_acc": 0.8}

    res = train(model, _loader(), val_fn, loss_fn, opt, cfg, torch.device("cpu"),
                tmp_path, logger, _manifest())
    assert len(res.history) == 2
    assert res.best_epoch == 1
    assert (tmp_path / "ckpt_best.pt").exists()
    assert (tmp_path / "manifest.json").exists()
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert m["band_order"] == ["B2", "B3", "B4", "B8"]
    assert m["epoch"] == 1


def test_engine_overfit_reduces_loss(tmp_path):
    logger = setup_logging(None)
    torch.manual_seed(0)
    cfg = Config(module="stage2", num_classes=11, epochs=1, batch_size=4, amp=False,
                 early_stop_patience=5, grad_clip_norm=1.0)
    model = TinyHead()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss_fn = stage2_loss(num_classes=11)
    batch = next(iter(_loader(n=4)))
    steps = 60

    class Repeat:
        def __iter__(self):
            for _ in range(steps):
                yield batch

        def __len__(self):
            return steps

    res = train(model, Repeat(), lambda m: {"mIoU": 0.0}, loss_fn, opt, cfg,
                torch.device("cpu"), tmp_path, logger, _manifest(), max_steps=steps)
    assert res.history[0]["train_loss"] < 2.0  # finite, decreasing


def test_checkpoint_roundtrip(tmp_path):
    m1, m2 = TinyHead(), TinyHead()
    opt = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    save_checkpoint(tmp_path / "c.pt", epoch=3, model=m1, optimizer=opt, manifest={"a": 1})
    ckpt = load_checkpoint(tmp_path / "c.pt", model=m2)
    assert ckpt["epoch"] == 3 and ckpt["manifest"] == {"a": 1}
    for a, b in zip(m1.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(a, b)


def test_warmup_cosine_schedule():
    p = [nn.Parameter(torch.zeros(1))]
    opt = torch.optim.SGD(p, lr=1.0)
    sched = make_warmup_cosine(opt, warmup_steps=2, total_steps=10, min_lr=0.0)
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < lrs[1]  # warmup rises
    assert max(lrs) <= 1.0 + 1e-6
    assert lrs[-1] < 0.1  # decays toward min_lr
