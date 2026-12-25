"""Stronger downstream models for the independent public-split experiment.

Fine-tune a DINOv2 encoder on clean and reconstructed TRAIN examples. No test
annotations, original test images or auxiliary side channels enter prediction.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .data import augment, cache, save, setup


def conv(ci, co):
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, 1, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(True)
    )


def resize(x, hw):
    return F.interpolate(x, hw, mode="bilinear", align_corners=False)


class Dense(nn.Module):
    def __init__(self, task):
        super().__init__()
        from transformers import Dinov2Model

        self.backbone = Dinov2Model.from_pretrained(
            "weights/dinov2", local_files_only=True, attn_implementation="sdpa"
        )
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )
        self.project = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 128)) for _ in range(4)]
        )
        self.fuse = nn.Sequential(conv(512, 256), conv(256, 128))
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 5, 2, 2, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            conv(48, 48),
        )
        self.out = nn.Sequential(
            conv(176, 64),
            conv(64, 48),
            nn.Dropout2d(0.1),
            nn.Conv2d(48, 8 if task == "suim" else 2, 1),
        )

    def forward(self, x):
        b, _, h, w = x.shape
        assert h % 14 == w % 14 == 0
        x = (x - self.mean) / self.std
        feats = self.backbone(x, output_hidden_states=True).hidden_states
        z = torch.cat(
            [op(feats[i][:, 1:]) for op, i in zip(self.project, [3, 6, 9, 12])], -1
        )
        z = self.fuse(z.transpose(1, 2).reshape(b, 512, h // 14, w // 14))
        skip = self.stem(x)
        out = self.out(torch.cat([resize(z, skip.shape[-2:]), skip], 1))
        return resize(out, (h, w)).float()


def loss_fn(out, y, task):
    if task == "suim":
        prob = out.softmax(1)
        truth = F.one_hot(y, 8).permute(0, 3, 1, 2)
        axes = (0, 2, 3)
        dice = (2 * (prob * truth).sum(axes) + 1) / ((prob + truth).sum(axes) + 1)
        return F.cross_entropy(out, y) + 0.5 * (1 - dice.mean())
    y = y.float()
    edges = (F.avg_pool2d(y[:, None], 31, 1, 15)[:, 0] - y).abs()
    weight = 1 + 4 * edges
    logit = out[:, 1] - out[:, 0]
    bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    p = logit.sigmoid()
    inter = (weight * p * y).sum((1, 2))
    union = (weight * (p + y)).sum((1, 2)) - inter
    return (bce * weight).sum() / weight.sum() + 1 - ((inter + 1) / (union + 1)).mean()


def train(net, a):
    tr = cache(a.task)
    base = [p for name, p in net.named_parameters() if name.startswith("backbone.")]
    head = [p for name, p in net.named_parameters() if not name.startswith("backbone.")]
    opt = torch.optim.AdamW(
        [{"params": base, "lr": 1.5e-5}, {"params": head, "lr": 0.0005}],
        weight_decay=0.02,
        fused=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=1e-6)
    first = 0
    if a.resume:
        state = torch.load(a.path, map_location="cpu", weights_only=True)
        if (
            state["task"] != a.task
            or state["epochs"] != a.epochs
            or state["batch"] != a.batch
        ):
            raise ValueError("settings changed")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        scheduler.load_state_dict(state["scheduler"])
        first = state["epoch"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    elif a.path.exists():
        raise FileExistsError("use --resume")
    print(a.task, len(tr), a.epochs, flush=True)
    for epoch in range(first, a.epochs):
        net.train()
        net.backbone.requires_grad_(epoch > 0)
        t = time.time()
        total = 0
        for i, idx in enumerate(torch.randperm(len(tr)).split(a.batch)):
            hw = (294, 392) if epoch < a.epochs // 2 else (378, 504)
            if a.seed == 2:
                hw = (336, 448) if epoch < a.epochs // 2 else (420, 560)
            x, y = augment(tr[idx].cuda(), hw, colour=0.1, crop=0.32)
            if i % 3 == 1:
                x = resize(
                    F.interpolate(
                        x, scale_factor=0.55, mode="bilinear", antialias=True
                    ),
                    hw,
                )
                x = (x + torch.randn_like(x) * 0.008).clamp(0, 1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                loss = loss_fn(net(x), y, a.task)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 2.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss)
            if i % 100 == 0:
                print(
                    epoch + 1,
                    i,
                    round(time.time() - t, 1),
                    round(total / (i + 1), 5),
                    flush=True,
                )
        scheduler.step()
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "loss": total / (i + 1),
                    "seconds": time.time() - t,
                }
            ),
            flush=True,
        )
        if (epoch + 1) % 4 == 0 or epoch + 1 == a.epochs:
            save(
                {
                    "task": a.task,
                    "epochs": a.epochs,
                    "epoch": epoch + 1,
                    "batch": a.batch,
                    "model": net.state_dict(),
                    "opt": opt.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(),
                },
                a.path,
            )
    save(
        {"task": a.task, "epoch": a.epochs, "model": net.state_dict()},
        a.path.parent / "model.pt",
    )


@torch.inference_mode()
def predict(net, x):
    preds = []
    for hw in [(294, 392), (378, 504)]:
        z = resize(x, hw)
        with torch.autocast("cuda", torch.bfloat16):
            pred = net(torch.cat([z, z.flip(3)]))
        f, g = pred.chunk(2)
        preds.append(resize((f + g.flip(3)) * 0.5, x.shape[-2:]))
    return torch.stack(preds).mean(0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["suim", "usod"])
    p.add_argument("seed", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch", type=int, default=10)
    a = p.parse_args()
    setup(a.seed)
    a.epochs = a.epochs or (32 if a.task == "suim" else 16)
    a.path = Path(f"runs/{a.task}{a.seed}/last.pt")
    train(Dense(a.task).cuda(), a)
