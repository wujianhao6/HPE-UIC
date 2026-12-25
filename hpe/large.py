"""Optional RGB downstream model using larger DINOv2 features and detail skips."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .data import augment, save, setup
from .dense import conv, loss_fn, resize
from .net import load
from .refine import degrade, samples


class Large(nn.Module):
    def __init__(self, task):
        super().__init__()
        from transformers import Dinov2Model

        self.backbone = Dinov2Model.from_pretrained(
            "weights/dinov2-large", local_files_only=True, attn_implementation="sdpa"
        )
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )
        self.project = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 160)) for _ in range(4)]
        )
        self.stem = nn.Sequential(
            nn.Conv2d(3, 40, 5, 2, 2, bias=False),
            nn.BatchNorm2d(40),
            nn.GELU(),
            conv(40, 48),
        )
        self.skip = nn.Sequential(nn.AvgPool2d(2), conv(48, 64), conv(64, 64))
        self.low = nn.Sequential(conv(640, 256), conv(256, 160))
        self.mid = nn.Sequential(conv(224, 144), conv(144, 96))
        self.high = nn.Sequential(
            conv(144, 64),
            conv(64, 48),
            nn.Dropout2d(0.06),
            nn.Conv2d(48, 8 if task == "suim" else 2, 1),
        )

    def forward(self, x):
        b, _, h, w = x.shape
        z = (x - self.mean) / self.std
        f = self.backbone(z, output_hidden_states=True).hidden_states
        y = torch.cat(
            [op(f[i][:, 1:]) for i, op in zip((6, 12, 18, 24), self.project)], -1
        )
        feat = self.low(y.transpose(1, 2).reshape(b, 640, h // 14, w // 14))
        edge = self.stem(z)
        mid = self.skip(edge)
        x = self.mid(torch.cat([resize(feat, mid.shape[-2:]), mid], 1))
        out = self.high(torch.cat([resize(x, edge.shape[-2:]), edge], 1))
        return resize(out, (h, w)).float()


def risk(z, y, task):
    base = loss_fn(z, y, task)
    if task == "suim":
        p = z.softmax(1)[:, [5, 6, 3, 4, 1]]
        gt = (
            y[:, None]
            == torch.tensor([5, 6, 3, 4, 1], device=z.device)[None, :, None, None]
        ).float()
        tp = (p * gt).sum((2, 3))
        n = gt.sum((2, 3))
        jaccard = (tp + 1) / (p.sum((2, 3)) + n - tp + 1)
        # Align foreground loss with class- and image-averaged evaluation.
        present = (n >= 4).float()
        extra = ((1 - jaccard) * present).sum(0) / present.sum(0).clamp_min(1)
        return base + 0.65 * extra.mean()
    p = z.softmax(1)[:, 1]
    tp = (p * y).sum((1, 2))
    f = (1.3 * tp + 1) / (0.3 * y.sum((1, 2)) + p.sum((1, 2)) + 1)
    return base + 0.8 * (1 - f.mean())


def train(a):
    setup(1031)
    net = Large(a.task).cuda()
    for p in net.backbone.parameters():
        p.requires_grad_(False)
    body = list(net.backbone.encoder.layer[10:].parameters())
    head = [p for name, p in net.named_parameters() if not name.startswith("backbone.")]
    opt = torch.optim.AdamW(
        [dict(params=body, lr=9e-6), dict(params=head, lr=4e-4)],
        weight_decay=0.04,
        fused=True,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=1e-6)
    out = Path(f"runs/large_{a.task}")
    data = samples(a.task)
    codecs = [load(f"runs/mix{k}/model.pt") for k in (10, 16, 32)]
    start = 0
    prev = out / "last.pt"
    if prev.is_file():
        cp = torch.load(prev, map_location="cpu", weights_only=True)
        assert cp["epochs"] == a.epochs and cp["batch"] == a.batch
        net.load_state_dict(cp["model"])
        opt.load_state_dict(cp["opt"])
        sched.load_state_dict(cp["sched"])
        start = cp["epoch"]
        torch.set_rng_state(cp["rng"])
        torch.cuda.set_rng_state(cp["gpu"])
        del cp
    print("large", a, len(data), start)
    for epoch in range(start, a.epochs):
        net.train()
        for p in body:
            p.requires_grad_(epoch >= 1)
        t = time.time()
        avg = []
        for j, ids in enumerate(torch.randperm(len(data)).split(a.batch)):
            late = epoch >= a.epochs // 2
            hw = (
                [(378, 504), (420, 560), (462, 616)][(j + epoch) % 3]
                if late
                else [(294, 392), (336, 448), (378, 504)][(j + epoch) % 3]
            )
            x, y = augment(
                data[ids].cuda(), hw, colour=0.09, crop=0.18 if late else 0.35
            )
            if epoch and j % 4 == 2:
                x = degrade(
                    codecs[(epoch + j // 4) % 3],
                    x,
                    [(320, 448), (384, 512), (448, 576)][(epoch + j // 12) % 3],
                )
            elif j % 7 == 1:
                x = resize(
                    F.interpolate(
                        x, scale_factor=0.66, mode="bilinear", antialias=True
                    ),
                    hw,
                )
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                loss = risk(net(x), y, a.task)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
            opt.step()
            avg.append(loss.detach())
            if j % 100 == 0:
                print(
                    epoch + 1,
                    j,
                    round(time.time() - t, 2),
                    float(loss.detach()),
                    round(torch.cuda.max_memory_allocated() / 1e9, 2),
                )
        sched.step()
        print(
            json.dumps(
                dict(
                    epoch=epoch + 1,
                    loss=float(torch.stack(avg).mean()),
                    seconds=time.time() - t,
                )
            )
        )
        state = dict(model=net.state_dict(), task=a.task, epoch=epoch + 1, arch="large")
        if (epoch + 1) % 2 == 0 or epoch + 1 == a.epochs:
            save(
                dict(
                    **state,
                    epochs=a.epochs,
                    batch=a.batch,
                    opt=opt.state_dict(),
                    sched=sched.state_dict(),
                    rng=torch.get_rng_state(),
                    gpu=torch.cuda.get_rng_state(),
                ),
                prev,
            )
        if epoch + 1 == a.epochs:
            save(state, out / "model.pt")


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("task", choices=["suim", "usod"])
    arg.add_argument("--epochs", type=int)
    arg.add_argument("--batch", type=int, default=8)
    a = arg.parse_args()
    if not a.epochs:
        a.epochs = 36 if a.task == "suim" else 16
    train(a)
