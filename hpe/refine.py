"""Fine-tune downstream networks at higher resolution with degraded training views."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .data import allowed, augment, mask8, read, save, setup
from .dense import Dense, loss_fn, resize
from .net import load


def samples(task):
    if task == "suim":
        paths = [
            Path("data/SUIM/train_val/images") / n for n in sorted(allowed("suim"))
        ]
    else:
        paths = [Path("native") / (n + ".jpg") for n in read("data/usod_TR.json")]

    def read_pair(p):
        rgb = cv2.resize(cv2.imread(str(p)), (640, 480), interpolation=cv2.INTER_AREA)[
            :, :, ::-1
        ]
        gt = (
            mask8(p.parent.parent / "masks" / p.with_suffix(".bmp").name, (640, 480))
            if task == "suim"
            else (
                cv2.imread(str(p.parent / "masks" / p.with_suffix(".png").name), 0)
                > 127
            ).astype("uint8")
        )
        return np.dstack([rgb, gt])

    table = torch.empty(len(paths), 480, 640, 4, dtype=torch.uint8)
    with ThreadPoolExecutor(6) as pool:
        for i, v in enumerate(pool.map(read_pair, paths)):
            table[i].copy_(torch.from_numpy(v))
    return table.permute(0, 3, 1, 2)


@torch.no_grad()
def degrade(net, x, hw):
    shape = x.shape[2:]
    small = F.interpolate(x, hw, mode="bicubic", antialias=True).clamp(0, 1)
    m = net.core
    y = net.analysis(small)
    zh = m.entropy_bottleneck(m.h_a(y), training=False)[0]
    mu = m.h_s(zh).chunk(2, 1)[1]
    gain = torch.empty(1, 1, 1, 1, device="cuda").uniform_(0.64, 1.68)
    yhat = mu + ((y - mu) * gain).round() / gain
    return resize(net.synthesis(yhat)[0], shape)


def train(a):
    setup(423 + a.seed)
    task = a.task
    net = Dense(task).cuda()
    init = torch.load(
        f"runs/{task}{a.seed}/model.pt", weights_only=True, map_location="cpu"
    )
    net.load_state_dict(init["model"])
    samples_train = samples(task)
    print("training", len(samples_train))
    if a.codec:
        codecs = [load(f"runs/mix{k}/model.pt") for k in (10, 16, 32)]
    opt = torch.optim.AdamW(
        [
            dict(params=net.backbone.parameters(), lr=5e-6),
            dict(
                params=[
                    p
                    for n, p in net.named_parameters()
                    if not n.startswith("backbone.")
                ],
                lr=1e-4,
            ),
        ],
        weight_decay=0.02,
        fused=True,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=1e-6)
    dst = Path(f"runs/native_{task}{a.seed}")
    for epoch in range(a.epochs):
        t = time.time()
        net.train()
        losses = []
        for i, idx in enumerate(torch.randperm(len(samples_train)).split(a.batch)):
            hw = [(378, 504), (462, 616), (420, 560)][(epoch + i) % 3]
            x, y = augment(samples_train[idx].cuda(), hw, colour=0.08, crop=0.18)
            if a.codec and i % 3 == 0:
                x = degrade(
                    codecs[(epoch + i // 3) % 3],
                    x,
                    [(320, 448), (384, 512), (448, 576)][(epoch + i // 9) % 3],
                )
            elif i % 4 == 1:
                x = resize(
                    F.interpolate(
                        x, scale_factor=0.72, mode="bilinear", antialias=True
                    ),
                    hw,
                )
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                logits = net(x)
                loss = loss_fn(logits, y, task)
                if task == "usod":
                    # Boundary-weighted Tversky with extra weight for false positives.
                    prob = logits.softmax(1)[:, 1]
                    inter = (prob * y).sum((1, 2))
                    loss = loss + 0.65 * (
                        1
                        - (
                            (inter + 1)
                            / (0.7 * prob.sum((1, 2)) + 0.3 * y.sum((1, 2)) + 1)
                        ).mean()
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        sched.step()
        print(epoch + 1, round(time.time() - t, 1), torch.stack(losses).mean().item())
        save(
            dict(model=net.state_dict(), task=task, epoch=epoch + 1, codec=a.codec),
            dst / "model.pt",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["suim", "usod"])
    p.add_argument("seed", type=int)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--codec", action="store_true")
    train(p.parse_args())
