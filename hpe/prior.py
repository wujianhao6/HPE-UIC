"""Train a 4096-vector texture prior and its auxiliary decoder on training data only."""

import argparse
import time

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.vgg import cfgs, make_layers

from .data import augment, cache, save, setup


def base():
    from compressai.models import MeanScaleHyperprior
    from compressai.zoo.pretrained import load_pretrained

    s = torch.load("weights/mbt.pth.tar", weights_only=True, map_location="cpu")
    return MeanScaleHyperprior.from_state_dict(load_pretrained(s)).eval()


class Perceptual(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = make_layers(cfgs["D"])[:16]
        self.f.load_state_dict(
            torch.load("weights/vgg.pt", map_location="cpu", weights_only=True)
        )
        self.register_buffer(
            "mu", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )
        self.eval().requires_grad_(False)

    def forward(self, x, y):
        a, b = self.f((torch.cat([x, y]) - self.mu) / self.std).float().chunk(2)
        return (a - b).abs()


def conv(a, b, k=3, s=1):
    return nn.Conv2d(a, b, k, s, k // 2)


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(conv(c, c), nn.SiLU(), conv(c, c))

    def forward(self, x):
        return x + self.block(x)


WIDTH = (48, 32, 24, 16)


class Prior(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(4096, 192)
        self.proj = nn.Sequential(conv(192, 48, 1), Residual(48))
        self.up = nn.ModuleList(
            nn.Sequential(conv(i, o * 4), nn.PixelShuffle(2), Residual(o))
            for i, o in zip(WIDTH, (*WIDTH[1:], 8))
        )
        self.rgb = conv(8, 3)

    def nearest(self, y):
        with torch.no_grad(), torch.autocast(y.device.type, enabled=False):
            b, _, h, w = y.shape
            v = y.permute(0, 2, 3, 1).flatten(0, 2).float()
            book = self.table.weight.float()
            bias = book.square().sum(1)
            idx = torch.cat(
                [(bias - 2 * (u @ book.T)).argmin(1) for u in v.split(4096)]
            )
        return self.table(idx.view(b, h, w)).permute(0, 3, 1, 2), idx

    def forward(self, y):
        q, idx = self.nearest(y)
        x = self.proj(q)
        for up in self.up:
            x = up(x)
        return self.rgb(x).float().sigmoid(), F.mse_loss(q, y), idx


def pool():
    # Select codebook training images from the three public training splits.
    data = []
    for task, count in [("suim", 1421), ("ruod", 5179), ("usod", 4000)]:
        v = cache(task)
        assert len(v) >= count
        # Rank training frames with a simple luminance contrast/texture proxy.
        scores = []
        for sub in v.split(96):
            gray = sub[:, :3].cuda().float().mean(1)
            scores.append(
                (
                    gray.std((1, 2))
                    + 0.7 * (gray[:, 1:] - gray[:, :-1]).abs().mean((1, 2))
                ).cpu()
            )
        ix = torch.cat(scores).argsort(descending=True, stable=True)[:count]
        data.append(v[ix])
    return torch.cat(data)


def train(steps):
    setup(2026)
    net = Prior().cuda()
    enc = base().g_a.requires_grad_(False).cuda()
    perceptual = Perceptual().cuda()
    disc = nn.Sequential(
        conv(3, 32, 3, 2),
        nn.LeakyReLU(0.2),
        conv(32, 64, 3, 2),
        nn.LeakyReLU(0.2),
        conv(64, 96, 3, 2),
        nn.LeakyReLU(0.2),
        conv(96, 1),
    ).cuda()
    opt = torch.optim.AdamW(
        [
            dict(params=net.table.parameters(), lr=0.002),
            dict(
                params=[
                    p for k, p in net.named_parameters() if not k.startswith("table.")
                ],
                lr=0.0005,
            ),
        ],
        weight_decay=1e-5,
        fused=True,
    )
    dop = torch.optim.Adam(disc.parameters(), lr=0.0001, betas=(0.5, 0.9), fused=True)
    data = pool()
    print("pool", data.shape)
    # Initialize centroids from many real training patches, in the compressor's latent space.
    with torch.no_grad():
        sample = torch.cat(
            [
                enc(data[i : i + 16, :3].cuda().float() / 255)
                .permute(0, 2, 3, 1)
                .reshape(-1, 192)
                for i in range(0, len(data), 384)
            ]
        )
        net.table.weight.copy_(sample[torch.randperm(len(sample))[:4096]])
        for _ in range(6):
            idx = net.nearest(sample.T[None, :, :, None])[1]
            net.table.weight.scatter_reduce_(
                0, idx[:, None].expand_as(sample), sample, "mean", include_self=False
            )
    start = time.time()
    for i in range(1, steps + 1):
        x, _ = augment(
            data[torch.randint(len(data), (16,))].cuda(),
            (128, 192),
            colour=0.04,
            crop=0.38,
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            y = enc(x).float()
            out, ali, idx = net(y)
            adv = i > steps // 2
            if adv:
                disc.requires_grad_(False)
            loss = F.l1_loss(out, x) + 0.08 * perceptual(x, out).mean() + 0.15 * ali
            if adv:
                loss = loss - 0.002 * disc(out).float().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        if adv:
            disc.requires_grad_(True)
            dop.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                real, fake = disc(torch.cat([x, out.detach()])).float().chunk(2)
                ld = F.relu(1 - real).mean() + F.relu(1 + fake).mean()
            ld.backward()
            dop.step()
        if i % 100 == 0 or i in (1, steps):
            print(
                i,
                round(time.time() - start, 1),
                float(loss),
                float(ali),
                float(F.mse_loss(x, out)),
                len(idx.unique()),
            )
        if i % 500 == 0 or i == steps:
            save(dict(prior=net.state_dict(), step=i), "runs/prior.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=3000)
    train(p.parse_args().steps)
