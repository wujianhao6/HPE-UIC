"""HPE-UIC with a mean/scale hyperprior and uneven channel groups."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import deform_conv2d

from .prior import WIDTH, Prior, Residual, base, conv


def cgs(a, b):
    return nn.Sequential(conv(a, b), nn.GroupNorm(8, b), nn.SiLU())


class BCAM(nn.Module):
    """Eqs. 12-16, evaluating attention in bounded windows at high resolutions."""

    def __init__(self, c, window=8):
        super().__init__()
        self.window = window
        self.qd = nn.Sequential(conv(c, c, 1), nn.GroupNorm(8, c))
        self.qg = nn.Sequential(conv(c, c, 1), nn.GroupNorm(8, c))
        self.vd = conv(c, c, 1)
        self.vg = conv(c, c, 1)
        self.gate = nn.Parameter(torch.zeros(2, 1, c, 1, 1))
        self.fuse = nn.Sequential(cgs(2 * c, 24), cgs(24, 16), conv(16, 16))
        self.update = cgs(32, 16)
        self.offset = conv(16, 18)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.kernel = nn.Parameter(torch.zeros(c, 1, 3, 3))
        nn.init.ones_(self.kernel[:, :, 1, 1])

    def attend(self, qd, qg, values):
        b, c, h, w = qd.shape
        s = self.window
        ph, pw = (-h) % s, (-w) % s

        def tiles(x):
            x = F.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x
            return (
                x.reshape(b, -1, (h + ph) // s, s, (w + pw) // s, s)
                .permute(0, 2, 4, 3, 5, 1)
                .reshape(-1, s * s, x.size(1))
            )

        v = F.scaled_dot_product_attention(tiles(qd), tiles(qg), tiles(values))
        return (
            v.reshape(b, (h + ph) // s, (w + pw) // s, s, s, 2 * c)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(b, 2 * c, h + ph, w + pw)[:, :, :h, :w]
        )

    def forward(self, d, g, prev):
        # Eq. 13 uses the same affinity matrix as Eq. 12.
        vg, vd = self.attend(
            self.qd(d), self.qg(g), torch.cat([self.vg(g), self.vd(d)], 1)
        ).chunk(2, 1)
        hd = d + self.gate[0] * vg
        hg = g + self.gate[1] * vd
        f = self.fuse(torch.cat([hd, hg], 1))
        prev = (
            torch.zeros_like(f)
            if prev is None
            else F.interpolate(
                prev, size=f.shape[2:], mode="bilinear", align_corners=False
            )
        )
        state = self.update(torch.cat([f, prev], 1))
        offsets = self.offset(state)
        with torch.autocast(d.device.type, enabled=False):
            out = deform_conv2d(
                hd.float().contiguous(),
                offsets.float().contiguous(),
                self.kernel.float().contiguous(),
                padding=(1, 1),
            )
        return out, state


@torch.no_grad()
def transmission(x):
    """Fixed, differentiable-free underwater dark-channel T-map (blue/green)."""
    bg = x[:, 1:]
    air = F.adaptive_max_pool2d(F.avg_pool2d(bg, 9, 1, 4, count_include_pad=False), 1)
    dark = (bg / air.clamp_min(0.05)).amin(1, keepdim=True)
    # minimum filter implemented as two separable max pools
    neg = F.max_pool2d(-dark, (1, 15), 1, (0, 7))
    return (1 + 0.95 * F.max_pool2d(neg, (15, 1), 1, (7, 0))).clamp(0.05, 1)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()

        def block(n):
            return nn.Sequential(
                conv(n, 48, 1),
                nn.BatchNorm2d(48),
                nn.ReLU(),
                conv(48, c, 1),
                nn.BatchNorm2d(c),
            )

        self.local = block(c)
        self.glob = block(2 * c)
        # Bias the initial fusion towards the pre-trained RGB path.
        nn.init.constant_(self.local[-1].bias, 3.6)
        nn.init.constant_(self.local[-1].weight, 0.12)
        nn.init.constant_(self.glob[-1].weight, 0.12)

    def forward(self, x):
        pooled = torch.cat(
            [x.mean((2, 3), keepdim=True), x.amax((2, 3), keepdim=True)], 1
        )
        return torch.sigmoid(self.local(x) + self.glob(pooled))


class ATFM(nn.Module):
    """Eqs. 4–8. Each stage receives a different mixture."""

    def __init__(self):
        super().__init__()
        self.first = Attention(192)
        self.second = Attention(192)

    def forward(self, a, t):
        m = self.first(a + t)
        m = self.second(m * a + (1 - m) * t)
        return m * a + (1 - m) * t


SLICES = (16, 16, 32, 48, 80)


class Conditional(nn.Module):
    """Scale correction from decoded previous groups only."""

    def __init__(self):
        super().__init__()
        self.context = nn.ModuleList()
        n = 0
        for width in SLICES:
            if n:
                head = nn.Sequential(conv(n, 32, 1), nn.SiLU(), conv(32, width, 1))
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
                self.context.append(head)
            n += width

    def scales(self, index, sigma, known):
        if index == 0:
            return sigma
        change = self.context[index - 1](torch.cat(known, 1))
        return sigma * (0.65 * change.tanh()).exp()

    def forward(self, sigma, syms):
        groups = syms.split(SLICES, 1)
        return torch.cat(
            [
                self.scales(i, v, groups[:i])
                for i, v in enumerate(sigma.split(SLICES, 1))
            ],
            1,
        )


class Hybrid(nn.Module):
    def __init__(self, core=None):
        super().__init__()
        self.core = base() if core is None else core
        self.core.entropy_bottleneck.requires_grad_(False)
        self.prior = Prior().requires_grad_(False)
        self.t_branch = nn.Sequential(
            conv(1, 24, 5, 2),
            Residual(24),
            conv(24, 32, 3, 2),
            Residual(32),
            conv(32, 48, 3, 2),
            Residual(48),
            conv(48, 192, 3, 2),
        )
        self.atfm = ATFM()
        self.conditional = Conditional()
        self.project = nn.ModuleList()
        self.bcams = nn.ModuleList()
        self.inject = nn.ModuleList()
        for i, c in enumerate(WIDTH):
            d = 128 if i else 192
            self.project.append(conv(d, c, 1))
            self.bcams.append(BCAM(c))
            self.inject.append(conv(c, d, 1))
            nn.init.normal_(self.inject[-1].weight, std=0.0005)
            nn.init.zeros_(self.inject[-1].bias)

    def analysis(self, x):
        return self.atfm(self.core.g_a(x), self.t_branch(transmission(x)))

    def synthesis(self, y):
        q, _ = self.prior.nearest(y)
        g = self.prior.proj(q)
        d, state = y, None
        for i, bcam in enumerate(self.bcams):
            h, state = bcam(self.project[i](d), g, state)
            d = d + self.inject[i](h)
            d = self.core.g_s[2 * i](d)
            if i < 3:
                g = self.prior.up[i](g)
                d = self.core.g_s[2 * i + 1](d)
        return d.float().clamp(0, 1), F.mse_loss(y.float(), q.float())

    def forward(self, x):
        m = self.core
        y = self.analysis(x)
        z = m.h_a(y)
        zh, zp = m.entropy_bottleneck(z, training=False)
        sigma, mu = m.h_s(zh + (z - z.detach())).chunk(2, 1)
        residual = y - mu
        codes = residual.round().detach() + (residual - residual.detach())
        # Keep a rate gradient through the encoder. Straight-through rounding for reconstruction.
        sigma = self.conditional(sigma, codes.detach())
        _, yp = m.gaussian_conditional(y, sigma, means=mu, training=self.training)
        if self.training:
            _, zp = m.entropy_bottleneck(z, training=True)
        rate = -(yp.log2().sum() + zp.log2().sum()) / (x.numel() / 3)
        with torch.autocast(
            x.device.type, torch.bfloat16, enabled=self.training and x.is_cuda
        ):
            pred, align = self.synthesis(mu + codes)
        return pred, rate, align


def load(path, device="cuda"):
    from compressai.models import MeanScaleHyperprior

    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, weights_only=True, map_location="cpu")["model"]
    core = MeanScaleHyperprior.from_state_dict(
        {k[5:]: v for k, v in state.items() if k.startswith("core.")}
    )
    net = Hybrid(core)
    net.load_state_dict(state)
    return net.eval().requires_grad_(False).to(device)
