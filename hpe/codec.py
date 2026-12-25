"""Independent, byte-budgeted HPE bitstreams. Decoding requires no original image."""

import argparse
import copy
import hashlib
import math
import struct
import zlib
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F

from . import _arithmetic as ar
from .net import SLICES, load

# version, checkpoint tag, original/coded H,W, gain in Q12, 5 lengths; final length implicit
LEGACY = struct.Struct(">4s8s5H5I")
HEADER = struct.Struct(">4s8s5HI15s")  # V2: symbol CRC + five 24-bit sizes
CRC = struct.Struct(">I")
MAX_PIXELS = 1600 * 1024


def parse(raw):
    if len(raw) < HEADER.size + CRC.size + 6 or CRC.unpack(raw[-4:])[0] != zlib.crc32(
        raw[:-4]
    ):
        raise ValueError("truncated or corrupt stream")
    if raw[:4] == b"HPE2":
        magic, tag, h, w, sh, sw, g, _, buf = HEADER.unpack_from(raw)
        sizes = [int.from_bytes(buf[i : i + 3], "big") for i in range(0, 15, 3)]
        start = HEADER.size
    else:
        magic, tag, h, w, sh, sw, g, *sizes = LEGACY.unpack_from(raw)
        start = LEGACY.size
    if (
        magic not in (b"HPE1", b"HPE2")
        or min(h, w, sh, sw, g) == 0
        or sh % 64
        or sw % 64
        or h * w > 64000000
        or sh * sw > MAX_PIXELS
        or max(sh, sw) > 4096
        or min(sizes) <= 0
    ):
        raise ValueError("invalid header")
    parts = []
    for n in sizes:
        parts.append(raw[start : start + n])
        start += n
    if start >= len(raw) - 4:
        raise ValueError("invalid length")
    parts.append(raw[start:-4])
    return tag, (h, w), (sh, sw), g, parts


def tables(m):
    return tuple(
        a.detach().cpu().contiguous().numpy()
        for a in [m._quantized_cdf, m._cdf_length, m._offset]
    )


def read_image(path, device):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Could not read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).to(device).permute(2, 0, 1)[None].float() / 255


def to_bgr(y):
    return cv2.cvtColor(
        (y[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy(), cv2.COLOR_RGB2BGR
    )


class Codec:
    def __init__(self, path, device="cuda"):
        self.device = device
        self.tag = hashlib.sha256(Path(path).read_bytes()).digest()[:8]
        self.net = load(path, device)
        m = self.net.core
        self.zt = tables(m.entropy_bottleneck)
        self.yt = tables(m.gaussian_conditional)
        self.medians = m.entropy_bottleneck._get_medians().detach().cpu()[None]
        self.grid = m.gaussian_conditional.scale_table.cpu()
        # CDF decisions use exactly the same CPU path on both sides.
        self.hyper = copy.deepcopy(m.h_s).cpu()
        self.conditional = copy.deepcopy(self.net.conditional).cpu()
        self.stable_hyper = copy.deepcopy(self.hyper).double()
        self.stable_context = copy.deepcopy(self.conditional).double()
        torch.set_num_threads(1)

    def zidx(self, shape):
        h, w = shape
        return (
            torch.arange(128, dtype=torch.int32)[None, :, None, None]
            .expand(1, 128, h // 64, w // 64)
            .contiguous()
            .numpy()
        )

    def indexes(self, i, s, known, gain):
        context = self.stable_context if s.dtype == torch.float64 else self.conditional
        scale = context.scales(i, s, known) * gain
        return (
            torch.bucketize(scale.contiguous(), self.grid, out_int32=True)
            .clamp_max_(len(self.grid) - 1)
            .numpy()
        )

    def analyze(self, x, shape):
        u = F.interpolate(x, shape, mode="bicubic", antialias=True).clamp(0, 1)
        y = self.net.analysis(u)
        z = self.net.core.h_a(y).cpu()
        symbols = (z - self.medians).round()
        side = ar.encode(symbols.int().numpy(), self.zidx(shape), *self.zt)
        mu = self.hyper(symbols + self.medians).chunk(2, 1)[1]
        sigma = self.stable_hyper((symbols + self.medians).double()).chunk(2, 1)[0]
        return side, sigma, (y.cpu() - mu)

    def pack(self, hw, shape, tensors, g):
        side, sigma, res = tensors
        gain = g / 4096
        if sigma.dtype != torch.float64:
            raise ValueError("HPE2 expects double precision CDFs")
        token_crc = 0
        parts = [side]
        known = []
        for i, (s, v) in enumerate(zip(sigma.split(SLICES, 1), res.split(SLICES, 1))):
            code = (v * gain).round()
            indices = self.indexes(i, s, known, gain)
            symbols = code.int().contiguous().numpy()
            token_crc = zlib.crc32(symbols.astype("<i4", copy=False), token_crc)
            parts.append(ar.encode(symbols, indices, *self.yt))
            known.append(code.double() / gain)
        sizes = b"".join(len(p).to_bytes(3, "big") for p in parts[:-1])
        header = HEADER.pack(b"HPE2", self.tag, *hw, *shape, g, token_crc, sizes)
        raw = header + b"".join(parts)
        return raw + CRC.pack(zlib.crc32(raw))

    @torch.inference_mode()
    def encode(self, x, bpp):
        if x.shape[:2] != (1, 3) or not math.isfinite(bpp) or bpp <= 0:
            raise ValueError("expected one image and a positive budget")
        h, w = x.shape[2:]
        if h * w > 64000000 or max(h, w) > 65535:
            raise ValueError("unsupported size")
        limit = int(h * w * bpp / 8)
        # Joint spatial and quantization gain search, entirely at the encoder.
        scale = min(
            1.0, (bpp / 0.076) ** 0.5, (800000 / (h * w)) ** 0.5, 4032 / max(h, w)
        )
        sh, sw = [max(64, round(scale * v / 64) * 64) for v in (h, w)]
        while True:
            shape = sh, sw
            tensors = self.analyze(x, shape)
            best = None
            lower, upper = 0, 11264
            g = 4096
            for _ in range(5):
                raw = self.pack((h, w), shape, tensors, g)
                ratio = limit / len(raw)
                if ratio >= 1:
                    best = raw
                    lower = g
                    if ratio <= 1.045 or g >= 10750:
                        return raw
                else:
                    upper = g
                    if ratio < 0.50 and not lower and (sh, sw) != (64, 64):
                        break
                if upper - lower < 8:
                    break
                proposal = round(g * ratio**0.82)
                g = (
                    proposal
                    if lower + 4 < proposal < upper - 4
                    else (lower + upper) // 2
                )
            if best is not None:
                return best
            if (sh, sw) == (64, 64):
                raise ValueError(f"budget of {limit} B is too small")
            factor = min(0.85, max(0.40, ratio**0.55))
            sh, sw = [max(64, int(v * factor / 64) * 64) for v in shape]

    @torch.inference_mode()
    def unpack(self, raw):
        tag, hw, shape, g, parts = parse(raw)
        if tag != self.tag:
            raise ValueError("checkpoint mismatch")
        idx = self.zidx(shape)
        zh = (
            torch.from_numpy(ar.decode(parts[0], idx, *self.zt)).view(idx.shape)
            + self.medians
        )
        sigma, mu = self.hyper(zh).chunk(2, 1)
        v2 = raw[:4] == b"HPE2"
        if v2:
            sigma = self.stable_hyper(zh.double()).chunk(2, 1)[0]
        known = []
        token_crc = 0
        codes = []
        for i, (s, part) in enumerate(zip(sigma.split(SLICES, 1), parts[1:])):
            idx = self.indexes(i, s, known, g / 4096)
            data = ar.decode(part, idx, *self.yt)
            if not v2 and ar.encode(data, idx, *self.yt) != part:
                raise ValueError(
                    "HPE1 probability mismatch. Use the portable HPE2 stream."
                )
            token_crc = zlib.crc32(data.astype("<i4", copy=False), token_crc)
            code = torch.from_numpy(data).view(idx.shape)
            codes.append(code)
            known.append(code.to(s.dtype) / (g / 4096))
        if v2 and HEADER.unpack_from(raw)[-2] != token_crc:
            raise ValueError("latent CRC mismatch")
        res = torch.cat(codes, 1).float() / (g / 4096)
        y = mu + res
        if not y.isfinite().all() or y.abs().max() > 512:
            raise ValueError("invalid latent coefficients")
        return y, (hw, shape, g, zh, parts[0], res)

    @torch.inference_mode()
    def portable(self, raw):
        y, (hw, shape, g, zh, side, res) = self.unpack(raw)
        sigma = self.stable_hyper(zh.double()).chunk(2, 1)[0]
        converted = self.pack(hw, shape, (side, sigma, res), g)
        recovered, _ = self.unpack(converted)
        if not torch.equal(recovered, y):
            raise ValueError("changed latents during entropy transcode")
        return converted

    @torch.inference_mode()
    def decode(self, raw):
        y, (hw, *_) = self.unpack(raw)
        out, _ = self.net.synthesis(y.to(self.device))
        return F.interpolate(out, hw, mode="bicubic", align_corners=False).clamp(0, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["encode", "decode"])
    parser.add_argument("model")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=float, default=0.054)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.output.resolve() in {args.source.resolve(), Path(args.model).resolve()}:
        parser.error("Use an output path different from the source and model.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    codec = Codec(args.model, args.device)
    if args.action == "encode":
        x = read_image(args.source, args.device)
        data = codec.encode(x, args.budget)
        print(len(data), "bytes", 8 * len(data) / (x.shape[2] * x.shape[3]), "bpp")
        args.output.write_bytes(data)
    else:
        if not cv2.imwrite(
            str(args.output), to_bgr(codec.decode(args.source.read_bytes()))
        ):
            raise IOError(args.output)
