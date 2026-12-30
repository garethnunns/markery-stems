"""BS Roformer, written out for Core ML.

The same sums as lucidrains' BS-RoFormer (MIT) as MVSEP trained it, with three
changes for the sake of the Mac:

- The spectrum goes in and masks come out: the Fourier transforms are left to
  whoever is calling, as Core ML has no complex numbers.
- Bands of the same width are worked out together, so there are 7 steps rather
  than 62.
- The trunk, which is most of the work, is apart from the head for each stem,
  so only the stems that are wanted are loaded and run.
"""

from itertools import groupby

import torch
from torch import nn
import torch.nn.functional as F

BANDS = [2] * 24 + [4] * 12 + [12] * 8 + [24] * 8 + [48] * 8 + [128, 129]
DIM, HEADS, HEAD_DIM, DEPTH = 256, 8, 64, 12
FFT, HOP, RATE = 2048, 512, 44_100
# For each band: both channels, real and imaginary.
WIDTHS = [4 * band for band in BANDS]
# (width, how many in a row)
GROUPS = [(width, len(list(same))) for width, same in groupby(WIDTHS)]


def normalise(x, gamma):
    # Divided by the largest first, or the squares don't fit in half precision.
    x = x / x.abs().amax(-1, keepdim=True).clamp(min=1e-6)
    return x / x.square().sum(-1, keepdim=True).sqrt().clamp(min=1e-3) * gamma


class Norm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # the original's gamma, times the square root of the size
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return normalise(x, self.gamma)


class Attention(nn.Module):
    """Along one direction, for a fixed length."""

    def __init__(self, length):
        super().__init__()
        self.length = length
        self.norm = Norm(DIM)
        self.q = nn.Linear(DIM, HEADS * HEAD_DIM, bias=False)
        self.k = nn.Linear(DIM, HEADS * HEAD_DIM, bias=False)
        self.v = nn.Linear(DIM, HEADS * HEAD_DIM, bias=False)
        self.gates = nn.Linear(DIM, HEADS)
        self.out = nn.Linear(HEADS * HEAD_DIM, DIM, bias=False)
        speeds = 10_000 ** (-torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM)
        angles = torch.arange(length, dtype=torch.float64)[:, None] * speeds
        self.register_buffer("cos", angles.cos().float(), persistent=False)
        self.register_buffer("sin", angles.sin().float(), persistent=False)

    def split(self, x):
        return x.reshape(-1, self.length, HEADS, HEAD_DIM).transpose(1, 2)

    def rotate(self, x):
        # The weights are put in order as they're loaded, so that each pair is
        # one from the first half and one from the second.
        a, b = x.chunk(2, dim=-1)
        return torch.cat([a * self.cos - b * self.sin, b * self.cos + a * self.sin], dim=-1)

    def forward(self, x):
        x = self.norm(x)
        q, k = self.rotate(self.split(self.q(x))), self.rotate(self.split(self.k(x)))
        out = F.scaled_dot_product_attention(q, k, self.split(self.v(x)))
        out = out * self.gates(x).sigmoid().transpose(1, 2).unsqueeze(-1)
        return self.out(out.transpose(1, 2).reshape(-1, self.length, HEADS * HEAD_DIM))


class Block(nn.Module):
    def __init__(self, length):
        super().__init__()
        self.attention = Attention(length)
        self.norm = Norm(DIM)
        self.up = nn.Linear(DIM, 4 * DIM)
        self.down = nn.Linear(4 * DIM, DIM)

    def forward(self, x):
        x = x + self.attention(x)
        return x + self.down(F.gelu(self.up(self.norm(x))))


class Trunk(nn.Module):
    """(1, frames, 4100) of spectrum to (62, frames, 256) of features."""

    def __init__(self, frames):
        super().__init__()
        self.frames = frames
        self.gammas = nn.ParameterList([nn.Parameter(torch.ones(n, 1, w)) for w, n in GROUPS])
        self.weights = nn.ParameterList([nn.Parameter(torch.zeros(n, w, DIM)) for w, n in GROUPS])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(n, 1, DIM)) for _, n in GROUPS])
        self.time = nn.ModuleList([Block(frames) for _ in range(DEPTH)])
        self.freq = nn.ModuleList([Block(len(BANDS)) for _ in range(DEPTH)])
        self.norm = Norm(DIM)

    def forward(self, spectrum):
        parts = spectrum.split([w * n for w, n in GROUPS], dim=-1)
        bands = []
        for part, (w, n), gamma, weight, bias in zip(parts, GROUPS, self.gammas, self.weights, self.biases):
            part = part.reshape(self.frames, n, w).transpose(0, 1)
            bands.append(torch.matmul(normalise(part, gamma), weight) + bias)
        x = torch.cat(bands, dim=0)
        for time, freq in zip(self.time, self.freq):
            x = freq(time(x).transpose(0, 1)).transpose(0, 1)
        return self.norm(x)


class Head(nn.Module):
    """(62, frames, 256) of features to one stem's mask, shaped as the spectrum."""

    def __init__(self, frames):
        super().__init__()
        self.frames = frames
        n = len(BANDS)
        self.weight = nn.Parameter(torch.zeros(n, DIM, 2 * DIM))
        self.bias = nn.Parameter(torch.zeros(n, 1, 2 * DIM))
        self.weights = nn.ParameterList([nn.Parameter(torch.zeros(n, 2 * DIM, 2 * w)) for w, n in GROUPS])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(n, 1, 2 * w)) for w, n in GROUPS])

    def forward(self, features):
        x = (torch.matmul(features, self.weight) + self.bias).tanh()
        masks = []
        for part, (w, n), weight, bias in zip(x.split([n for _, n in GROUPS]), GROUPS, self.weights, self.biases):
            mask, gate = (torch.matmul(part, weight) + bias).chunk(2, dim=-1)
            masks.append((mask * gate.sigmoid()).transpose(0, 1).reshape(1, self.frames, w * n))
        return torch.cat(masks, dim=-1)


def _bands():
    """For each group, the places of its bands."""
    first = 0
    for _, n in GROUPS:
        yield range(first, first + n)
        first += n


@torch.no_grad()
def load_trunk(state, frames):
    trunk = Trunk(frames)
    for place, bands in enumerate(_bands()):
        name = "band_split.to_features.{}.{}"
        width = GROUPS[place][0]
        trunk.gammas[place].copy_(torch.stack([state[name.format(b, "0.gamma")] for b in bands])[:, None] * width**0.5)
        trunk.weights[place].copy_(torch.stack([state[name.format(b, "1.weight")].T for b in bands]))
        trunk.biases[place].copy_(torch.stack([state[name.format(b, "1.bias")] for b in bands])[:, None])
    trunk.norm.gamma.copy_(state["final_norm.gamma"] * DIM**0.5)
    # pairs are next to each other in the original
    order = torch.cat([torch.arange(0, HEAD_DIM, 2), torch.arange(1, HEAD_DIM, 2)])
    order = torch.cat([order + head * HEAD_DIM for head in range(HEADS)])
    for layer in range(DEPTH):
        for way, block in enumerate([trunk.time[layer], trunk.freq[layer]]):
            of = lambda name: state[f"layers.{layer}.{way}.layers.0.{name}"]
            attention = block.attention
            q, k, v = of("0.to_qkv.weight").chunk(3)
            attention.q.weight.copy_(q[order])
            attention.k.weight.copy_(k[order])
            attention.v.weight.copy_(v)
            attention.norm.gamma.copy_(of("0.norm.gamma") * DIM**0.5)
            attention.gates.weight.copy_(of("0.to_gates.weight"))
            attention.gates.bias.copy_(of("0.to_gates.bias"))
            attention.out.weight.copy_(of("0.to_out.0.weight"))
            block.norm.gamma.copy_(of("1.net.0.gamma") * DIM**0.5)
            block.up.weight.copy_(of("1.net.1.weight"))
            block.up.bias.copy_(of("1.net.1.bias"))
            block.down.weight.copy_(of("1.net.4.weight"))
            block.down.bias.copy_(of("1.net.4.bias"))
    return trunk.eval()


@torch.no_grad()
def load_head(state, stem, frames):
    """`stem` is its place in the model's list."""
    head = Head(frames)
    of = lambda band, name: state[f"mask_estimators.{stem}.to_freqs.{band}.0.{name}"]
    bands_all = range(len(BANDS))
    head.weight.copy_(torch.stack([of(b, "0.weight").T for b in bands_all]))
    head.bias.copy_(torch.stack([of(b, "0.bias") for b in bands_all])[:, None])
    for place, bands in enumerate(_bands()):
        head.weights[place].copy_(torch.stack([of(b, "2.weight").T for b in bands]))
        head.biases[place].copy_(torch.stack([of(b, "2.bias") for b in bands])[:, None])
    return head.eval()


WINDOW = torch.hann_window(FFT)


def spectrum(audio):
    """(2, samples) to (1, frames, 4100): for each frequency, left then right,
    each real then imaginary."""
    s = torch.view_as_real(torch.stft(audio, FFT, HOP, window=WINDOW, return_complex=True))
    return s.permute(2, 1, 0, 3).reshape(1, s.shape[2], -1)


def audio(spectrum, mask, samples):
    """The stem's sound, from the mask and what it's a mask of."""
    shape = (spectrum.shape[1], FFT // 2 + 1, 2, 2)
    s = torch.view_as_complex(spectrum.reshape(shape).contiguous()) * torch.view_as_complex(
        mask.reshape(shape).contiguous())
    s = s.permute(2, 1, 0).clone()
    s[:, 0] = 0
    return torch.istft(s, FFT, HOP, window=WINDOW, length=samples)
