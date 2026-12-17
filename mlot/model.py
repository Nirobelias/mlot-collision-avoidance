"""A small MobileNetV2-style network for 96x96 grey images.

The paper trained MobileNetV2 in Edge Impulse Studio. This one is written in
PyTorch so that the whole chain is open: train, export, and run in plain C++.

Outputs: `grid` (6, 12, 12) with three class scores, log pixel height, and the
offset of the object's centre from the cell centre; `lines` (2) for the left and
right road line.
"""
import torch
import torch.nn as nn

GRID, STRIDE = 12, 8


class CBR(nn.Sequential):
    def __init__(self, i, o, k=3, s=1, g=1, act=True):
        super().__init__(nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o),
                         *([nn.ReLU6()] if act else []))


class Inverted(nn.Module):
    """Expand, filter each channel, project. The building block of MobileNetV2."""

    def __init__(self, i, o, s=1, t=4):
        super().__init__()
        self.skip = s == 1 and i == o
        self.f = nn.Sequential(CBR(i, i * t, 1), CBR(i * t, i * t, 3, s, i * t), CBR(i * t, o, 1, act=False))

    def forward(self, x):
        return x + self.f(x) if self.skip else self.f(x)


class RoadNet(nn.Module):
    def __init__(self, drop=.15):
        super().__init__()
        self.body = nn.Sequential(CBR(1, 8, 3, 2), Inverted(8, 12, 2), Inverted(12, 12), Inverted(12, 24, 2),
                                  Inverted(24, 24), Inverted(24, 24), Inverted(24, 32), Inverted(32, 32))
        self.context = nn.Sequential(CBR(32, 32, 3, 2, 32), CBR(32, 48, 1))
        self.drop = nn.Dropout(drop)
        self.grid = nn.Conv2d(32, 6, 1)
        self.lines = nn.Linear(48 * 36, 2)
        nn.init.constant_(self.grid.bias[:3], -4.0)

    def forward(self, x):
        f = self.body(x)
        return self.grid(self.drop(f)), self.lines(self.drop(self.context(f).flatten(1)))


def to_input(img):
    """uint8 grey image(s) to what the network expects."""
    return img.astype("float32")[..., None, :, :] / 127.5 - 1


def loss(grid, lines, labels, seen):
    """labels: one (n, 4) array per image with class, centre x, centre y, height in pixels."""
    b = len(labels)
    heat = torch.zeros(b, 3, GRID, GRID)
    reg, mask = torch.zeros(b, 3, GRID, GRID), torch.zeros(b, GRID, GRID, dtype=torch.bool)
    ignore = torch.zeros(b, GRID, GRID, dtype=torch.bool)
    for i, L in enumerate(labels):
        for c, x, y, h in L:  # far to near, so the nearest object owns a shared cell
            gx, gy = int(x // STRIDE), int(y // STRIDE)
            if not (0 <= gx < GRID and 0 <= gy < GRID):
                continue
            ignore[i, max(0, gy - 1):gy + 2, max(0, gx - 1):gx + 2] = True
            heat[i, :, gy, gx] = 0
            heat[i, int(c), gy, gx] = 1
            reg[i, :, gy, gx] = torch.tensor([torch.log(torch.tensor(h / 16.0)), x / STRIDE - gx - .5, y / STRIDE - gy - .5])
            mask[i, gy, gx] = True
    p = grid[:, :3].sigmoid()
    pt = torch.where(heat > 0, p, 1 - p)
    w = torch.where(heat > 0, .8, .2) * torch.where(ignore & ~mask, .15, 1.0)[:, None]
    bce = nn.functional.binary_cross_entropy_with_logits(grid[:, :3], heat, reduction="none")
    n = mask.sum().clamp(min=1)
    l_heat = (w * (1 - pt) ** 2 * bce).sum() / n
    l_reg = nn.functional.smooth_l1_loss(grid[:, 3:].permute(0, 2, 3, 1)[mask], reg.permute(0, 2, 3, 1)[mask], beta=.1) \
        if mask.any() else grid.sum() * 0
    return l_heat, l_reg, nn.functional.binary_cross_entropy_with_logits(lines, seen)
