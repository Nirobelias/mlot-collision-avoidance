"""Train RoadNet on generated camera views, then export ONNX and a C++ header.

    python train.py
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from export import export_header
from mlot.model import RoadNet, loss, to_input
from mlot.scene import camera_noise, draw, lines_visible, random_view


class Stream(IterableDataset):
    def __init__(self, seed):
        self.seed = seed

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, w.id if w else 0])
        while True:
            v = random_view(rng)
            img, lab = draw(v, rng)
            lab = [l for l in lab if 0 <= l[1] < 96 and l[3] >= 6]
            yield to_input(camera_noise(img, rng)), lab, np.array(lines_visible(v), np.float32)


def collate(b):
    return torch.from_numpy(np.stack([x[0] for x in b])), [x[1] for x in b], torch.from_numpy(np.stack([x[2] for x in b]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=4e-3)
    a = ap.parse_args()
    torch.manual_seed(0)
    net = RoadNet()
    print(f"{sum(p.numel() for p in net.parameters()):,} parameters")
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=.1)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.998), use_buffers=True)
    data, t0, avg = iter(DataLoader(Stream(1), a.batch, collate_fn=collate, num_workers=1)), time.time(), np.zeros(3)
    for step in range(1, a.steps + 1):
        x, lab, seen = next(data)
        parts = loss(*net(x), lab, seen)
        opt.zero_grad(); (parts[0] + 2 * parts[1] + parts[2]).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step(); sched.step(); ema.update_parameters(net)
        avg += [float(p.detach()) for p in parts]
        if step % 200 == 0:
            print(step, "heat %.3f  box %.4f  lines %.3f" % tuple(avg / 200), f"{time.time() - t0:.0f}s", flush=True); avg[:] = 0
    net = ema.module.eval()
    Path("models").mkdir(exist_ok=True)
    torch.save(net.state_dict(), "models/roadnet.pt")
    torch.onnx.export(net, torch.zeros(1, 1, 96, 96), "models/roadnet.onnx", input_names=["image"],
                      output_names=["grid", "lines"], opset_version=17, dynamo=False)
    export_header(net, "firmware/include/roadnet_weights.h")
