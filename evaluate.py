"""Measure the network and the whole braking loop in simulation. Writes docs/results.json and docs/stopping.png."""
import json
from pathlib import Path

import numpy as np

from mlot.controller import Controller
from mlot.detect import Eyes
from mlot.physics import braking_distance, fit_distance, paper_distance_cm, stopping_distance
from mlot.scene import CLASSES, camera_noise, draw, lines_visible, random_view
from mlot.simulate import drive

eyes = Eyes()


def network(n=3000):
    """Objects up to 120 cm away whose centre is in the picture, on images never used in training."""
    rng = np.random.default_rng(424242)
    conf = np.zeros((4, 4), int)                  # rows: true class or nothing; columns: found class or missed
    lines, err, hs, ds = np.zeros(2), [], [], []
    for _ in range(n):
        v = random_view(rng)
        img, lab = draw(v, rng)
        found, left, right = eyes(camera_noise(img, rng))
        lines += np.array([left, right]) == lines_visible(v)
        lab = sorted([l for l in lab if 2 <= l[1] < 94 and l[3] >= 9], key=lambda l: -l[3])
        near = [l for l in lab if not any(abs(o[1] - l[1]) < o[3] * .5 and o[3] > l[3] * 1.2 for o in lab)]
        used = set()
        for c, x, y, h in lab:
            hit = [i for i, f in enumerate(found) if i not in used and abs(f.x - x) < max(8, h * .4) and abs(f.y - y) < max(8, h * .4)]
            if hit:
                i = min(hit, key=lambda i: abs(found[i].x - x)); used.add(i)
            if (c, x, y, h) not in near:
                continue                          # mostly hidden behind something closer
            conf[c, found[i].cls if hit else 3] += 1
            if hit and found[i].cls == c:
                err.append(abs(found[i].height - h) / h)
                if c == 0 and h < 70:
                    hs.append(found[i].height); ds.append(74 * 17 / h)
        conf[3, :3] += np.bincount([f.cls for i, f in enumerate(found) if i not in used and f.height >= 9], minlength=3)[:3]
    seen = conf[:3]
    (a, b), k = fit_distance(hs, ds)
    return dict(images=n, objects=int(seen.sum()), correct=float(np.trace(seen[:, :3]) / seen.sum()),
                missed=float(seen[:, 3].sum() / seen.sum()), false_alarms_per_100_images=float(100 * conf[3].sum() / n),
                median_height_error=float(np.median(err)), road_line_accuracy=(lines / n).tolist(),
                confusion=conf.tolist(), classes=CLASSES + ["none"],
                pedestrian_calibration=dict(line=[a, b], pinhole_k=k))


def loop(runs=12):
    """The paper's 50 cm setting at several speeds and camera-to-brake delays."""
    out = []
    for late in (.797, .4, .2):
        for v in (.3, .4, .5, .6):
            r = [drive(eyes, v=v, cls=i % 3, latency_s=late, controller=Controller(fixed_gap_m=.5), seed=100 + i) for i in range(runs)]
            gaps = [x.gap_cm for x in r if x.stopped]
            out.append(dict(delay_s=late, speed=v, runs=runs, stopped=sum(x.stopped for x in r), hit=sum(x.hit for x in r),
                            mean_gap_cm=float(np.mean(gaps)) if gaps else None, predicted_gap_cm=50 - 100 * stopping_distance(v, late)))
    return out


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    for late, c in ((.2, "#1238c4"), (.4, "#c77700"), (.797, "#c5352c")):
        q = [r for r in rows if r["delay_s"] == late]
        ax.plot([r["speed"] for r in q], [max(0, r["predicted_gap_cm"]) for r in q], "--", color=c, lw=1)
        ax.plot([r["speed"] for r in q], [r["mean_gap_cm"] or 0 for r in q], "o-", color=c, lw=2)
        ax.annotate(f"{late * 1000:.0f} ms delay", (q[-1]["speed"], q[-1]["mean_gap_cm"] or 0), xytext=(8, 0), textcoords="offset points", color=c, va="center")
    ax.set(xlabel="Speed (m/s)", ylabel="Space left in front of the car (cm)", xlim=(.28, .72), ylim=(-1, 50), xticks=[.3, .4, .5, .6])
    ax.set_title("A slow reaction uses up most of the 50 cm", loc="left", fontweight="bold")
    ax.text(.285, 1.5, "Dots: simulated with the network. Dashed: 50 cm minus eq. 4.", fontsize=8, color="#555")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig("docs/stopping.png")


if __name__ == "__main__":
    Path("docs").mkdir(exist_ok=True)
    rows = loop()
    res = dict(note="Simulation only. Not measured on a car.", network=network(), braking=rows,
               table2=[dict(speed=v, computed_m=round(braking_distance(v, 3.919 / 9.814), 4)) for v in (.6, .5, .4, .3)],
               paper_eq2_at_59px_cm=round(paper_distance_cm(59), 1))
    Path("docs/results.json").write_text(json.dumps(res, indent=2))
    plot(rows)
    print(json.dumps(res, indent=1))
