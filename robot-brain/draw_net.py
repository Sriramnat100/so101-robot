"""draw_net.py: draws a picture of a brain's neural net. YOU DON'T NEED TO READ THIS FILE.

The judge calls it for you: any brain with a self.net gets a picture saved next to its
graph (judge_results/bonus3_net.png and so on).

Want to see one right now, without training anything?
    python draw_net.py          draws an UNTRAINED 19 -> 64 -> 64 -> 6 net (Bonus 3's shape)

How to read the picture:
  - Left to right: your inputs -> hidden layer 1 -> hidden layer 2 -> the 6 joint answers.
  - Each line is one knob (weight). Blue = pushes the next number up, red = pushes it down.
    Thicker and darker = a bigger knob.
  - The hidden layers have 64 numbers each. Only the 16 busiest are drawn, or it's a hairball.
  - The bar chart shows roughly how much the net listens to each input:
    the total size of that input's knobs in the first layer.
"""

from pathlib import Path

import numpy as np

SHORT = ["pan", "lift", "elbow", "w_flex", "w_roll", "grip"]

# What each act() parameter turns into, as net inputs: (group name, input names).
PARAM_INPUTS = {
    "state": ("joints now", [f"{s} now" for s in SHORT]),
    "t": ("time", ["t"]),
    "van": ("van", ["van x", "van y"]),
    "box": ("box", ["box x", "box y"]),
    "grab_pose": ("grab pose", [f"grab {s}" for s in SHORT]),
    "drop_pose": ("drop pose", [f"drop {s}" for s in SHORT]),
}
GROUP_COLORS = {
    "joints now": "tab:blue",
    "time": "0.35",
    "van": "tab:orange",
    "box": "tab:brown",
    "grab pose": "tab:green",
    "drop pose": "tab:purple",
    "inputs": "0.35",
}


def guess_inputs(params, n_inputs):
    """Names the net's inputs from act()'s parameter order (state, t, then the rest).
    If the count doesn't add up, falls back to 'in 1', 'in 2', ..."""
    names, groups = [], []
    for p in params:
        if p in PARAM_INPUTS:
            group, ns = PARAM_INPUTS[p]
            names += ns
            groups += [group] * len(ns)
    if len(names) != n_inputs:
        return [f"in {i + 1}" for i in range(n_inputs)], ["inputs"] * n_inputs
    return names, groups


def draw_net(net, path, title="", params=("state", "t", "grab_pose", "drop_pose"), max_hidden=16, note=""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch.nn as nn
    from matplotlib.collections import LineCollection

    layers = [m for m in net.modules() if isinstance(m, nn.Linear)]
    if not layers:
        raise ValueError("no nn.Linear layers in this net")
    W = [layer.weight.detach().cpu().numpy() for layer in layers]  # each is (out, in)
    sizes = [W[0].shape[1]] + [w.shape[0] for w in W]
    knobs = sum(p.numel() for p in net.parameters())
    in_names, in_groups = guess_inputs(params, sizes[0])
    out_names = SHORT if sizes[-1] == 6 else [f"out {i + 1}" for i in range(sizes[-1])]
    last = len(sizes) - 1

    # Which neurons to draw in each column: all inputs/outputs, the busiest hidden ones.
    shown = []
    for k, n in enumerate(sizes):
        if k in (0, last) or n <= max_hidden:
            shown.append(np.arange(n))
        else:
            busy = np.abs(W[k - 1]).sum(axis=1) + np.abs(W[k]).sum(axis=0)
            shown.append(np.sort(np.argsort(busy)[-max_hidden:]))
    ys = [np.linspace(1, 0, len(s)) if len(s) > 1 else np.array([0.5]) for s in shown]

    fig = plt.figure(figsize=(17, 9.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.2, 1], wspace=0.08)
    ax = fig.add_subplot(gs[0, 0])

    # Lines = knobs, drawn faint-to-strong so the big ones end up on top.
    for k, w in enumerate(W):
        block = w[np.ix_(shown[k + 1], shown[k])]  # (shown out, shown in)
        biggest = np.abs(block).max() or 1.0
        segs, colors, widths, strength = [], [], [], []
        for b in range(block.shape[0]):
            for a in range(block.shape[1]):
                s = abs(block[b, a]) / biggest
                segs.append([(k, ys[k][a]), (k + 1, ys[k + 1][b])])
                rgb = (0.12, 0.38, 0.85) if block[b, a] > 0 else (0.85, 0.2, 0.15)
                colors.append((*rgb, 0.04 + 0.86 * s**1.6))
                widths.append(0.3 + 2.4 * s)
                strength.append(s)
        order = np.argsort(strength)
        ax.add_collection(LineCollection([segs[i] for i in order], colors=[colors[i] for i in order],
                                         linewidths=[widths[i] for i in order], zorder=1))

    # Dots = numbers. Inputs colored by group, hidden white, outputs black.
    for k in range(len(sizes)):
        if k == 0:
            face = [GROUP_COLORS[g] for g in in_groups]
        elif k == last:
            face = ["0.15"] * len(shown[k])
        else:
            face = ["white"] * len(shown[k])
        ax.scatter([k] * len(shown[k]), ys[k], s=170, c=face, edgecolors="black", linewidths=1, zorder=3)

    for y, name, group in zip(ys[0], in_names, in_groups):
        ax.text(-0.06, y, name, ha="right", va="center", fontsize=9, color=GROUP_COLORS[group], fontweight="bold")
    for y, name in zip(ys[last], out_names):
        ax.text(last + 0.06, y, name, ha="left", va="center", fontsize=10, fontweight="bold")

    for k, n in enumerate(sizes):
        if k == 0:
            label = f"{n} inputs"
        elif k == last:
            label = f"{n} answers\n(where each joint\nshould go next)"
        else:
            label = f"hidden layer {k}\n{n} numbers, then ReLU\n(only {len(shown[k])} drawn)" if len(shown[k]) < n \
                else f"hidden layer {k}\n{n} numbers, then ReLU"
        ax.text(k, -0.07, label, ha="center", va="top", fontsize=10)
    for k, w in enumerate(W):
        ax.text(k + 0.5, 1.045, f"{w.size + w.shape[0]:,} knobs", ha="center", fontsize=9, color="0.35")

    ax.set_xlim(-0.75, last + 0.45)
    ax.set_ylim(-0.24, 1.08)
    ax.axis("off")

    # Bar chart: how much the first layer listens to each input.
    bx = fig.add_subplot(gs[0, 1])
    listen = np.abs(W[0]).sum(axis=0)
    listen = listen / (listen.max() or 1.0)
    rows = np.arange(len(in_names))
    bx.barh(rows, listen, color=[GROUP_COLORS[g] for g in in_groups])
    bx.set_yticks(rows)
    bx.set_yticklabels(in_names, fontsize=9)
    bx.invert_yaxis()
    bx.set_xlim(0, 1.05)
    bx.set_xlabel("biggest = 1")
    bx.set_title("How much the net listens to each input\n(rough: total knob size in layer 1)", fontsize=10)
    bx.grid(axis="x", alpha=0.3)

    head = f"{title}    " if title else ""
    fig.suptitle(f"{head}{' → '.join(map(str, sizes))}    ({knobs:,} knobs)", fontsize=16, fontweight="bold")
    foot = "Each line is a knob.  Blue = pushes the next number up,  red = pushes it down,  thicker = bigger knob."
    fig.text(0.5, 0.015, foot + (f"\n{note}" if note else ""), ha="center", fontsize=10)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    import subprocess
    import sys

    import torch
    import torch.nn as nn

    torch.manual_seed(0)
    example = nn.Sequential(nn.Linear(19, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 6))
    out = Path(__file__).resolve().parent / "judge_results" / "untrained_net.png"
    draw_net(example, out, title="Untrained example",
             note="UNTRAINED: these knobs are random. Train a brain with the judge to see real ones.")
    print(f"net picture: {out}")
    if sys.platform == "darwin":
        subprocess.run(["open", str(out)], check=False)
