"""Draw the training and generation flowcharts for the report -> figures/flowcharts.png"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

INK, ACCENT, SOFT = "#1f1d1a", "#f4c430", "#efece6"
plt.rcParams["font.family"] = "Calibri"
W, H, DW = 5.6, 0.95, 1.9     # box width, box height, diamond half-width (each chart is 10 units wide)
GAP = 0.42


def node(ax, x, y, kind, text, accent=False):
    """Draw one shape centred at (x, y). Returns its half-height so arrows can touch its edge."""
    if kind == "oval":
        ax.add_patch(FancyBboxPatch((x - 1.6, y - 0.32), 3.2, 0.64, boxstyle="round,pad=0,rounding_size=0.32",
                                    fc=SOFT, ec=INK, lw=1.1))
        half = 0.32
    elif kind == "diamond":
        ax.add_patch(Polygon([(x, y + 0.62), (x + DW, y), (x, y - 0.62), (x - DW, y)], fc="white", ec=INK, lw=1.1))
        half = 0.62
    else:
        w = W if kind == "box" else 2.3
        ax.add_patch(FancyBboxPatch((x - w / 2, y - H / 2), w, H, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=ACCENT if accent else "white", ec=INK, lw=1.1))
        half = H / 2
    ax.text(x, y, text, ha="center", va="center", fontsize=9.5, color=INK, linespacing=1.25)
    return half


def arrow(ax, points, label=None):
    """Arrow along a list of points; an optional yes/no label next to its start."""
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=INK, lw=1.1)
    ax.annotate("", xy=points[-1], xytext=points[-2], arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1))
    if label:
        ax.text(points[0][0] + 0.15, points[0][1] - 0.32, label, fontsize=8.5, color=INK, style="italic")


def chart(ax, title, steps, loop_from, loop_to, side=None):
    """steps: (kind, text, accent) top to bottom. The diamond at loop_from sends "yes" back up to loop_to.
    side: (diamond index, text, return index) for a "no" branch that goes right and back up."""
    ys, y = [], 0.0
    for kind, _, _ in steps:
        ys.append(y)
        y -= (1.24 if kind == "diamond" else H) + GAP
    halves = [node(ax, 5, yy, k, t, a) for (k, t, a), yy in zip(steps, ys)]
    for i in range(len(steps) - 1):                     # straight arrows down the middle
        label = None
        if steps[i][0] == "diamond":
            label = "yes" if side and i == side[0] else "no"
        arrow(ax, [(5, ys[i] - halves[i]), (5, ys[i + 1] + halves[i + 1])], label)

    left = 5 - DW                                        # loop-back arrow on the left side
    arrow(ax, [(left, ys[loop_from]), (0.6, ys[loop_from]), (0.6, ys[loop_to]), (5 - W / 2, ys[loop_to])])
    ax.text(left - 0.75, ys[loop_from] + 0.12, "yes", fontsize=8.5, color=INK, style="italic")

    if side:                                             # "no" branch: right, then back up to an earlier box
        i, text, back = side
        node(ax, 8.65, ys[i], "side", text)
        arrow(ax, [(5 + DW, ys[i]), (8.65 - 1.15, ys[i])])
        ax.text(5 + DW + 0.1, ys[i] + 0.12, "no", fontsize=8.5, color=INK, style="italic")
        arrow(ax, [(8.65, ys[i] + H / 2), (8.65, ys[back]), (5 + W / 2, ys[back])])

    ax.set_xlim(0, 10)
    ax.set_ylim(min(ys) - 0.6, 0.6)
    ax.set_title(title, fontsize=13, fontweight="bold", color=INK, pad=4)
    ax.axis("off")


fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 9.6))
chart(a, "A. Training (done once, on a GPU)", [
    ("oval", "Start", False),
    ("box", "Load 11,191 emoji latents\nwith their names and keywords", False),
    ("box", "Pick a random batch of 128 emojis; make a\nrandom caption for each (10% left empty)", False),
    ("box", "CLIP turns each caption into text vectors", False),
    ("box", "Pick a random noise level t and mix:\nxₜ = (1 − t) · x₀ + t · noise", False),
    ("box", "U-Net predicts the velocity  v̂", True),
    ("box", "loss = average of (v̂ − (noise − x₀))²", False),
    ("box", "Backpropagate, update weights (AdamW),\nupdate the EMA copy", False),
    ("diamond", "step < 100,000 ?", False),
    ("box", "Save the final (EMA) model", False),
    ("oval", "End", False),
], loop_from=8, loop_to=2)
chart(b, "B. Generation (every time you press Generate)", [
    ("oval", "Start", False),
    ("box", "Read prompt, style, steps N,\nguidance w and seed", False),
    ("diamond", "Settings valid ?", False),
    ("box", "Add the style tag; CLIP encodes\nthe prompt and an empty prompt", False),
    ("box", "x = random noise from the seed,  t = 1", False),
    ("box", "U-Net predicts  v_cond  and  v_uncond", True),
    ("box", "Guidance (strength w):\nv = v_uncond + w · (v_cond − v_uncond)", False),
    ("box", "Euler step:  x = x − Δt · v ,  t = t − Δt\nshow the live preview", False),
    ("diamond", "More steps left ?", False),
    ("box", "VAE decodes x into a 256 × 256 emoji", False),
    ("oval", "Show and save; End", False),
], loop_from=8, loop_to=5, side=(2, "Show what is\nwrong; ask again", 1))
fig.tight_layout(w_pad=2.0)
fig.savefig("figures/flowcharts.png", dpi=220, bbox_inches="tight", facecolor="white")
print("saved figures/flowcharts.png")
