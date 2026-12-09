"""Draw the README figures from results/ (light and dark SVG each).

  python tools/figures.py            # writes figures/*.svg
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda name: os.path.join(ROOT, "results", name)
THEMES = {  # validated: categorical slots 1-3, GitHub page surfaces
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  series=["#257de0", "#f47230", "#00b894"], band="#f3f3f3"),
    "dark": dict(surface="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#262b33", axis="#474747",
                 series=["#338ced", "#e76624", "#00a888"], band="#161b22"),
}
TESTS = {"dakshina": "Everyday sentences", "banglatlit": "Casual chat",
         "book-dialogue": "Book dialogue", "book-prose": "Book prose"}


def axes(fig, ax, t, title=None):
    fig.patch.set_facecolor(t["surface"]); ax.set_facecolor(t["surface"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    ax.tick_params(colors=t["ink2"], labelsize=9, length=0)
    ax.yaxis.grid(True, color=t["grid"], linewidth=0.8); ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=t["ink"], fontsize=10, loc="left", pad=8)


def bar(ax, x, w, h, color):
    """Bar with rounded top corners (about 4 px) and a square base on the baseline.
    Call after the axis limits are set: the corner radius is converted from pixels to data units."""
    fig = ax.figure
    bb = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    px = fig.dpi / 72 * 3  # 3 pt corner
    rx, ry = px * (x1 - x0) / bb.width, px * (y1 - y0) / bb.height
    rx, ry = min(rx, w / 2), min(ry, h / 2)
    ax.add_patch(FancyBboxPatch((x, 0), w, h, boxstyle=f"round,pad=0,rounding_size={rx}",
                                mutation_aspect=ry / rx, fc=color, ec="none"))
    ax.add_patch(Rectangle((x, 0), w, h - ry, fc=color, ec="none"))


def save(fig, name, mode):
    fig.savefig(os.path.join(ROOT, "figures", f"{name}-{mode}.svg"), facecolor=fig.get_facecolor(),
                bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def loss(mode):
    t = THEMES[mode]
    rows = [l.split("\t") for l in open(R("training-loss.tsv"))]
    steps = [int(a) for a, _ in rows]; ys = [float(b) for _, b in rows]
    total = steps[-1]; per_step = 1.7e9 / total
    xs = [s * per_step / 1e9 for s in steps]
    fig, ax = plt.subplots(figsize=(7.6, 3.0)); axes(fig, ax, t)
    ax.axvspan(0.8 * xs[-1], xs[-1], color=t["band"], lw=0)
    ax.text(0.8 * xs[-1] + 0.015, 6.35, "learning-rate decay\n30% conversational text", color=t["ink2"], fontsize=8.5, va="top")
    ax.plot(xs, ys, color=t["series"][0], lw=2)
    ax.set_xlim(0, xs[-1]); ax.set_ylim(4.8, 6.5)
    ax.set_xlabel("training tokens (billions)", color=t["ink2"], fontsize=9)
    ax.set_ylabel("training loss (nats per word)", color=t["ink2"], fontsize=9)
    ax.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]), xytext=(-4, -14), textcoords="offset points",
                color=t["ink"], fontsize=8.5, ha="right")
    save(fig, "training-loss", mode)


def next_word(mode):
    t = THEMES[mode]
    d = json.load(open(R("next-word.json")))["tests"]
    keys = list(TESTS)
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
    for k, (ax, title) in enumerate(zip(axs, ("Top-1", "Top-3"))):
        axes(fig, ax, t, title)
        ax.set_xticks(range(len(keys))); ax.set_xticklabels([TESTS[x].replace(" ", "\n", 1) for x in keys])
        ax.set_xlim(-0.6, len(keys) - 0.4); ax.set_ylim(0, 31)
    fig.canvas.draw()
    for k, ax in enumerate(axs):
        for i, key in enumerate(keys):
            for j, (src, color) in enumerate((("obadh_lm", t["series"][0]), ("ngram", t["series"][1]))):
                v = d[key][src][k]; x = i + (j - 1) * 0.36 + 0.02  # 0.02 gap between the pair
                bar(ax, x, 0.34, v, color)
                ax.text(x + 0.17, v + 0.6, f"{v:.1f}", ha="center", va="bottom", color=t["ink"], fontsize=7.5)
    axs[0].set_ylabel("correct next word (%)", color=t["ink2"], fontsize=9)
    h = [Rectangle((0, 0), 1, 1, fc=t["series"][0]), Rectangle((0, 0), 1, 1, fc=t["series"][1])]
    leg = fig.legend(h, ["obadh-lm", "n-gram (previous engine)"], loc="upper right", ncol=2, frameon=False,
                     fontsize=8.5, bbox_to_anchor=(0.99, 1.04))
    for tx in leg.get_texts():
        tx.set_color(t["ink2"])
    save(fig, "next-word", mode)


def typed(mode):
    t = THEMES[mode]
    d = json.load(open(R("typed-letters.json")))
    keys = ["dakshina", "banglatlit", "book-dialogue"]
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.9), sharey=True)
    for ax, key in zip(axs, keys):
        axes(fig, ax, t, TESTS[key])
        for src, color, label in (("model", t["series"][0], "obadh-lm"), ("frequency", t["series"][1], "most frequent")):
            ys = [d[key]["by_letters"][src][str(n)][1] for n in range(4)]
            ax.plot(range(4), ys, color=color, lw=2, marker="o", ms=5.5, mec=t["surface"], mew=1.5, label=label)
            ax.annotate(f"{ys[-1]:.0f}", (3, ys[-1]), xytext=(6, 0), textcoords="offset points",
                        color=t["ink"], fontsize=8, va="center")
        ax.set_xticks(range(4)); ax.set_xlim(-0.2, 3.45); ax.set_ylim(0, 100)
        ax.set_xlabel("letters typed", color=t["ink2"], fontsize=9)
    axs[0].set_ylabel("word in top 3 (%)", color=t["ink2"], fontsize=9)
    leg = fig.legend(*axs[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, fontsize=8.5,
                     bbox_to_anchor=(0.99, 1.06))
    for tx in leg.get_texts():
        tx.set_color(t["ink2"])
    save(fig, "typed-letters", mode)


def context(mode):
    t = THEMES[mode]
    d = json.load(open(R("typed-letters.json")))
    keys = ["dakshina", "banglatlit", "book-dialogue"]
    fig, ax = plt.subplots(figsize=(7.6, 3.0)); axes(fig, ax, t)
    labels = [b["words"] for b in d[keys[0]]["by_context"]]
    ends = []
    for key, color in zip(keys, t["series"]):
        ys = [b["letters_0"][0] for b in d[key]["by_context"]]
        ax.plot(range(len(ys)), ys, color=color, lw=2, marker="o", ms=5.5, mec=t["surface"], mew=1.5, label=TESTS[key])
        ends.append([ys[-1], ys[-1]])
    ends.sort(key=lambda e: -e[0])
    for a, b in zip(ends, ends[1:]):  # keep end labels at least 1.3 points apart
        b[1] = min(b[1], a[1] - 1.3)
    for v, y in ends:
        ax.annotate(f"{v:.1f}", (len(labels) - 1, y), xytext=(9, 0), textcoords="offset points",
                    color=t["ink"], fontsize=8.5, va="center")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
    ax.set_xlim(-0.2, len(labels) - 0.5); ax.set_ylim(0, 26)
    ax.set_xlabel("words of context before the predicted word", color=t["ink2"], fontsize=9)
    ax.set_ylabel("top-1, no letters typed (%)", color=t["ink2"], fontsize=9)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    for tx in leg.get_texts():
        tx.set_color(t["ink2"])
    save(fig, "context-length", mode)


if __name__ == "__main__":
    plt.rcParams.update({"svg.fonttype": "none", "font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "svg.hashsalt": "obadh-lm"})
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    for mode in THEMES:
        loss(mode); next_word(mode); typed(mode); context(mode)
    print("figures written")
