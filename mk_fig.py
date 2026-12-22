"""Builds the README figures in assets/ from the JSON files in results/."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RESULTS = Path("results")
ASSETS = Path("assets")
DPI = 300

INK, INK_2 = "#191919", "#666666"
GRID, AXIS, CONNECT, HIGHLIGHT = "#e7e7e7", "#c2c2c2", "#c2c2c2", "#f3f7fd"
LOGP, REWARD = "#84b9f3", "#1b64be"  # one blue ramp: paper's scoring (light) -> ours (dark)
LABELS = {"logp": "Paper's scoring (log-likelihood)", "reward": "Our scoring (implicit reward)"}

ADAPTERS = [
    ("gpt2_beta0.1_nfull", "GPT-2, DPO"),
    ("sft_dpo_gpt2_b001", "GPT-2, SFT then DPO (β 0.01)"),
    ("sft_dpo_gpt2", "GPT-2, SFT then DPO (β 0.1)"),
    ("sft_dpo_gpt2_b05", "GPT-2, SFT then DPO (β 0.5)"),
    ("Qwen2.5-1.5B-Instruct_beta0.1_nfull", "Qwen 1.5B, DPO"),
    ("sft_dpo_qwen_b05", "Qwen 1.5B, SFT then DPO (β 0.5)"),
]

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 12,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 1,
    "xtick.color": INK_2,
    "ytick.color": INK,
    "xtick.labelsize": 11,
    "ytick.labelsize": 12,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(x: float) -> float:
    return 100 * x


def style(ax, grid_axis: str = "x") -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def dot(ax, x, y, color, size=11, zorder=3):
    ax.plot(x, y, "o", color=color, markersize=size, markeredgecolor="white",
            markeredgewidth=2, zorder=zorder)


def legend_handles():
    return [Line2D([], [], marker="o", linestyle="", markersize=11, color=c,
                   markeredgecolor="white", markeredgewidth=2, label=LABELS[k])
            for k, c in (("logp", LOGP), ("reward", REWARD))]


def header(fig, title: str, subtitle: str, sub_y: float) -> None:
    fig.text(0.015, 0.975, title, fontsize=17, fontweight="semibold", va="top")
    fig.text(0.015, sub_y, subtitle, fontsize=12, color=INK_2, va="top", linespacing=1.4)


def percent_axis(ax, chance_label: bool = False) -> None:
    def fmt(v, _):
        return "50%\ncoin flip" if chance_label and round(v) == 50 else f"{v:.0f}%"
    ax.xaxis.set_major_formatter(fmt)


def save(fig, name: str) -> None:
    fig.savefig(ASSETS / name, dpi=DPI)
    plt.close(fig)


def scorer_comparison() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
    rows = list(range(len(ADAPTERS)))[::-1]
    for ax, split, name in zip(axes, ("validation", "test"),
                               ("Validation set (507 caption pairs)", "Test set (513 caption pairs)")):
        style(ax)
        for y, (run, _) in zip(rows, ADAPTERS):
            r = load(RESULTS / "eval" / f"{run}_{split}.json")["results"]
            a, b = pct(r["logp"]["accuracy"]), pct(r["reward"]["accuracy"])
            ax.plot([a, b], [y, y], color=CONNECT, linewidth=2.5, zorder=2, solid_capstyle="round")
            dot(ax, a, y, LOGP)
            dot(ax, b, y, REWARD)
            ax.text(b + 0.55, y, f"+{b - a:.1f}", va="center", fontsize=11.5, color=INK_2)
        ax.set_xlim(50, 67)
        ax.set_xticks(range(50, 67, 4))
        percent_axis(ax, chance_label=True)
        ax.set_title(name, loc="left", fontsize=12.5, color=INK_2, pad=10)
    axes[0].set_yticks(rows, [label for _, label in ADAPTERS])
    axes[0].set_ylim(-0.7, len(ADAPTERS) - 0.3)
    header(fig, "Same models, better scoring: every one picks the funnier caption more often",
           "How often each model agrees with the human-preferred caption. Light dot = the paper's "
           "way of scoring,\ndark dot = scoring with the reward DPO actually learns. "
           "The number is the gain in percentage points.", sub_y=0.915)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.0), fontsize=12, columnspacing=2.5)
    fig.subplots_adjust(left=0.205, right=0.975, top=0.75, bottom=0.18, wspace=0.12)
    save(fig, "scorer_comparison.png")


def seed_robustness() -> None:
    data = [load(RESULTS / f"gpt2_dpo_uncanny{s}.json") for s in ("", "_s1", "_s2")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, split, name in zip(axes, ("val", "test"),
                               ("Validation set (507 caption pairs)", "Test set (513 caption pairs)")):
        style(ax)
        for y, (key, color) in enumerate(((f"{split}_post", LOGP), (f"{split}_post_reward", REWARD))):
            vals = [pct(d[key]["accuracy"]) for d in data]
            mean = sum(vals) / len(vals)
            for v in vals:
                dot(ax, v, y, color)
            ax.plot([mean, mean], [y - 0.26, y + 0.26], color=INK, linewidth=2.5, zorder=4,
                    solid_capstyle="round")
            ax.text(mean, y + 0.34, f"average {mean:.1f}%", ha="center", va="bottom",
                    fontsize=11.5, color=INK_2)
        ax.set_xlim(54, 67)
        ax.set_xticks(range(54, 67, 2))
        percent_axis(ax)
        ax.set_title(name, loc="left", fontsize=12.5, color=INK_2, pad=10)
    axes[0].set_yticks([0, 1], ["Paper's scoring\n(log-likelihood)", "Our scoring\n(implicit reward)"])
    axes[0].set_ylim(-0.5, 1.8)
    header(fig, "Not a lucky run: three training seeds, same result",
           "The best GPT-2 setup trained three times from scratch. Each dot is one run; "
           "the black bar is the average.", sub_y=0.885)
    fig.subplots_adjust(left=0.15, right=0.975, top=0.70, bottom=0.10, wspace=0.1)
    save(fig, "seed_robustness.png")


def beta_tradeoff() -> None:
    sweep = [("sft_dpo_gpt2_b001", "0.01", "writes only\n'.......'"),
             ("sft_dpo_gpt2", "0.1", "writes dash\nand hyphen spam"),
             ("sft_dpo_gpt2_b05", "0.5", "writes real\ncaptions")]
    xs = list(range(len(sweep)))
    series = {k: [pct(load(RESULTS / "eval" / f"{run}_test.json")["results"][k]["accuracy"])
                  for run, _, _ in sweep] for k in ("logp", "reward")}
    fig, ax = plt.subplots(figsize=(11, 6.4))
    style(ax, grid_axis="y")
    ax.axvspan(xs[-1] - 0.32, xs[-1] + 0.32, color=HIGHLIGHT, zorder=0)
    for key, color in (("logp", LOGP), ("reward", REWARD)):
        ax.plot(xs, series[key], color=color, linewidth=2.5, zorder=2, solid_capstyle="round")
        for x, v in zip(xs, series[key]):
            dot(ax, x, v, color)
        ax.text(xs[-1] + 0.42, series[key][-1], f"{LABELS[key]}\n{series[key][-1]:.1f}%",
                va="center", fontsize=12, color=INK, clip_on=False, linespacing=1.4)
    ax.set_xticks(xs, [f"β = {b}\n{note}" for _, b, note in sweep])
    ax.tick_params(axis="x", colors=INK, pad=8, labelsize=12)
    ax.set_xlim(-0.4, 2.35)
    ax.set_ylim(54, 64)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.tick_params(axis="y", colors=INK_2, labelsize=11)
    ax.set_ylabel("Agrees with the human pick (test set)", fontsize=11.5, labelpad=10)
    header(fig, "The model that can actually write doesn't have to rank worse",
           "GPT-2 trained with SFT then DPO at three strengths (β). Under the paper's scoring the "
           "writer\n(shaded) looks ~4 points worse; scored with the implicit reward it is on par.",
           sub_y=0.915)
    fig.subplots_adjust(left=0.09, right=0.70, top=0.78, bottom=0.17)
    save(fig, "beta_tradeoff.png")


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    scorer_comparison()
    seed_robustness()
    beta_tradeoff()
    print(f"wrote {', '.join(sorted(p.name for p in ASSETS.glob('*.png')))}")


if __name__ == "__main__":
    main()
