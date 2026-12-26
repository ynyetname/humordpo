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

INK = "#111111"
GRID = "#e4e4e4"
OURS = "#e8834e"        # filled orange: implicit reward
BAR = "#f3c4a6"         # peach connector
LABELS = {"logp": "Paper's scoring (log-likelihood)", "reward": "Our scoring (implicit reward)"}
XLABEL = "Agrees with the human-preferred caption (%)"
XLIM, XTICKS = (49, 67), [50, 55, 60, 65]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 15,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 15,
    "ytick.labelsize": 16,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def acc(res: dict) -> float:
    return 100 * res["accuracy"]


def eval_pair(run: str, split: str) -> tuple[float, float]:
    r = load(RESULTS / "eval" / f"{run}_{split}.json")["results"]
    return acc(r["logp"]), acc(r["reward"])


def dumbbell(panels: list[tuple[str, list[tuple[str, float, float]]]], name: str,
             row_height: float = 0.62) -> None:
    """One row per item: hollow circle = paper's scoring, orange dot = ours."""
    n_rows = len(panels[0][1])
    fig, axes = plt.subplots(1, len(panels), sharey=True,
                             figsize=(13, 1.9 + row_height * n_rows))
    ys = list(range(n_rows))[::-1]
    for ax, (title, rows) in zip(axes, panels):
        for y, (_, base, ours) in zip(ys, rows):
            ax.plot([base, ours], [y, y], color=BAR, linewidth=6, solid_capstyle="butt", zorder=1)
            ax.plot(base, y, "o", markersize=13, markerfacecolor="white",
                    markeredgecolor=INK, markeredgewidth=2.2, zorder=3)
            ax.plot(ours, y, "o", markersize=13, color=OURS, markeredgecolor=OURS, zorder=3)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_linewidth(1.6)
        ax.grid(axis="x", color=GRID, linewidth=1.2)
        ax.set_axisbelow(True)
        ax.set_xlim(*XLIM)
        ax.set_xticks(XTICKS)
        ax.tick_params(axis="x", length=6, width=1.4, direction="out")
        ax.tick_params(axis="y", length=0, pad=10)
        ax.set_title(title, fontsize=17, pad=12)
    axes[0].set_yticks(ys, [label for label, _, _ in panels[0][1]])
    axes[0].set_ylim(-0.6, n_rows - 0.4)

    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=13, markerfacecolor="white",
               markeredgecolor=INK, markeredgewidth=2.2, label=LABELS["logp"]),
        Line2D([], [], marker="o", linestyle="", markersize=13, color=OURS, label=LABELS["reward"]),
    ]
    h = fig.get_figheight()
    left, right = 0.27, 0.985
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=15,
               bbox_to_anchor=(right, 1.0), handletextpad=0.4, columnspacing=2.2)
    fig.subplots_adjust(left=left, right=right, top=1 - 0.95 / h, bottom=0.78 / h, wspace=0.08)
    fig.text((left + right) / 2, 0.06 / h, XLABEL, ha="center", va="bottom", fontsize=16)
    fig.savefig(ASSETS / name, dpi=DPI)
    plt.close(fig)


def scorer_comparison() -> None:
    adapters = [
        ("gpt2_beta0.1_nfull", "GPT-2, DPO"),
        ("sft_dpo_gpt2_b001", "GPT-2, SFT→DPO (β = 0.01)"),
        ("sft_dpo_gpt2", "GPT-2, SFT→DPO (β = 0.1)"),
        ("sft_dpo_gpt2_b05", "GPT-2, SFT→DPO (β = 0.5)"),
        ("Qwen2.5-1.5B-Instruct_beta0.1_nfull", "Qwen 1.5B, DPO"),
        ("sft_dpo_qwen_b05", "Qwen 1.5B, SFT→DPO (β = 0.5)"),
    ]
    panels = [(title, [(label, *eval_pair(run, split)) for run, label in adapters])
              for title, split in (("Validation (n = 507)", "validation"), ("Test (n = 513)", "test"))]
    dumbbell(panels, "scorer_comparison.png")


def seed_robustness() -> None:
    runs = [("Seed 42", ""), ("Seed 1", "_s1"), ("Seed 2", "_s2")]
    data = {label: load(RESULTS / f"gpt2_dpo_uncanny{sfx}.json") for label, sfx in runs}
    panels = []
    for title, split in (("Validation (n = 507)", "val"), ("Test (n = 513)", "test")):
        rows = [(label, acc(d[f"{split}_post"]), acc(d[f"{split}_post_reward"]))
                for label, d in data.items()]
        rows.append(("Average of 3 seeds", sum(r[1] for r in rows) / 3, sum(r[2] for r in rows) / 3))
        panels.append((title, rows))
    dumbbell(panels, "seed_robustness.png")


def beta_tradeoff() -> None:
    sweep = [("sft_dpo_gpt2_b001", "β = 0.01  (writes only dots)"),
             ("sft_dpo_gpt2", "β = 0.1  (writes dash spam)"),
             ("sft_dpo_gpt2_b05", "β = 0.5  (writes real captions)")]
    panels = [(title, [(label, *eval_pair(run, split)) for run, label in sweep])
              for title, split in (("Validation (n = 507)", "validation"), ("Test (n = 513)", "test"))]
    dumbbell(panels, "beta_tradeoff.png")


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    scorer_comparison()
    seed_robustness()
    beta_tradeoff()
    print(f"wrote {', '.join(sorted(p.name for p in ASSETS.glob('*.png')))}")


if __name__ == "__main__":
    main()
