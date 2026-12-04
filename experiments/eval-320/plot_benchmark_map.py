"""Draw matched galaxy comparisons, with a separate panel for each test sample."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
STATE = HERE / "run-state"
GRID = HERE.parent / "vision-probe/spatial8000"
NATIVE, LOCAL, SPECIALIST, GENERAL = "#146f73", "#66823b", "#6c528e", "#8796a6"


def read(path):
    return json.loads(path.read_bytes())


def panel(ax, title, total, rows):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlim(0, 112)
    for i, (name, hits, color) in enumerate(rows):
        percent = 100 * hits / total
        ax.barh(i, percent, height=.58, color=color)
        ax.text(percent + 1.1, i, str(hits), va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=10)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_ylim(len(rows) - .5, -.65)
    ax.tick_params(length=0, pad=5)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e3e7eb", linewidth=.7)


def main():
    primary = read(STATE / "paired-scores.json")
    specialists = read(STATE / "released-specialists.json")
    extra = read(STATE / "additional-published-specialists.json")
    five = read(STATE / "five-class-valle-intersection.json")
    large_five = read(GRID / "valle671/scores.json")["correct"]
    spatial = read(GRID / "confirmation-scores.json")
    q = primary["systems"]
    eight = [
        ("AstroSight InternVL2.5 38B LoRA", specialists["InternVL2.5_38B_lora"]["matched_correct"], SPECIALIST),
        ("AstroSight InternVL2.5 8B LoRA", specialists["InternVL2.5_8B_lora"]["matched_correct"], SPECIALIST),
        ("Ovis 34B LoRA", specialists["Ovis_34B_lora"]["matched_correct"], SPECIALIST),
        ("InternVL2.5 8B, full tuning", specialists["InternVL2.5_8B_full"]["matched_correct"], SPECIALIST),
        ("InternVL3 8B, full tuning or LoRA¹", specialists["InternVL3_8B_full"]["matched_correct"], SPECIALIST),
        ("Local Qwen + grid classifier", spatial["spatial"]["correct"], LOCAL),
        ("Local Qwen + mean classifier", spatial["mean"]["correct"], LOCAL),
        ("Trajectory Qwen 4B", q["candidate"]["correct"], NATIVE),
        ("Random forest, 46 image features", read(STATE / "local-forest-8000.json")["correct"], GENERAL),
        ("Claude Opus 5.5, medium", q["opus"]["correct"], GENERAL),
        ("GPT-6 Astra, medium", q["astra"]["correct"], GENERAL),
        ("Gemini 2.5 Flash, paper settings²", read(STATE/"published-gemini-flash.json")["gemini_flash_correct"], GENERAL),
    ]
    carbon_audit = HERE / "gemini-carbon/final-audit.json"
    if carbon_audit.exists():
        carbon = read(carbon_audit)
        if carbon["n"] != 320 or carbon["qwen_correct"] != q["candidate"]["correct"]:
            raise ValueError("Gemini audit and the frozen 320-galaxy comparison disagree")
        eight.append(("Gemini 4 Carbon, medium", carbon["carbon_correct"], GENERAL))
    detailed_results = STATE / "per-class-results.json"
    if detailed_results.exists():
        base = read(detailed_results)["matched_320"]["Qwen 3.5 4B, untrained"]
        if base["n"] != 320:
            raise ValueError("Base Qwen scored a different number of galaxies")
        eight.append(("Qwen 4B, untrained", base["correct"], GENERAL))
    shared = [(name, r["matched_correct"], SPECIALIST) for name, r in extra["models"].items()]
    shared.append(("Trajectory Qwen 4B", extra["qwen_correct_on_jointly_held_out"], NATIVE))
    fig = plt.figure(figsize=(14.5, 10.3), layout="constrained", facecolor="white")
    table = fig.add_gridspec(2, 2, width_ratios=[1.24, 1], height_ratios=[1.8, 1.15], wspace=.08, hspace=.08)
    panel(fig.add_subplot(table[0, 0]), "Eight classes · 320 galaxies", 320, sorted(eight, key=lambda r:-r[1]))
    panel(fig.add_subplot(table[0, 1]), "Eight classes · 60 shared galaxies", 60, sorted(shared, key=lambda r:-r[1]))
    panel(fig.add_subplot(table[1, 0]), "Five classes · 671 fresh shared galaxies", 671, [
        ("Valle Gómez et al. specialist", large_five["specialist"], SPECIALIST),
        ("Local Qwen + grid classifier", large_five["spatial"], LOCAL),
        ("Local Qwen + mean classifier", large_five["mean"], LOCAL),
    ])
    panel(fig.add_subplot(table[1, 1]), "Five classes · 26 shared galaxies", 26, [
        ("Valle Gómez et al. specialist", five["cnn_correct"], SPECIALIST),
        ("Trajectory Qwen 4B", five["qwen_correct"], NATIVE),
    ])
    fig.suptitle("Galaxy morphology benchmark map", fontsize=21, fontweight="bold")
    fig.supxlabel("Bar length gives accuracy. Each bar label counts correct classifications.\n"
                  "¹ Both variants scored 254/320.   ² Historical release used a different prompt and token limit.",
                  fontsize=10, color="#394957")
    fig.savefig(STATE / "benchmark-map.png", dpi=145, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
