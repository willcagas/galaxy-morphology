"""Render the galaxy results from completed, verified evaluations and itemized receipts."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAMES = ["Qwen 3.5 4B, untrained", "Qwen 3.5 4B, trained", "GPT-6 Astra",
         "Claude Opus 5.5", "Gemini 4 Carbon", "Jev 1.14", "InternVL2.5_38B_lora"]
SHORT = ["Qwen base", "Qwen trained", "Astra", "Opus", "Carbon", "Jev", "AstroSight 38B"]
BILLING = ["base", "candidate", "astra", "opus", "carbon", "jev", None]


def load(path):
    return json.loads((ROOT / path).read_bytes())


def table(headings, rows):
    lines = ["| " + " | ".join(headings) + " |", "| " + " | ".join(["---"] * len(headings)) + " |"]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def render():
    results = load("run-state/per-class-results.json")
    costs = load("cost-audit/summary.json")
    carbon = load("gemini-carbon/final-audit.json")
    jev = load("jev/scores.json")
    jev_cost = load("jev/trajectory/receipt.json")
    all_models = results["matched_320"]
    all_models["Jev 1.14"] = jev["models"]["jev"]
    c = carbon["model_usage_usd"]
    upper = carbon["maximum_including_interruption_usd"]
    sections = [
        "# Galaxy classification on 320 held-out images",
        "The task was to identify one of eight galaxy shapes in Sloan Digital Sky Survey photographs. We froze the trained Qwen checkpoint, then drew 320 galaxies from AstroSight’s published 11,088-image Galaxy Zoo 2 test split without looking at their labels.",
    ]
    totals = []
    for name, short, role in zip(NAMES, SHORT, BILLING, strict=True):
        row = all_models[name]
        if role == "carbon":
            per_k = f"${c * 1000 / 320:.2f}"
        elif role == "jev":
            posted = jev_cost["posted_usd"]
            estimate = jev_cost["estimated_inference_usd"] * 1000 / jev_cost["count"]
            per_k = (f"${posted * 1000 / jev_cost['count']:.2f}" if posted is not None
                     else f"Total pending (${estimate:.3f} estimated for tokens alone)")
        elif role is None:
            per_k = "Unreported"
        else:
            item = costs["same_320"].get(role)
            per_k = f"${item['usd_per_thousand']:.2f}" if item and item.get("usd_per_thousand") is not None else "Billing pending"
            if role == "base" and per_k == "Billing pending":
                estimated = item["estimated_token_usd_per_thousand"]
                per_k = f"Total pending (${estimated:.3f} estimated for tokens alone)"
        display = "AstroSight InternVL2.5-38B LoRA" if role is None else name
        totals.append([display, f"{row['correct']}/320", f"{100 * row['accuracy']:.2f}%", per_k])
    sections.extend(["## Scores and evaluation cost", table(["Model", "Correct", "Top-1 accuracy", "USD per 1,000 images"], totals),
                     f"Trajectory costs scale the posted 320-image totals, including runtime, as of {costs['as_of_utc'][:16].replace('T',' ')} UTC. Google’s completed-reply usage was ${c:.4f} at Standard list prices, including reasoning. With the maximum possible charges for two interrupted requests, this Google run comes to at most ${upper:.4f}, or ${upper * 1000 / 320:.2f} per 1,000. The Google figures exclude tax. AstroSight predictions came from the authors’ release, so reusing them cost us $0. Its original inference cost is unpublished.",
                     "Both Qwen models used an eight-way decision call with reasoning off. Astra, Opus and Carbon generated one answer per image at medium reasoning with an 8,192-token limit. Carbon used its own sampling defaults. These five models saw the original 224 × 224 JPEGs. Jev chose among the same eight options after a 28-pixel black border was added on all sides to meet its input minimum. The original galaxy pixels were unchanged.",
                     "The original test plan named Astra first and Opus second. We added Gemini, base Qwen and Jev as follow-up comparisons. Two interrupted Gemini requests were retried under documented amendments before scoring. Each image contributed one answer. The specialist scores use the authors’ released predictions matched to the same galaxy IDs.",
                     "## Training",
                     f"Qwen3.5-4B trained on {costs['lineage_distinct']:,} distinct official training images in {costs['lineage_steps']} Brier-loss decision-training updates of 32 images (96 + 32 + 122 updates). Posted cost for that checkpoint was ${costs['lineage_total']['total_usd']:.2f} including ${costs['lineage_total']['training_usd']:.2f} model training and ${costs['lineage_total']['sandbox_usd']:.2f} runtime. Earlier separate galaxy training pilots cost ${costs['separate_galaxy_training_total']['total_usd']:.2f}.",
                     "## Before and after, and paired comparisons"])
    pairs = results["paired_against_trained_qwen"]
    pair_rows = []
    for name, short in zip(NAMES, SHORT, strict=True):
        if name == "Jev 1.14":
            p = jev["paired"]["trained_qwen"]  # The Jev report expresses the difference in the opposite direction.
            lo, hi = p["accuracy_difference_paired_95_pp"]
            pair_rows.append([short, p["only_reference_correct"], p["only_jev_correct"],
                              f"{-p['accuracy_difference_pp']:+.2f}", f"{-hi:+.2f} to {-lo:+.2f}",
                              f"{p['exact_paired_two_sided_p']:.3g}"])
            continue
        if name not in pairs:
            continue
        p = pairs[name]
        lo, hi = p["paired_bootstrap_95_pp"]
        pair_rows.append([short, p["only_qwen"], p["only_opponent"], f"{p['qwen_minus_opponent_pp']:+.2f}",
                          f"{lo:+.2f} to {hi:+.2f}", f"{p['exact_two_sided_p']:.3g}"])
    sections.append(table(["Compared with", "Only trained Qwen correct", "Only comparator correct",
                           "Qwen lead (points)", "Paired 95% interval", "Two-sided McNemar p"], pair_rows))
    sections.extend(["## Which shapes each model recognized",
                     "Each entry counts correct answers among images with that true label. There were eight mergers. These class-level comparisons are descriptive."])
    rows = []
    for c, label in zip("ABCDEFGH", results["classes_A_to_H"], strict=True):
        cells = [all_models[n]["by_class"][c] for n in NAMES]
        rows.append([label.capitalize(), cells[0]["actual"], *[x["correct"] for x in cells]])
    sections.append(table(["True shape", "Images", *SHORT], rows))
    sky = load("sky-overlap/audit.json")
    overlap = sky["trained_8000_vs_frozen_320"]
    sens = results["shared_field_sensitivity"]
    jev_rows = load("jev/predictions-320.json")["galaxies"]
    blind_ids = {str(r["gz2_asset_id"]): r["id"] for r in load("predictions-320.json")["galaxies"]}
    neighbors = {blind_ids[p["test_asset"]] for p in overlap["field_review_candidates_within_180_arcsec"]}
    for subset, removed in [(sens, {sens["excluded_image_id"]}), (sens["outside_three_arcmin"], neighbors)]:
        remaining = [r for r in jev_rows if r["id"] not in removed]
        if len(remaining) != subset["n"]:
            raise ValueError("Jev sky-overlap cohort differs from the reference cohort")
        subset["correct"]["Jev 1.14"] = sum(r["jev"] == r["label"] for r in remaining)
    sections.extend(["## Train/test overlap",
                     f"All 8,000 training and 320 test targets had catalog coordinates. They shared zero SDSS object IDs, with no pair of centers within 10 arcseconds. The closest pair ({overlap['closest_separation_arcsec']:.2f} arcseconds) shows the same interacting system at different centers and scales. This is one visually verified shared field. The full published split also has close neighbors. A center-distance test cannot rule out every partially overlapping image.",
                     "Removing that photographed system leaves 319 images. " + ", ".join(
                         f"{short} {sens['correct'][name]}/319" for name, short in zip(NAMES, SHORT, strict=True)) + ".",
                     "A wider check removes all nine test targets within three arcminutes of a training target. " + ", ".join(
                         f"{short} {sens['outside_three_arcmin']['correct'][name]}/311" for name, short in zip(NAMES, SHORT, strict=True)) + ". The overlap audit covers this project's post-training data. Pretraining exposure is unknown.",
                     "[Sky-coordinate audit](sky-overlap/audit.json) · [Closest pairs, shown side by side](sky-overlap/closest-pairs.png)",
                     "## Other saved model comparisons",
                     "For compactness, A–H below follow the true-shape order above. Each cell is correct / available in that class. The paper’s older frontier runs used different generation settings. Seven additional specialist releases only shared 60 held-out images with the 320."])
    for heading, group in [("Other models scored on the 320", {k: v for k, v in all_models.items() if k not in NAMES}),
                           ("Historical models from the paper", results["historical_other_settings"]),
                           ("Specialists on their 60 shared images", results["specialists_on_shared_60"])]:
        sections.append("### " + heading)
        rows = []
        for name, r in group.items():
            rows.append([name.replace("_", " "), f"{r['correct']}/{r['n']}",
                         *[f"{r['by_class'][x]['correct']}/{r['by_class'][x]['actual']}" for x in "ABCDEFGH"]])
        sections.append(table(["Model", "Total", *"ABCDEFGH"], rows))
    sections.extend(["[Per-class results](run-state/per-class-results.json) · [Jev scores and probability errors](jev/scores.json) · [Per-galaxy predictions](predictions-320.json) · [Training and evaluation receipts](cost-audit/summary.json) · [Gemini audit](gemini-carbon/final-audit.json) · [Jev receipt](jev/trajectory/receipt.json)",
                     "[AstroSight paper](https://doi.org/10.1088/1538-3873/ae5f46) · [Authors’ classification dataset](https://huggingface.co/datasets/kk1999ddk/galaxy-morphology-classification) · [Galaxy Zoo 2 paper](https://doi.org/10.1093/mnras/stt1458)"])
    (ROOT / "numbers-for-the-post.md").write_text("\n\n".join(sections) + "\n")


if __name__ == "__main__":
    render()
