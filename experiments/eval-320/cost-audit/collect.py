"""Read itemized run charges. No inference or training calls."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent
ROOT = PANEL.parent
sys.path.insert(0, str(ROOT / "runner"))
from screen import client, dump, read, save

STAGES = ROOT / "training/astrosight-full/state"
COMPONENTS = ("training", "inference", "grading", "sandbox")


def costs(rows):
    totals = {name + "_usd": sum(r[name + "_cents"] for r in rows) / 100 for name in COMPONENTS}
    totals["total_usd"] = sum(r["cents"] for r in rows) / 100
    return totals


def main():
    data = client().billing
    project_runs = {}
    for path in ROOT.rglob("*launch.json"):
        row = read(path)
        if "run_id" in row:
            project_runs[row["run_id"]] = str(path.relative_to(ROOT))
    training = []
    for leg in ["initial","plus32","to8000"]:
        stage = STAGES / leg
        launch, audit = read(stage / "train-launch.json"), read(stage / "consumed-audit.json")
        if audit["run_id"] != launch["run_id"] or not audit["all_steps_have_32_observed_slots"]:
            raise ValueError(f"Training audit disagrees with launch for {leg}")
        training.append(dict(stage=leg,run_id=launch["run_id"],steps=launch["request"]["options"]["num_steps"],
                             distinct=audit["unique_images_observed"]))
    by_id = {}
    offset = 0
    while True:
        page = dump(data.list_run_costs(limit=50, offset=offset, sort="launch_at", order="desc"))
        for row in page["items"]:
            if row["run_id"] in project_runs or "galaxy" in row["name"].lower() or "astrosight" in row["name"].lower():
                if row["run_id"] in by_id and by_id[row["run_id"]] != row:
                    raise ValueError("Inconsistent overlapping pages of run costs")
                by_id[row["run_id"]] = row
        offset += len(page["items"])
        if len(page["items"]) < 50:
            break
    checked = datetime.now(timezone.utc).isoformat()
    for item in training:
        billing = by_id[item["run_id"]]
        if billing["status"] != "succeeded" or billing["waived"]:
            raise ValueError(f"Unexpected receipt on {item['run_id']}")
        item.update(costs([billing]))
    lineage = {row["run_id"] for row in training}
    earlier = [row for rid, row in by_id.items() if rid not in lineage and row["type"]=="training"]
    comparisons = {}
    for name in ["candidate", "astra", "opus"]:
        launch = read(PANEL / "run-state" / name / "launch.json")
        receipt = read(PANEL / "run-state" / name / "receipt.json")
        if receipt["count"] != 320 or launch["run_id"] != receipt["run_id"]:
            raise ValueError(f"Unexpected image count or receipt for {name}")
        comparisons[name] = launch["run_id"]
    base_dir = PANEL / "base-qwen-comparison/base"
    if (base_dir / "receipt.json").exists():
        receipt = read(base_dir / "receipt.json")
        rid = read(base_dir / "launch.json")["run_id"]
        if receipt["count"] != 320 or receipt["run_id"] != rid:
            raise ValueError("Unexpected image count or run ID for untrained Qwen")
        comparisons["base"] = rid
    evals = {}
    for name, rid in comparisons.items():
        bill = by_id.get(rid)
        if not bill or bill["status"] != "completed":
            evals[name] = dict(run_id=rid,status="awaiting completed billing row")
            if name == "base":
                monitor = read(base_dir.parent / "monitor.json")["models"]["base"]
                if monitor["run_id"] == rid and monitor["status"] == "completed" and monitor["verified"] == 320:
                    evals[name].update(n=320, estimated_token_usd_excludes_runtime=monitor["token_cost"],
                                       estimated_token_usd_per_thousand=monitor["token_cost"] * 1000 / 320)
            continue
        row = costs([bill])
        evals[name] = dict(run_id=rid,n=320,**row,usd_per_thousand=row["total_usd"]*1000/320,
                           inference_only_usd_per_thousand=row["inference_usd"]*1000/320)
    result = {
        "as_of_utc":checked,"dataset":"AstroSight eight-class Galaxy Zoo 2 (GZ2) Galaxy Morphology Classification",
        "authors_dataset":"https://huggingface.co/datasets/kk1999ddk/galaxy-morphology-classification",
        "authors_repository":"https://github.com/ACMISLab/AstroSight",
        "original_survey":"Sloan Digital Sky Survey",
        "original_galaxy_zoo_catalog":"https://doi.org/10.1093/mnras/stt1458",
        "lineage_training":training, "lineage_total":costs([by_id[rid] for rid in lineage]),
        "lineage_steps":sum(s["steps"] for s in training),
        "lineage_distinct":read(STAGES / "to8000/consumed-audit.json")["combined_unique"],
        "separate_galaxy_training_runs":sorted(r["run_id"] for r in earlier),
        "separate_galaxy_training_total":costs(earlier),
        "all_identified_galaxy_train_eval_runs":len(by_id),
        "all_identified_galaxy_train_eval_costs":costs(list(by_id.values())),
        "same_320":evals,"local_launch_ids_missing_billing":sorted(set(project_runs)-set(by_id)),
        "billing_scope":"Trajectory posted 30-day run totals, which can update later. Includes evaluation runtime. Per thousand scales observed costs by 1000/320.",
        "google_scope":"Gemini is billed by Google. Use completed receipt token cost at Standard list prices and a separate upper bound for the two interrupted requests.",
        "specialist_scope":"Used the authors' released predictions; their inference cost was not provided.",
    }
    carbon_audit = PANEL / "gemini-carbon/final-audit.json"
    if carbon_audit.exists():
        google = read(carbon_audit)
        if google["n"] != 320 or google["service_tier"] != "standard":
            raise ValueError("Google usage does not cover 320 standard-tier predictions")
        response_cost = google["model_usage_usd"]
        upper_bound = google["maximum_including_interruption_usd"]
        result["same_320_google"] = {
            "model":"Gemini 4 Carbon",
            "n":320,
            "completed_responses_usd":response_cost,
            "including_interruptions_usd_upper_bound":upper_bound,
            "completed_responses_usd_per_thousand":response_cost * 1000 / 320,
            "including_interruptions_usd_per_thousand_upper_bound":upper_bound * 1000 / 320,
        }
    save(HERE/"posted-rows.json", {"as_of_utc":checked,"rows":by_id})
    save(HERE/"summary.json",result)
    print(json.dumps({k:v for k,v in result.items() if k in ["as_of_utc","lineage_total","lineage_steps","lineage_distinct","separate_galaxy_training_total","same_320","local_launch_ids_missing_billing"]},indent=2))


if __name__ == "__main__":
    main()
