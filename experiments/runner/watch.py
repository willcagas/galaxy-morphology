"""Wait for an existing pair, verify replies, and compare usage to posted costs."""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

from screen import STATE, client, collect, dump, packet, read, save

RATES = {"astra": (13, 65), "opus": (5.2, 26)}


def main(stage):
    c = client()
    _, tasks, digest = packet(stage)
    path = STATE / stage
    run_ids = {name: read(path / name / "launch.json")["run_id"] for name in RATES}
    last = None
    while True:
        states = {key: dump(c.evals.runs.retrieve(rid)) for key, rid in run_ids.items()}
        current = {key: (r["status"], r.get("num_graded_tasks", r.get("tasks_graded"))) for key, r in states.items()}
        if current != last:
            print(current, flush=True)
            last = current
        statuses = {str(v[0]).lower() for v in current.values()}
        if statuses.intersection({"error", "failed", "cancelled", "canceled"}):
            raise SystemExit(f"Technical failure in {current}")
        if statuses <= {"completed", "succeeded"}:
            break
        time.sleep(15)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {k: pool.submit(collect, c, stage, k, tasks, digest) for k in RATES}
        for k, future in futures.items():
            print(k, future.result(), flush=True)
    snapshot = dump(c.billing.list_run_costs(limit=50, offset=0, sort="launch_at", order="desc"))
    save(path / "billing-matched.json", [r for r in snapshot["items"] if r.get("run_id") in run_ids.values()])
    costs = {}
    for k, (input_rate, output_rate) in RATES.items():
        results = read(path / k / "results.json")
        costs[k] = sum(r["usage"]["prompt_tokens"] * input_rate + r["usage"]["completion_tokens"] * output_rate
                       for r in results) / 1e6
    save(path / "estimated-token-cost.json", costs)
    print("Model tokens at list rates, USD", costs, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", "expand", "confirm"))
    main(parser.parse_args().stage)
