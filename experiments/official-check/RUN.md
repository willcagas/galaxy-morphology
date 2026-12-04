# Running the published-test comparison

This page records the earlier 256-image experiment. For the final 320-image result, run `python3 experiments/eval-320/verify_results.py` from the repository root. That comparison reads the published predictions locally.

To replay the historical run, use a Python environment with Trajectory SDK 0.11.5, Pillow and NumPy. Its plan also reads the original image bundles, run receipts and development captures. Only the summaries and selected artifacts are included in this repository.

```bash
galaxy_python=python3
galaxy_runner=experiments/official-check/final_run.py
"$galaxy_python" "$galaxy_runner" plan
```

The plan is local and leaves the key sealed. Once a development-selected checkpoint exists, use its exact checkpoint and training run IDs and the intended monitored allowance.

```bash
"$galaxy_python" "$galaxy_runner" run --checkpoint "$galaxy_checkpoint" --training-run "$galaxy_training_run" --budget-usd "$galaxy_allowance_usd" --go
```

This registers separate blind specs for native decisions and generative responses, then runs the checkpoint, base Qwen, Astra and Opus. The upload bundle contains only the public image manifest, model prompts and JPEGs. The published labels stay in a separate local file. The harness logs whether a prediction was returned. The dashboard’s completion reward therefore measures transport status. Science accuracy is computed locally after all four runs finish.

The monitor records progress, published-rate token costs, pending-call reserves and visible charges in `run-state/monitor.json`. Trajectory can post runtime charges late. The allowance is monitored locally and cannot force a platform-wide spending cap. Keep the monitor process running. After a local interruption, repeat the exact run command to reuse the registered specs and known run IDs. The runner retains original answers and permits at most one automatic recovery per certified pre-inference timeout. The exact approved IDs, their original trace evidence and the token-cost reservation are archived. Recovery charges appear separately in `recovery-monitor.json`. Missing or ambiguous traces and twice-failed calls leave an explicit incomplete denominator. No answer is counted twice.

The monitor verifies the actual image pixels, settings and recorded answers. Each model’s completed result receives a separate digest. Once all four are complete, the following command joins predictions to the key locally and produces `run-state/paired-scores.json`.

```bash
"$galaxy_python" "$galaxy_runner" score --go
```

The primary decision rule and the distinctions between inference methods are in [the frozen protocol](protocol.md).
