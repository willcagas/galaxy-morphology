# Experiments

The experiments below follow the order they ran. To check the published scores from a fresh checkout, run `python3 experiments/eval-320/verify_results.py` from the repository root. It uses the saved predictions and original labels.

1. `data/` downloads the pinned AstroSight release from Hugging Face into `data/cache/`, checks hashes, and freezes the first dev screen.
2. `galaxy-data/` builds the dev pool and the 8,000-image training draw (`scale8000/manifest.jsonl` lists every training galaxy).
3. `runner/` is the first zero-shot screen of frontier models on dev photos. `runner/harness.py` holds the prompt every model got.
4. `training/` has the decision-training harness (`decision_harness.py`) and the early pilots. `training/astrosight-full/` is the run behind the final checkpoint: launch scripts, the frozen Docker bundle, and validation scores per checkpoint in `state/`.
5. `official-check/` is an earlier prespecified blind test on 256 galaxies. Its `stats.py` (exact McNemar plus paired bootstrap) is reused for the 320.
6. `vision-probe/` and `image_baseline.py` are baselines without decision training: probes on Qwen's frozen vision features and a random forest on simple shape features. Only the predictions and scores that the 320-galaxy scripts read are kept here; they appear in the "other models" table of the results.
7. [eval-320](eval-320/numbers-for-the-post.md) is the frozen 320-galaxy comparison. It contains the test plan, the Gemini and Jev follow-ups, the cost and sky-overlap audits, and the [per-galaxy predictions](eval-320/predictions-320.json).
8. `astrosight-next/` continued training past 8,000 images and stopped at 13,344. On the 256 validation galaxies, steps 250, 313 and 417 scored 173, 161 and 170 correct. Step 375 also scored 206/320 in a later reuse of the test panel. Step 250 had already been frozen for the original comparison.

The repository includes the published scores, predictions and photos used in the field test. Replaying the original hosted runs also requires the original Trajectory project, checkpoints, galaxy images and raw captures. The offline score check only needs the files in this repository. The local-only paths are listed in [.gitignore](.gitignore).
