# AstroSight confirmation on published test images

## Question

Can post-trained Qwen3.5-4B classify eight types of galaxies more accurately than GPT-6 Astra on a representative sample of AstroSight’s published Galaxy Zoo 2 test split? If Qwen clears this comparison, test whether it also outperforms Claude Opus 5.5. This evaluates each system as configured below. It does not measure a shared reasoning budget.

## Frozen sample

The source is the authors’ published test split of 11,088 galaxies. Select 256 without replacement by hashing their release IDs with the fixed seed in `freeze.py`. Selection ignores the labels and preserves the natural class mix in expectation. The 64 balanced development photos have a different class mix and their results will be reported separately. The freeze records overlap checks against 4,096 training-pool photos, 256 validation photos and the 64 development photos. Score only this fixed 256 once a trained checkpoint has been named in the run record, using development data alone for its selection. Taking a second checkpoint to the same 256 would be exploratory.

## Predictions

Every system receives the same 224 × 224 RGB photo and the published eight named choices in A–H order. Use the common image and text prompt in the galaxy harness. Models receive no source ID, catalog entries, examples, label, tools or other models’ answers.

- **Trained Qwen** uses the native eight-way image decision, reasoning off. It additionally receives the existing decision instruction to select the morphology letter and the enumerated A–H choices. Use the modal choice returned by the decision API and verify it attains the maximum probability, permitting exact ties. Log the precise checkpoint, probabilities and resolved settings.
- **Astra and Opus** use `openai/gpt-6-astra` and `anthropic/claude-opus-5.5` with the same one-turn generative settings and answer parser used on the 64 development images. Request medium reasoning, temperature zero and an 8,192-token output limit. The prompt asks for one letter. Log the resolved settings, raw answer and termination reason.
- Base Qwen using the same native decision as trained Qwen is a secondary comparison for measuring improvement. Any matched-generative comparison is secondary too and must retain its inference-format label.

Store all blind predictions before joining them to the local answer key. Verify each recorded image against the frozen pixels, including after transport re-encoding. Each model gets a single scored attempt per galaxy. A real refusal, truncated reply or unparsable model answer scores incorrect. A missing transaction, missing image or provider error is a technical failure. Restore only demonstrably unexecuted cases with the frozen settings. If 256 verified cases per comparator cannot be assembled, report incomplete coverage without a confirmed win. Preserve all attempt records.

Before any official prediction was requested, the development pilot exposed six environment timeouts with zero recorded inference steps. For the official evaluation, each Qwen run allows six concurrent galaxies and a 900-second environment deadline. Each frontier run allows four concurrent galaxies and a 600-second deadline. After a primary run ends, permit one recovery for an original timeout only when its terminal metadata and detailed trace both report zero steps, no associated model, no trace ID, no reward, and an empty steps history. Never retry a returned answer, a model truncation, or a missing or ambiguous record. The recovery specification contains exactly the approved image IDs, uses the identical model and checkpoint, settings affecting inference, and frozen JPEG and prompt, and allows two concurrent galaxies and 900 seconds to complete. A second infrastructure failure leaves that model incomplete. Retain each original and recovery run ID, cost record and prediction count separately.

## Analysis

The primary measure is ordinary accuracy against the authors’ released label on all 256 images. For each pair report counts correct for each model, correct only for Qwen, correct only for its opponent, correct for both and wrong for both. Report the Qwen-minus-opponent difference in percentage points. Report a paired bootstrap 95% interval by resampling the 256 galaxies jointly with replacement 20,000 times using seed 20261202, as a descriptive interval. Report accuracy by class with denominators; these are exploratory breakdowns.

Use the exact two-sided McNemar test, equivalent to the two-sided binomial test at probability 0.5 on the two discordant counts. When both discordant counts are zero, the p-value is 1. Count a win only with a positive accuracy difference and p < 0.05. First test Qwen versus Astra. Only if that passes, test Qwen versus Opus at 0.05. If the first comparison fails, report the Opus result descriptively. This preordered sequence controls the risk of falsely claiming a frontier win. Do not choose a comparator, sample size or analysis from interim results.

The authors’ 38B AstroSight LoRA specialist is a separate descriptive reference. Match its published per-galaxy predictions by the same asset IDs (or source indices verified against IDs) on these exact 256 before reporting a subset comparison. If unique alignment and full coverage cannot be established, omit that comparison. Its published full-test result of 82.94% can still be quoted with its own denominator. A 256-galaxy subset cannot establish a full-benchmark state-of-the-art result.

[AstroSight paper](https://doi.org/10.1088/1538-3873/ae5f46) · [Authors’ releases](https://github.com/ACMISLab/AstroSight)
