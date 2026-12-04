# Fresh galaxy classification comparison

Frozen on 3 December 2026, before submitting an evaluation or seeing a prediction on this sample.

## Question and sample

Can the saved Qwen3.5-4B checkpoint trained on 8,000 distinct galaxy images classify telescope photos into AstroSight's eight morphology classes more accurately than GPT-6 Astra and Claude Opus 5.5?

Use 320 unique galaxies drawn without replacement by a deterministic, label-blind hash ranking from the authors' published Galaxy Zoo 2 test split. Exclude every training galaxy and all 256 previously monitored official test images. Check identifiers, JPEG hashes and decoded pixel hashes. Freeze the manifest, on-disk source revisions and separate local answer key before requesting any predictions. Keep the natural class mix. Do not pool any previous results with the 320. The sample size balances the prior observed Opus gap with evaluation cost and stays fixed regardless of outcomes.

## Models and scoring

Use the saved 8,000-photo Qwen checkpoint `cpt_d14dc0c9-652a-4915-a336-71d53484c59e` from run `trn_68b2796112ac45e78c8b5f8b4f5dcadb`. Every model receives the same 224 × 224 RGB galaxy image, the same shared prompt, and the same eight named choices in the same order. The ground truth and catalog identifier are absent from the inputs. Qwen uses the previous native eight-choice decision interface with reasoning off and its fixed choice instruction. Astra and Opus use the previous one-turn generative interface with medium reasoning, temperature zero and an 8,192-token limit. This compares these specific configurations.

Count one prediction per model per galaxy against the released label. The existing parser fixes the treatment of model outputs. A model refusal, unparseable answer or truncation scores incorrect. A missing infrastructure transaction is never relabeled as a wrong model answer. The original zero-call recovery rule applies once to verified cases, using an identical image, prompt, model and checkpoint. If a model's 320 verified records are incomplete, disclose the count and withhold a confirmed win involving it. A complete other pair may be reported under the order below. No looking at accuracy during collection.

## Decision and reporting

Primary metric is accuracy on these 320 galaxies. Compare Qwen and Astra with the two-sided exact McNemar test on their paired predictions. If Qwen scores higher and p < 0.05, apply the same rule versus Opus. A claim of beating both requires both to pass. Report the counts, paired differences and descriptive 95% intervals from resampling galaxies together 20,000 times. Preserve and report model-specific and infrastructure errors separately. Record posted run costs with a timestamp. Do not change the checkpoint, prompt, sample or decision rule after seeing results.

The reusable paired-statistics implementation is `../official-check/stats.py`, SHA-256 `f2a7bb0b8a81020cfa4fb7fdcd3f74a570027b026f69ae16a8d29670f48d3be5`. Optionally match the authors' already published AstroSight 8B and 38B predictions by galaxy identifier after collecting blind answers. They provide descriptive specialist comparisons at no additional inference cost.
