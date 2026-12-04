# Galaxy classification on 320 held-out images

The task was to identify one of eight galaxy shapes in Sloan Digital Sky Survey photographs. We froze the trained Qwen checkpoint, then drew 320 galaxies from AstroSight’s published 11,088-image Galaxy Zoo 2 test split without looking at their labels.

## Scores and evaluation cost

| Model | Correct | Top-1 accuracy | USD per 1,000 images |
| --- | --- | --- | --- |
| Qwen 3.5 4B, untrained | 91/320 | 28.44% | Total pending ($0.087 estimated for tokens alone) |
| Qwen 3.5 4B, trained | 216/320 | 67.50% | $1.22 |
| GPT-6 Astra | 134/320 | 41.88% | $6.30 |
| Claude Opus 5.5 | 153/320 | 47.81% | $4.50 |
| Gemini 4 Carbon | 170/320 | 53.12% | $11.58 |
| Jev 1.14 | 108/320 | 33.75% | Total pending ($0.040 estimated for tokens alone) |
| AstroSight InternVL2.5-38B LoRA | 268/320 | 83.75% | Unreported |

Trajectory costs scale the posted 320-image totals, including runtime, as of 2026-12-03 18:41 UTC. Google’s completed-reply usage was $3.7061 at Standard list prices, including reasoning. With the maximum possible charges for two interrupted requests, this Google run comes to at most $4.0666, or $12.71 per 1,000. The Google figures exclude tax. AstroSight predictions came from the authors’ release, so reusing them cost us $0. Its original inference cost is unpublished.

Both Qwen models used an eight-way decision call with reasoning off. Astra, Opus and Carbon generated one answer per image at medium reasoning with an 8,192-token limit. Carbon used its own sampling defaults. These five models saw the original 224 × 224 JPEGs. Jev chose among the same eight options after a 28-pixel black border was added on all sides to meet its input minimum. The original galaxy pixels were unchanged.

The original test plan named Astra first and Opus second. We added Gemini, base Qwen and Jev as follow-up comparisons. Two interrupted Gemini requests were retried under documented amendments before scoring. Each image contributed one answer. The specialist scores use the authors’ released predictions matched to the same galaxy IDs.

## Training

Qwen3.5-4B trained on 8,000 distinct official training images in 250 Brier-loss decision-training updates of 32 images (96 + 32 + 122 updates). Posted cost for that checkpoint was $13.10 including $6.54 model training and $6.56 runtime. Earlier separate galaxy training pilots cost $3.88.

## Before and after, and paired comparisons

| Compared with | Only trained Qwen correct | Only comparator correct | Qwen lead (points) | Paired 95% interval | Two-sided McNemar p |
| --- | --- | --- | --- | --- | --- |
| Qwen base | 142 | 17 | +39.06 | +32.50 to +45.31 | 9.54e-26 |
| Astra | 110 | 28 | +25.62 | +19.06 to +32.19 | 1.09e-12 |
| Opus | 88 | 25 | +19.69 | +13.44 to +25.94 | 2.06e-09 |
| Carbon | 74 | 28 | +14.37 | +8.44 to +20.31 | 5.91e-06 |
| Jev | 126 | 18 | +33.75 | +27.19 to +40.00 | 3.81e-21 |
| AstroSight 38B | 17 | 69 | -16.25 | -21.56 to -10.94 | 1.35e-08 |

## Which shapes each model recognized

Each entry counts correct answers among images with that true label. There were eight mergers. These class-level comparisons are descriptive.

| True shape | Images | Qwen base | Qwen trained | Astra | Opus | Carbon | Jev | AstroSight 38B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Round elliptical | 53 | 27 | 46 | 31 | 45 | 47 | 52 | 46 |
| In-between elliptical | 40 | 14 | 19 | 28 | 23 | 22 | 2 | 34 |
| Cigar-shaped elliptical | 57 | 10 | 44 | 10 | 19 | 34 | 22 | 53 |
| Edge-on | 37 | 28 | 30 | 33 | 25 | 17 | 22 | 31 |
| Barred spiral | 47 | 0 | 30 | 11 | 8 | 11 | 0 | 42 |
| Unbarred spiral | 43 | 1 | 28 | 9 | 23 | 23 | 5 | 34 |
| Irregular | 35 | 5 | 13 | 7 | 4 | 9 | 4 | 22 |
| Merger | 8 | 6 | 6 | 5 | 6 | 7 | 1 | 6 |

## Train/test overlap

All 8,000 training and 320 test targets had catalog coordinates. They shared zero SDSS object IDs, with no pair of centers within 10 arcseconds. The closest pair (10.56 arcseconds) shows the same interacting system at different centers and scales. This is one visually verified shared field. The full published split also has close neighbors. A center-distance test cannot rule out every partially overlapping image.

Removing that photographed system leaves 319 images. Qwen base 90/319, Qwen trained 215/319, Astra 134/319, Opus 152/319, Carbon 169/319, Jev 108/319, AstroSight 38B 267/319.

A wider check removes all nine test targets within three arcminutes of a training target. Qwen base 88/311, Qwen trained 209/311, Astra 131/311, Opus 149/311, Carbon 166/311, Jev 106/311, AstroSight 38B 259/311. The overlap audit covers this project's post-training data. Pretraining exposure is unknown.

[Sky-coordinate audit](sky-overlap/audit.json) · [Closest pairs, shown side by side](sky-overlap/closest-pairs.png)

## Other saved model comparisons

For compactness, A–H below follow the true-shape order above. Each cell is correct / available in that class. The paper’s older frontier runs used different generation settings. Seven additional specialist releases only shared 60 held-out images with the 320.

### Other models scored on the 320

| Model | Total | A | B | C | D | E | F | G | H |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Local Qwen / mean | 210/320 | 40/53 | 23/40 | 44/57 | 30/37 | 29/47 | 24/43 | 15/35 | 5/8 |
| Local Qwen / spatial | 198/320 | 34/53 | 23/40 | 38/57 | 33/37 | 29/47 | 22/43 | 14/35 | 5/8 |
| Random forest | 204/320 | 42/53 | 26/40 | 42/57 | 27/37 | 25/47 | 24/43 | 12/35 | 6/8 |
| InternVL2.5 8B full | 264/320 | 47/53 | 35/40 | 50/57 | 35/37 | 39/47 | 33/43 | 19/35 | 6/8 |
| InternVL2.5 8B lora | 268/320 | 47/53 | 35/40 | 52/57 | 32/37 | 41/47 | 34/43 | 20/35 | 7/8 |
| InternVL3 8B full | 254/320 | 48/53 | 34/40 | 48/57 | 33/37 | 40/47 | 27/43 | 18/35 | 6/8 |
| InternVL3 8B lora | 254/320 | 46/53 | 34/40 | 49/57 | 33/37 | 38/47 | 30/43 | 17/35 | 7/8 |
| Ovis 34B lora | 265/320 | 50/53 | 33/40 | 47/57 | 32/37 | 42/47 | 32/43 | 23/35 | 6/8 |

### Historical models from the paper

| Model | Total | A | B | C | D | E | F | G | H |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemini 2.5 Flash (paper) | 37/320 | 0/53 | 8/40 | 4/57 | 16/37 | 5/47 | 3/43 | 1/35 | 0/8 |
| GPT-5 (paper) | 160/319 | 51/53 | 12/40 | 14/57 | 37/37 | 12/46 | 18/43 | 9/35 | 7/8 |

### Specialists on their 60 shared images

| Model | Total | A | B | C | D | E | F | G | H |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ZooBot MaxViT Small | 52/60 | 8/8 | 8/10 | 9/9 | 5/6 | 8/10 | 5/7 | 8/9 | 1/1 |
| ZooBot MaxViT Base | 47/60 | 7/8 | 7/10 | 7/9 | 5/6 | 8/10 | 5/7 | 7/9 | 1/1 |
| ZooBot ConvNeXt Nano | 52/60 | 8/8 | 8/10 | 9/9 | 5/6 | 9/10 | 5/7 | 7/9 | 1/1 |
| DenseNet-121 | 45/60 | 7/8 | 7/10 | 8/9 | 5/6 | 9/10 | 4/7 | 4/9 | 1/1 |
| ResNet-50 | 48/60 | 8/8 | 9/10 | 9/9 | 5/6 | 8/10 | 4/7 | 5/9 | 0/1 |
| CvT-13 | 43/60 | 7/8 | 7/10 | 9/9 | 4/6 | 8/10 | 4/7 | 3/9 | 1/1 |
| Linformer | 40/60 | 8/8 | 6/10 | 8/9 | 4/6 | 7/10 | 3/7 | 3/9 | 1/1 |

[Per-class results](run-state/per-class-results.json) · [Jev scores and probability errors](jev/scores.json) · [Per-galaxy predictions](predictions-320.json) · [Training and evaluation receipts](cost-audit/summary.json) · [Gemini audit](gemini-carbon/final-audit.json) · [Jev receipt](jev/trajectory/receipt.json)

[AstroSight paper](https://doi.org/10.1088/1538-3873/ae5f46) · [Authors’ classification dataset](https://huggingface.co/datasets/kk1999ddk/galaxy-morphology-classification) · [Galaxy Zoo 2 paper](https://doi.org/10.1093/mnras/stt1458)
