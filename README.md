# Galaxy morphology with decision training

We post-trained Qwen3.5-4B on Trajectory to recognize eight galaxy shapes in Sloan Digital Sky Survey photos. On 320 held-out galaxies from AstroSight’s Galaxy Zoo 2 test split, the model went from **91 to 216 correct (28.4% to 67.5%)**. It outscored Gemini 4 Carbon, Claude Opus 5.5 and GPT-6 Astra at medium reasoning. The AstroSight specialist led with **268/320 (83.8%)**.

![Top-1 accuracy on 320 held-out galaxies](figures/out/post3_benchmark.png)

## Results

Top-1 accuracy over 8 classes, 320 held-out galaxies.

| | Model | Setup | Top-1 accuracy |
| --- | --- | --- | --- |
| **Ours** | Qwen3.5-4B + decision training | decision call, no reasoning | **67.5%** (216/320) |
| **Frontier models** | Gemini 4 Carbon | medium reasoning | 53.1% (170/320) |
| | Claude Opus 5.5 | medium reasoning, temperature 0 | 47.8% (153/320) |
| | GPT-6 Astra | medium reasoning, temperature 0 | 41.9% (134/320) |
| **Baselines** | Jev 1.14 (TypeSafe) | decision call, zero-shot | 33.8% (108/320) |
| | Qwen3.5-4B, before galaxy training | decision call, zero-shot | 28.4% (91/320) |
| **Specialist** | AstroSight InternVL2.5-38B | fine-tuned for this task | 83.8% (268/320) |

Gemini was the strongest of the three frontier models on this sample. Qwen classified 74 galaxies correctly that Gemini missed, and Gemini got 28 right that Qwen missed. That gives Qwen a **14.4 percentage-point lead** (paired 95% interval **8.4 to 20.3**). The frozen test plan specified the comparisons with Astra and Opus. Gemini, Jev and base Qwen were follow-ups. [Results by shape, paired tests and costs](experiments/eval-320/numbers-for-the-post.md) · [Per-galaxy answers for all seven models above](experiments/eval-320/predictions-320.json)

## Training

Each galaxy is one decision. Qwen assigns probabilities to eight answer letters without generating text. Trajectory’s RLCD training minimizes Brier loss, the squared difference between those probabilities and a target of one for the catalog label and zero for the other seven. [Training harness](experiments/training/decision_harness.py)

The LoRA checkpoint saw 8,000 distinct galaxies from the 44,352-image training split, in 250 updates of 32 over three runs. Each run used a peak learning rate of 6×10⁻⁵ and a floor of 1.8×10⁻⁵. Those three runs took about six hours and cost **$13.10** in training and runtime. Separate pilots and evaluations cost extra. We also tried continuing to 13,344 galaxies. None of the later checkpoints we evaluated improved on the 8,000-image checkpoint. [Training receipts](experiments/eval-320/cost-audit/summary.json) · [Later checkpoint scores](experiments/astrosight-next/checkpoint-selection-256/scores.json)

## Evaluation

We froze the trained checkpoint and drew 320 galaxies from the authors’ 11,088-image test split without looking at labels. We excluded all training images and the 256 images previously used to monitor training. The directly evaluated models saw the same galaxy, classification question and eight choices. Qwen and Jev selected a class directly. Astra, Opus and Gemini generated an answer, with refusals and unparseable answers counted as incorrect. Jev required a 28-pixel black border around the original 224×224 galaxy pixels. For AstroSight, we matched the authors’ published answers by galaxy ID. [Frozen test plan](experiments/eval-320/protocol.md)

The training and test sets shared no SDSS object IDs. One pair of cutouts shows the same interacting system from slightly different centers. Removing all nine test galaxies within three arcminutes of a training target preserved the ranking, including Qwen at 209/311 and Gemini at 166/311. [Sky-overlap audit and images](experiments/eval-320/sky-overlap/README.md)

## Repo

- **Try the quiz.** Play it at [galaxy-morphology.vercel.app](https://galaxy-morphology.vercel.app), or open [fieldtest/site/index.html](fieldtest/site/index.html) from a local copy. Each game draws 10 images from a curated pool of 79. The model answers are saved, so playing needs no API key.
- **Verify the results.** From the repo root, run `python3 experiments/eval-320/verify_results.py` to score the published answers offline. Run `python3 experiments/eval-320/render_numbers.py` to rebuild the detailed results document.
- **Explore the experiments.** The [experiment guide](experiments/README.md) links the training setup, evaluation and saved records. The full image dataset and raw API responses are excluded. The quiz includes its own photos.
- **Rebuild the presentation.** Run `python3 fieldtest/build.py` for the quiz. [figures/render.py](figures/render.py) rebuilds the seven HTML-based figures with Playwright and Chromium. The quiz screenshot is supplied separately.

## Credits

Photos from the Sloan Digital Sky Survey. Labels from [Galaxy Zoo 2](https://doi.org/10.1093/mnras/stt1458) in the eight-class split released with [AstroSight](https://doi.org/10.1088/1538-3873/ae5f46) ([dataset](https://huggingface.co/datasets/kk1999ddk/galaxy-morphology-classification)). Built by [Will Cagas](https://wcagas.com).
