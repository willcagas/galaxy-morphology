# Galaxy coordinates and shared fields

All 55,440 AstroSight images have a Galaxy Zoo 2 asset ID, an SDSS DR7 target ID and a catalog sky position. The audit joins those identifiers to right ascension and declination in the Hart et al. catalog and measures great-circle distances between training and test centers. It also checks the actual 8,000 optimizer-used images against the 320-image comparison by a second method. [AstroSight dataset and paper](https://doi.org/10.1088/1538-3873/ae5f46) · [Image-to-object mapping](https://zenodo.org/records/3565489) · [Galaxy Zoo coordinates](https://data.galaxyzoo.org/)

| Training and test samples | Same DR7 target | Pairs within 1″ | Within 5″ | Within 10″ | Closest pair |
|---|---:|---:|---:|---:|---:|
| 8,000 trained and 320 tested | 0 | 0 | 0 | 0 | 10.563″ |
| All 44,352 and the 320 tested | 0 | 0 | 0 | 0 | 10.563″ |
| Published 44,352 and 11,088 | 0 | 0 | 6 | 21 | 2.747″ |

The closest pair in the 320-image comparison has two different SDSS target centers. The [source images](closest-pairs.png) show the same pair of bright components with different centering and scale. A shared sky field is visible despite distinct images and target IDs. The closest pair in the full published split also shares a field.

The 320 remain the original frozen test. A sensitivity check removing the closest test cutout (GZ2 159294) gives Qwen 215/319, Astra 134/319 and Opus 152/319. A wider check removes every test galaxy within 3 arcminutes of a training center, regardless of visible similarity. This gives Qwen 209/311, Astra 131/311 and Opus 149/311. The nine excluded test asset IDs and their distances are recorded in [the audit](audit.json). These checks were added after the original scores were known.

From the repository root, put the two catalogs named in [the source list](audit.json) (`gz2_filename_mapping.csv` and `gz2_hart16.csv.gz`) in a local catalog directory. Place the authors’ pinned `train.jsonl` and `test.jsonl` in `experiments/data/cache/`. The URLs and file hashes for those two split files are in [the dataset loader](../../data/prepare.py). The coordinate audit only needs these four public files and the training receipts included here.

```bash
python3 experiments/eval-320/sky-overlap/check.py --catalog-dir /path/to/catalogs
```

To redraw the [nearest-pair figure](closest-pairs.png), also prepare the two image parquet files with `python3 experiments/data/prepare.py`, then run `python3 experiments/eval-320/sky-overlap/field_review.py --review-dir /path/to/output`. The figure generator reads the coordinate audit and the original cutouts.
