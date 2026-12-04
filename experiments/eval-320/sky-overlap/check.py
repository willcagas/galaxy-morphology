"""Cross-match the published target centers by DR7 object IDs and spherical separation."""
import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PANEL = HERE.parent
ROOT = PANEL.parent
CATALOG_FILES = {
    "gz2_filename_mapping.csv": {
        "url": "https://zenodo.org/records/3565489/files/gz2_filename_mapping.csv?download=1",
        "sha256": "7abe9a28b18f7cbaee102383fa29efaa5e1f0b67d6b819e70164eaf9611eb2e7",
    },
    "gz2_hart16.csv.gz": {
        "url": "https://gz2hart.s3.amazonaws.com/gz2_hart16.csv.gz",
        "sha256": "48b8cf496cc7c81676a1620a832292a297701892f24aeb587f6497018afd1fa7",
    },
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def galaxy_splits():
    # Reuse the audited optimizer receipts and source-ID mapping for this checkpoint.
    location = ROOT / "astrosight-next/training/prepare.py"
    spec = importlib.util.spec_from_file_location("training_provenance", location)
    training = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(training)
    # The original image ID is a deterministic hash of the published asset ID.
    # Reconstruct that join from the release rather than requiring the private upload.
    audit = training.read(training.FROZEN / "audit.json")
    splits_path = training.FROZEN / "splits.json"
    training.require(sha256(splits_path) == audit["split_sha256"], "Frozen training split changed")
    splits = training.read(splits_path)

    def release_assets(name):
        path = ROOT / "data/cache" / f"{name}.jsonl"
        training.require(sha256(path) == audit["source_files_sha256"][path.name], f"{name} release changed")
        return [Path(row["images"][0]).stem for row in training.rows(path)]

    train_assets = release_assets("train")
    test = release_assets("test")
    train = set(train_assets)
    training.require(len(train) == len(train_assets) == 44352 and train.isdisjoint(test), "Invalid release split")
    sources = {"g-" + hashlib.sha256(f"astrosight-full-v1:{asset}".encode()).hexdigest()[:20]: asset
               for asset in train_assets}
    training.require(len(sources) == 44352 and sources.keys() == {k for k, v in splits.items() if v == "train"},
                     "Reconstructed IDs differ from the frozen training split")
    trained = {sources[k] for k in training.history(sources.keys())}
    key = PANEL / "sealed/answers.jsonl"
    assert sha256(key) == training.read(PANEL / "freeze.json")["sealed_key_sha256"]
    selected = training.rows(key)
    assert all(test[r["source_test_index"]] == r["source_asset_id"] for r in selected)
    screen = {r["source_asset_id"] for r in selected}
    assert (len(train), len(trained), len(set(test)), len(screen)) == (44352, 8000, 11088, 320)
    return train, trained, set(test), screen


def coordinates(cache, galaxies):
    for name, source in CATALOG_FILES.items():
        if sha256(cache / name) != source["sha256"]:
            raise ValueError(f"Catalog checksum differs for {name}")
    objects = {}
    with (cache / "gz2_filename_mapping.csv").open() as stream:
        for row in csv.DictReader(stream):
            asset_id = row["asset_id"]
            if asset_id in galaxies:
                if asset_id in objects:
                    raise ValueError(f"Duplicate asset mapping: {asset_id}")
                objects[asset_id] = row["objid"]  # Keep 18-digit SDSS identifiers exact.
    relevant = set(objects.values())
    centers = {}
    with gzip.open(cache / "gz2_hart16.csv.gz", "rt") as stream:
        reader = csv.reader(stream)
        cols = next(reader)
        oid, ra, dec = (cols.index(k) for k in ("dr7objid", "ra", "dec"))
        for row in reader:
            obj = row[oid]
            if obj in relevant:
                if obj in centers:
                    raise ValueError(f"Duplicate coordinate record: {obj}")
                pos = float(row[ra]), float(row[dec])
                if not (0 <= pos[0] < 360 and -90 <= pos[1] <= 90):
                    raise ValueError(f"Invalid sky position for {obj}")
                centers[obj] = pos
    missing = [a for a in galaxies if a not in objects or objects[a] not in centers]
    if missing:
        raise ValueError(f"Missing coordinates on {len(missing)} assets, e.g. {sorted(missing)[:3]}")
    return {a: {"dr7objid": obj, "ra_deg": centers[obj][0], "dec_deg": centers[obj][1]}
            for a, obj in objects.items()}


def unit_vectors(degrees):
    ra, dec = np.radians(degrees).T
    return np.column_stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)))


def arcsec(chord):
    return np.degrees(2 * np.arcsin(np.clip(chord / 2, 0, 1))) * 3600


def compare(training, testing, catalog, independent_check=False):
    tr_ids, te_ids = sorted(training), sorted(testing)
    def positions(ids):
        return np.array([[catalog[a]["ra_deg"], catalog[a]["dec_deg"]] for a in ids])
    tr_deg, te_deg = positions(tr_ids), positions(te_ids)
    tr_vectors, te_vectors = unit_vectors(tr_deg), unit_vectors(te_deg)
    index = cKDTree(tr_vectors)
    nearest_chord, nearest_i = index.query(te_vectors)
    nearest = arcsec(nearest_chord)
    if independent_check:
        # Independent exhaustive haversine computation for all 2.56M headline pairs.
        tr_ra, tr_dec = np.radians(tr_deg).T
        for i, (ra, dec) in enumerate(np.radians(te_deg)):
            delta = np.sin((tr_dec-dec)/2)**2 + np.cos(tr_dec)*np.cos(dec)*np.sin((tr_ra-ra)/2)**2
            distances = 7200*np.degrees(np.arcsin(np.sqrt(np.clip(delta,0,1))))
            if not np.isclose(nearest[i], distances.min(), rtol=1e-9, atol=1e-8):
                raise ValueError("Independent angular separation differs")
    limits = [1, 3, 5, 10, 30] + ([60, 120, 180] if independent_check else [])
    radius = 2 * np.sin(np.radians(max(limits)/3600)/2)
    neighbors = index.query_ball_point(te_vectors, radius)
    pairs = sorted((float(arcsec(np.linalg.norm(te_vectors[i]-tr_vectors[j]))), te_ids[i], tr_ids[j])
                   for i,js in enumerate(neighbors) for j in js)
    nearest_test_i = int(np.argmin(nearest))
    def galaxy(asset):
        return {"asset_id": asset, **catalog[asset]}
    return {
        "training_targets": len(training), "test_targets": len(testing),
        "training_with_coordinates": len(tr_vectors), "test_with_coordinates": len(te_vectors),
        "identical_dr7_target_ids": len({catalog[a]["dr7objid"] for a in training} &
                                        {catalog[a]["dr7objid"] for a in testing}),
        "pair_count_at_or_within_arcsec": {n: sum(d<=n for d,_,_ in pairs) for n in limits},
        "distinct_test_targets_at_or_within_arcsec": {n: int(np.count_nonzero(nearest<=n)) for n in limits},
        "closest_separation_arcsec": float(nearest[nearest_test_i]),
        "closest_pair": {"test": galaxy(te_ids[nearest_test_i]), "train": galaxy(tr_ids[nearest_i[nearest_test_i]])},
        "closest_pairs_within_10_arcsec": [{"arcsec": round(d,6), "test_asset": a, "train_asset": b,
                                            "test_dr7objid": catalog[a]["dr7objid"],
                                            "train_dr7objid": catalog[b]["dr7objid"]}
                                           for d,a,b in pairs if d<=10],
        **({"field_review_candidates_within_180_arcsec": [
            {"arcsec": round(d,6), "test_asset": a, "train_asset": b} for d,a,b in pairs
        ]} if independent_check else {}),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog-dir", type=Path, default=ROOT / "data/cache")
    args = ap.parse_args()
    train, trained, test, screen = galaxy_splits()
    catalog = coordinates(args.catalog_dir, train | test)
    result = {
        "dataset": "AstroSight eight-class Galaxy Zoo 2 (GZ2) galaxy morphology classification, SDSS images",
        "astrosight_reference": "https://doi.org/10.1088/1538-3873/ae5f46",
        "image_mapping_reference": "https://zenodo.org/records/3565489",
        "catalog_reference": "https://data.galaxyzoo.org/",
        "sources": CATALOG_FILES, "catalog_join": "asset_id -> SDSS DR7 objid -> Hart 2016 dr7objid, ra, dec",
        "coordinate_units": "J2000 target centers; input degrees, great-circle separations in arcseconds",
        "native_checkpoint": "cpt_d14dc0c9-652a-4915-a336-71d53484c59e",
        "all_assets_with_coordinates": len(catalog),
        "trained_8000_vs_frozen_320": compare(trained, screen, catalog, independent_check=True),
        "all_44352_vs_frozen_320": compare(train, screen, catalog),
        "all_44352_vs_all_11088": compare(train, test, catalog),
    }
    (HERE/"audit.json").write_text(json.dumps(result, indent=2)+"\n")
    for name, row in result.items():
        if isinstance(row, dict) and "training_targets" in row:
            print(name, row["identical_dr7_target_ids"], row["pair_count_at_or_within_arcsec"],
                  round(row["closest_separation_arcsec"],3))


if __name__ == "__main__":
    main()
