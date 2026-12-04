"""Paired analysis for the prespecified 256-galaxy comparison."""
import math
from collections import Counter

import numpy as np


def paired(candidate, comparator):
    if len(candidate) != len(comparator) or not candidate:
        raise ValueError("Unequal or empty comparison")
    differences = np.array(candidate, dtype=int) - np.array(comparator, dtype=int)
    wins, losses = int(sum(differences == 1)), int(sum(differences == -1))
    n = wins + losses
    p = min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / (2**n))
    rng = np.random.default_rng(20261202)
    replicates = rng.choice(differences, size=(20000, len(differences)), replace=True).mean(axis=1)
    return {"qwen_correct": int(sum(candidate)), "opponent_correct": int(sum(comparator)),
            "only_qwen": wins, "only_opponent": losses, "both_correct": int(sum(candidate) - wins),
            "both_wrong": len(candidate) - int(sum(candidate)) - losses,
            "qwen_minus_opponent_pp": float(100 * differences.mean()), "exact_two_sided_p": p,
            "paired_bootstrap_95_pp": (100 * np.quantile(replicates, [.025, .975])).tolist()}


def score_predictions(answers, predictions):
    keys = sorted(answers)
    if set(predictions) != {"candidate", "astra", "opus", "base"} or any(set(p) != set(keys) for p in predictions.values()):
        raise ValueError("All four inference systems must have predictions on exactly the same cases")
    correct = {name: [preds[key] == answers[key] for key in keys] for name, preds in predictions.items()}
    output = {"n": len(keys), "class_n": dict(sorted(Counter(answers.values()).items())), "systems": {}, "comparisons": {}}
    for name, flags in correct.items():
        per_class = Counter(answers[key] for key, flag in zip(keys, flags) if flag)
        output["systems"][name] = {"correct": sum(flags), "accuracy": sum(flags) / len(flags),
                                   "correct_by_class": {k: per_class[k] for k in output["class_n"]},
                                   "invalid_model_answers": sum(pred is None for pred in predictions[name].values())}
    passed = True
    for opponent in ("astra", "opus", "base"):
        data = paired(correct["candidate"], correct[opponent])
        eligible = passed and opponent != "base"
        data["confirmatory_eligible"] = eligible
        passed = eligible and data["qwen_minus_opponent_pp"] > 0 and data["exact_two_sided_p"] < .05
        data["confirmed_superiority"] = passed
        output["comparisons"][opponent] = data
    return output
