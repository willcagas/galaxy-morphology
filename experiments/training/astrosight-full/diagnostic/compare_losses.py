"""Paired loss-function check on saved, matched-exposure frozen image features."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VISION = ROOT / "vision-probe"
sys.path.insert(0, str(VISION))
from probe import CLASSES, load_features, paired, read_json, require, sha, verify_inputs, write_json


def objective(theta, x, y, penalty, loss):
    w = theta.reshape(x.shape[1] + 1, y.shape[1])
    log_p = log_softmax(x @ w[:-1] + w[-1], axis=1)
    p = np.exp(log_p)
    error = p - y
    if loss == "log":
        data_loss = -(y * log_p).sum() / len(y)
        delta = error / len(y)
    elif loss == "brier":
        data_loss = .5 * np.square(error).sum() / len(y)
        delta = p * (error - (p * error).sum(axis=1, keepdims=True)) / len(y)
    else:
        raise ValueError(loss)
    grad = np.vstack([x.T @ delta + penalty * w[:-1], delta.sum(axis=0)])
    return data_loss + .5 * penalty * np.square(w[:-1]).sum(), grad.ravel()


def gradient_check():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(17, 5))
    y = np.eye(3)[rng.integers(0, 3, 17)]
    w = rng.normal(size=18)
    for loss in ("log", "brier"):
        _, grad = objective(w, x, y, .1, loss)
        numeric = []
        for axis in np.eye(len(w)):
            left = objective(w-1e-5*axis, x, y, .1, loss)[0]
            right = objective(w+1e-5*axis, x, y, .1, loss)[0]
            numeric.append((right-left)/2e-5)
        require(np.max(np.abs(np.array(numeric)-grad)) < 1e-8, "Gradient check failed")


def metrics(w, x, y):
    log_p = log_softmax(x @ w[:-1] + w[-1], axis=1)
    pred = log_p.argmax(axis=1)
    return {"correct": int((pred == y).sum()), "n": len(y),
            "log_loss": float(-log_p[np.arange(len(y)), y].mean()),
            "half_brier": float(.5*np.sum((np.exp(log_p)-np.eye(8)[y])**2,axis=1).mean())}, pred


def main():
    gradient_check()
    cases, _, audit = verify_inputs()
    matrix = load_features(cases, audit)
    steps = read_json(ROOT/"training/state/consumed.json")
    require(set(steps) == {str(i) for i in range(1,33)} and all(len(v)==32 for v in steps.values()), "Training steps changed")
    ids = [v for i in range(1,33) for v in steps[str(i)]]
    require(len(set(ids)) == 774, "Wrong training exposures")
    lookup = {r["id"]: i for i,r in enumerate(cases["train"])}
    idx = [lookup[i] for i in ids]
    x = matrix["train"][idx]
    labels = np.array([CLASSES.index(cases["train"][i]["letter"]) for i in idx])
    y = np.eye(8)[labels]
    scaler = StandardScaler().fit(x)
    x = scaler.transform(x)
    retro = VISION/"scale8000/retrospective256"
    features = retro/"features.npz"
    require(sha(features) == read_json(retro/"extraction.json")["features_sha256"], "Wrong official features")
    used = read_json(retro/"paired-predictions.json")
    with np.load(features,allow_pickle=False) as archive:
        ix = dict(zip(archive["ids"].tolist(),archive["features"].astype(np.float64),strict=True))
        require(len(ix) == len(used) == 256 and ix.keys()=={r["id"] for r in used}, "Official ID mismatch")
        eval_matrix = {"validation_256":matrix["validation"], "retrospective_official_256":np.array([ix[r["id"]] for r in used])}
    eval_rows = {"validation_256":cases["validation"],"retrospective_official_256":used}
    prior = read_json(HERE/"predictions.json")
    protocol = HERE/"loss-comparison-protocol.txt"
    out = {"protocol_sha256":sha(protocol),"script_sha256":sha(Path(__file__)),"n_exposures":len(y),
           "n_unique":len(set(ids)),"nominal_l2_coefficient":1 / (.1*len(y)),"fits":{},"evaluation":{}}
    fitted = {}
    for name in ("log","brier"):
        res = minimize(objective, np.zeros((x.shape[1]+1)*8), args=(x,y,1/(.1*len(y)),name),
                       jac=True,method="L-BFGS-B",options={"gtol":1e-6,"ftol":1e-12,"maxiter":2000})
        norm = float(np.linalg.norm(res.jac,ord=np.inf))
        require(res.success and norm < 1e-5 and np.isfinite(res.fun), f"Unconverged {name}: {res.message}, gradient {norm}")
        fitted[name]=res.x.reshape(-1,8)
        out["fits"][name]={"iterations":int(res.nit),"objective":float(res.fun),"gradient_max":norm,"solver_message":str(res.message)}
    for split, rows in eval_rows.items():
        xv=scaler.transform(eval_matrix[split])
        targets=np.array([CLASSES.index(r["letter"]) for r in rows])
        result, predictions = {}, {}
        for name,w in fitted.items():
            result[name], predictions[name] = metrics(w,xv,targets)
        reference=np.array([CLASSES.index(prior[split][r["id"]]) for r in rows])
        result["original_sklearn_log"]={"correct":int((reference==targets).sum()),"decisions_equal_strict_scipy_log":int((reference==predictions["log"]).sum())}
        result["brier_minus_log"]=paired(np.array(CLASSES)[targets],np.array(CLASSES)[predictions["brier"]],np.array(CLASSES)[predictions["log"]])
        out["evaluation"][split]=result
    write_json(HERE/"loss-comparison.json",out)
    print(out["fits"])
    print(out["evaluation"])


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
