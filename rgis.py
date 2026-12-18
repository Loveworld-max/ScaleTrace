import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)

spatial = ["concentration", "hhi", "spatial_sd"]


def design(d, features, mean, sd):
    z = np.clip((d[features].values - mean) / sd, -3, 3)
    return np.column_stack([np.ones(len(z)), z])


def fit(d, features):
    mu = d[features].values.mean(0)
    sd = d[features].values.std(0)
    assert not len(sd) or min(sd) > 1e-10
    x = design(d, features, mu, sd)
    pairs = []
    for c, a in d.groupby("category"):
        i = a.index[a.label == 1].values
        j = a.index[a.label == 0].values
        assert len(i) * len(j) > 0
        pairs.append((i, j))
    local = d.l.values
    delta = d.g.values - local

    def loss(w):
        alpha = expit(x @ w)
        s = local + delta * alpha
        obj = 0.0
        grad = np.zeros(len(s))
        for i, j in pairs:
            dif = s[j][None, :] - s[i][:, None]
            obj += np.logaddexp(0, dif).mean()
            p = expit(dif) / dif.size
            grad[i] = -p.sum(1)
            grad[j] = p.sum(0)
        return obj / len(pairs) + 0.01 * (w @ w), x.T @ (
            grad * delta * alpha * (1 - alpha)
        ) / len(pairs) + 0.02 * w

    res = minimize(
        loss,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-12, "gtol": 1e-9},
    )
    assert res.success
    return dict(features=features, mu=mu.tolist(), sd=sd.tolist(), w=res.x.tolist())


def apply(d, model):
    x = design(d, model["features"], model["mu"], model["sd"])
    a = expit(x @ model["w"])
    return d.l.values + a * (d.g.values - d.l.values), a


def metrics(y, v):
    p, r, _ = precision_recall_curve(y, v)
    return (
        np.array(
            [
                roc_auc_score(y, v),
                average_precision_score(y, v),
                np.max(2 * p * r / np.maximum(p + r, 1e-12)),
            ]
        )
        * 100
    )


def statistics(sm):
    z = sm.astype(float).reshape(37, 14, 37, 14).mean((1, 3)).ravel()
    d = np.maximum(z - np.median(z), 0)
    p = d / max(d.sum(), 1e-12)
    return np.partition(p, -14)[-14:].sum(), p @ p, z.std()


def image_scores(train, valid, test):
    """Fit on source training/validation tuples and return target scores."""
    x, raw, y, _, _ = train
    v, vr, vy, cats, vs = valid
    t, tr, _, _, ts = test
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 1e-5) * 32
    x, v, t = [(a - mu) / sd for a in (x, v, t)]
    choices = []
    for C in (0.1, 1.0, 10.0):
        lr = LogisticRegression(C=C, solver="lbfgs", max_iter=1000, tol=1e-8).fit(x, y)
        b = lr.decision_function(v)
        vals = []
        for c in np.unique(cats):
            i = cats == c
            if len(np.unique(vy[i])) != 2:
                raise ValueError("Each validation category needs both labels")
            vals.append(
                [
                    -roc_auc_score(vy[i], b[i]),
                    -average_precision_score(vy[i], b[i]),
                    np.mean(np.logaddexp(0, b[i]) - vy[i] * b[i]),
                ]
            )
        choices.append((tuple(np.mean(vals, 0)), lr))
    best = min(choices, key=lambda a: a[0])[1]
    g = best.decision_function(x)

    def frame(tokens, r, stats):
        d = pd.DataFrame(stats, columns=spatial)
        d["l"] = (r - raw.mean()) / max(raw.std(), 1e-12)
        d["g"] = (best.decision_function(tokens) - g.mean()) / max(g.std(), 1e-12)
        return d

    d = frame(v, vr, vs)
    d["category"] = cats
    d["label"] = vy
    return apply(frame(t, tr, ts), fit(d, spatial))[0]
