"""Estimate incremental visits for one randomized contact policy."""
import hashlib
import json
from io import BytesIO
from urllib.request import urlopen
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

SOURCE = ("https://raw.githubusercontent.com/W-Tran/uplift-modelling/master/data/hillstrom/"
          "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv")
FEATURES = ["recency", "history", "mens", "womens", "zip_code", "newbie", "channel"]


def estimate(y, t):
    a, b = y[t == 1], y[t == 0]
    if min(len(a), len(b)) < 2:
        raise ValueError("Both arms need at least two observations")
    effect = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))
    return dict(n=len(y), treated=len(a), control=len(b), difference_pp=round(float(effect)*100, 3),
                ci95_pp=[round(float(effect+s*1.96*se)*100, 3) for s in (-1, 1)])


def top(scores, fraction=.25):
    return np.argsort(-scores, kind="stable")[:int(len(scores)*fraction)]


def main():
    raw = urlopen(SOURCE, timeout=60).read()
    data = pd.read_csv(BytesIO(raw))
    data.columns = data.columns.str.lower().str.strip()
    segment = data.segment.str.lower().str.strip()
    keep = segment.isin(["mens e-mail", "no e-mail"])
    df = data.loc[keep]
    t = (segment[keep] == "mens e-mail").astype(int).to_numpy()
    y = df.visit.astype(int).to_numpy()
    if len(df) < 40000 or not set(y) <= {0, 1}:
        raise ValueError("Unexpected Hillstrom schema")
    train, test = train_test_split(np.arange(len(df)), test_size=.30, random_state=19, stratify=t)
    x_train = pd.get_dummies(df.iloc[train][FEATURES], dtype=float)
    x_test = pd.get_dummies(df.iloc[test][FEATURES], dtype=float).reindex(columns=x_train.columns, fill_value=0)
    predictions = []
    for arm in (0, 1):
        subset = t[train] == arm
        model = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=8, min_samples_leaf=120,
                                              random_state=19)
        model.fit(x_train.loc[subset], y[train][subset])
        predictions.append(model.predict_proba(x_test)[:, 1])
    policies = {"all": np.arange(len(test)), "response_top_quarter": top(predictions[1]),
                "uplift_top_quarter": top(predictions[1]-predictions[0])}
    return {"sha256": hashlib.sha256(raw).hexdigest(), "train": len(train),
            "holdout": {k: estimate(y[test][idx], t[test][idx]) for k, idx in policies.items()}}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False, default=str))
