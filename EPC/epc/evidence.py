"""Frozen EPC detection rule. Input is the three native model outputs on one source."""
import math

import numpy as np

SEEDS = (20261122, 20261123, 20261124)


def line_summary(record):
    pairs = record["native_raw_line_scores"]
    if not pairs:
        raise ValueError("No scored source lines for " + record["sample_id"])
    ordered = np.sort(np.fromiter((pair[1] for pair in pairs), float, len(pairs)))[::-1]
    top_count = min(5, len(ordered))
    return np.array([
        ordered[0], ordered[:top_count].mean(),
        ordered[0] - ordered[min(1, top_count - 1)], ordered[0] - np.median(ordered),
        ordered.mean(), ordered.std(), np.log1p(len(ordered))
    ])


def features(records):
    if len(records) != len(SEEDS):
        raise ValueError("Expected three EPC outputs in seed order")
    signature = {(row["sample_id"], row["row"], row["source_sha256"], row["status"]) for row in records}
    if len(signature) != 1 or records[0]["status"] != "OK":
        raise ValueError("Inputs differ in source, sample or status")
    margins = []
    for row in records:
        p = np.clip(row["probability_vulnerable"], 1e-7, 1 - 1e-7)
        t = row["threshold"]
        margins.append(np.log(p / (1 - p)) - np.log(t / (1 - t)))
    margins = np.asarray(margins)
    native = np.array([row["features"] for row in records], dtype=np.float32)
    line = np.array([line_summary(row) for row in records])
    base = float(margins.mean())
    x = np.r_[base, margins.min(), margins.max(), margins.std(), native.mean(0), native.std(0),
              line.mean(0), line.std(0)]
    if x.shape != (30,) or not np.isfinite(x).all():
        raise ValueError("Invalid EPC evidence features")
    return x, base


class F1Detector:
    def __init__(self, frozen):
        if frozen["name"] != "line_evidence":
            raise ValueError("This export expects a fitted line-evidence model")
        model = frozen["head"]
        self.mu = np.asarray(model["mu"])
        self.sd = np.asarray(model["sd"])
        self.weights = np.asarray(model["w"][:-1])
        self.bias = float(model["w"][-1])
        self.threshold = float(frozen["threshold"])

    def predict(self, records):
        x, base = features(records)
        scaled = np.clip((x - self.mu) / self.sd, -5, 5)
        score = float(base + scaled @ self.weights + self.bias)
        return 1 / (1 + math.exp(-score)), int(score > self.threshold)
