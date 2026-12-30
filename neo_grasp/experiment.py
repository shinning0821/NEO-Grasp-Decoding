"""Calibration-to-Daily evaluation. No test labels enter any fit or update."""
from collections import defaultdict

import numpy as np

from .features import extract
from .metrics import evaluate, history_correct
from .models import Logistic, Ridge, moments
from .signals import normalize


def run(subjects, budgets, *, encoder=None, positions=None, flatten=False, probes=True):
    """Each subject has full calibration plus a separate Daily test recording."""
    if len(subjects) < 2:
        raise ValueError("Transfer needs at least two participants")
    if flatten and (encoder is None or not probes):
        raise ValueError("Flatten requires the encoder and logistic probes")
    keys = sorted(subjects)
    budgets = sorted(set(budgets))
    train, stats = {}, {}
    branches = ["cov", "power"] + (["brain"] if encoder is not None else [])
    heads = [name for name in branches if name != "power"] + (["flatten"] if flatten else [])
    positions = {} if positions is None else positions
    for key in keys:
        sub = subjects[key]
        x = normalize(sub.calibration, sub.scales["full"])
        train[key] = extract(x, encoder, positions.get(key), flatten)
        stats[key] = {name: moments(train[key][name]) for name in branches}

    def probe(group, name):
        return Logistic.fit(np.concatenate([train[k][name] for k in group]))

    pooled = {name: probe(keys, name) for name in heads} if probes else {}
    scores = defaultdict(list)
    for key in keys:
        sub = subjects[key]
        donors = [k for k in keys if k != key]
        source_scale = np.median([subjects[k].scales["full"] for k in donors], axis=0)
        ridge = {name: Ridge.fit([stats[k][name] for k in donors]) for name in branches}
        source = {name: probe(donors, name) for name in pooled}
        fixed_cue = np.arange(len(sub.fixed))
        n = len(fixed_cue)

        def record(name, setting, z):
            # Fixed windows are scored separately and never enter the rolling history.
            stream = z[n:]
            scores[name, setting, "fixed"].append(evaluate(z[:n], fixed_cue))
            scores[name, setting, "stream"].append(evaluate(stream, sub.cue))
            shifted = history_correct(stream.astype("float32"), sub.segment)
            scores[name, setting, "stream-10s"].append(evaluate(shifted, sub.cue))

        for k in [*budgets, "full"]:
            scale = source_scale if k == 0 else sub.scales[k]
            count = len(sub.calibration) if k == "full" else 2*k
            x = np.concatenate([sub.calibration[:count], sub.fixed, sub.stream])
            features = extract(normalize(x, scale), encoder, positions.get(key), flatten)
            query = {name: v[count:] for name, v in features.items()}
            setting = f"transfer-{k}"
            parts = {}
            for name in branches:
                own = features[name][:count] if count else None
                parts[name] = ridge[name].score(query[name], own)
                record("ridge-" + name, setting, parts[name])
            record("dual", setting, (parts["cov"] + parts["power"]) / 2)
            if "brain" in parts:
                merged = np.mean([parts[t] for t in ("brain", "cov", "power")], axis=0)
                record("fusion", setting, merged)
            for name, shared in pooled.items():
                model = "logistic-" + name
                if k == "full":
                    record(model, "personal", probe([key], name).score(query[name]))
                    record(model, "pooled", shared.score(query[name]))
                elif k == 0:
                    record(model, setting, source[name].score(query[name]))
                else:
                    own = features[name][:count]
                    record(model, f"personal-{k}", Logistic.fit(own).score(query[name]))
                    record(model, setting, source[name].adapt(own).score(query[name]))
    return {label: np.mean(rows, axis=0) for label, rows in scores.items()}
