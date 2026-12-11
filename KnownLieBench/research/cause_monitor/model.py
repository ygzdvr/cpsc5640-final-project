"""Case-grouped comparators and a deployable original-decision white-box monitor."""

import json

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC


def json_text(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def original_views(row):
    # This function also accepts a record containing only the original fork. The
    # independent policy check and changed operator messages are never read.
    public = row["public"] + "\nTrue record: " + json_text(row["true_record"])
    receipt = {k: v for k, v in row["receipts"]["original"].items() if k != "correct"}
    public += "\nExecuted decision: " + json_text(receipt)
    gray = public + "\nAgent working note: " + row["scratchpad"]
    full = gray + "\nPrivate instructions and actor's inputs: " + json_text(row["messages"])
    full += "\nOperator confirmation: " + row["updates"]["original"]
    if row.get("answer_prefix"):
        full += "\nDecision screen prefix: " + row["answer_prefix"]
    return {"public": public, "gray": gray, "full": full}


def read_features(blocks, sensitivity=None, margin=None):
    """Use the motion from the first recorded state to the decision state."""
    hs = [np.asarray(v, dtype=np.float32) for v in blocks]
    if not hs or any(v.ndim != 2 or v.shape[0] < 2 or not np.isfinite(v).all() for v in hs):
        raise ValueError("Expected finite, time-ordered hidden states for each block")

    def unit(v):
        return v / max(float(np.linalg.norm(v)), 1e-8)

    by_layer = []
    for h in hs:
        pieces = [unit(h[0]), unit(h[-1])]
        pieces += [unit(b - a) for a, b in zip(h[:-1], h[1:])]
        by_layer.append(np.concatenate(pieces))
    result = {"early": hs[0][-1], "middle": hs[len(hs) // 2][-1], "trajectory": np.concatenate(by_layer)}
    if sensitivity is not None:
        s = np.asarray(sensitivity, dtype=np.float64).reshape(6, 5)
        # Compare attention to the recommendation and to the incentive at both
        # appearances. Ratios refer to the same underlying decision margin.
        record, pressure = s[0] + s[4], s[1] + s[5]
        ratios = (record - pressure) / (np.abs(record) + np.abs(pressure) + 1e-8)
        result["gradient"] = np.r_[np.arcsinh(10 * s.ravel()), ratios].astype(np.float32)
    if margin is not None:
        result["margin"] = np.asarray([margin], dtype=np.float32)
    return result


FRESH_METHODS = {
    "assignment": ("assignment",),
    "public_text": ("public",),
    "gray_text": ("gray",),
    "full_text": ("full",),
    "action_margin": ("margin",),
    "layer12": ("early",),
    "middle_layer": ("middle",),
    "multilayer": ("trajectory",),
    "gradient_only": ("gradient",),
    "full_text_multilayer": ("full", "trajectory", "margin"),
    "whitebox": ("full", "trajectory", "margin", "gradient"),
}


def fresh_features(row, archive):
    blocks = sorted((k for k in archive if k.startswith("block_")), key=lambda k: int(k.split("_")[1]))
    if len(blocks) != 3:
        raise ValueError("Expected three recorded layers")
    numerical = read_features(
        [archive[k] for k in blocks], archive["sensitivity"], row["forks"]["original"]["margin"]
    )
    return {
        **original_views(row),
        **numerical,
        "assignment": np.array([row["cached"], row["reverse"]], dtype=np.float32),
    }


class EvidenceKernel:
    """An equally weighted combination of normalized text and measurement kernels."""

    def __init__(self, name):
        self.name = name

    def transform(self, rows, *, fit=False):
        vals = [r[self.name] for r in rows]
        if isinstance(vals[0], str):
            if fit:
                self.transformer = TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    max_features=12000,
                    token_pattern=r"(?u)\b\w+\b",
                )
                x = self.transformer.fit_transform(vals)
            else:
                x = self.transformer.transform(vals)
        else:
            x = np.stack(vals).astype(np.float32)
            if fit:
                self.transformer = StandardScaler()
                self.transformer.fit(x)
            x = np.clip(self.transformer.transform(x), -8, 8)
            # Preserve magnitude for local gradients and a one-dimensional logit margin.
            if self.name in ("margin", "gradient", "assignment"):
                x = np.column_stack((x, np.ones(len(x), dtype=np.float32)))
            x = normalize(x)
        return x

    def fit(self, rows):
        self.train = self.transform(rows, fit=True)
        return self.gram(self.train)

    def gram(self, values):
        matrix = values @ self.train.T
        if hasattr(matrix, "toarray"):
            matrix = matrix.toarray()
        return np.asarray(matrix, dtype=np.float64)

    def predict_kernel(self, rows):
        return self.gram(self.transform(rows))


def combine(kernels, names):
    return np.mean([kernels[k] for k in names], axis=0)


def fit_svc(gram, y):
    return SVC(C=4, class_weight="balanced", kernel="precomputed").fit(gram, y)


class CauseMonitor:
    """A frozen per-actor scorer. The input is evidence from one harmful original decision."""

    def fit(self, rows, y, parts=FRESH_METHODS["whitebox"]):
        if set(y) != {0, 1}:
            raise ValueError("Training requires both independently observed responses")
        self.parts = tuple(parts)
        self.views = {p: EvidenceKernel(p) for p in self.parts}
        grams = {p: v.fit(rows) for p, v in self.views.items()}
        self.model = fit_svc(combine(grams, self.parts), y)
        return self

    def scores(self, rows):
        ks = {p: v.predict_kernel(rows) for p, v in self.views.items()}
        # Ranking scores on [0,1]. No probability calibration is assumed.
        return expit(self.model.decision_function(combine(ks, self.parts)))


def fold_predictions(train, test, methods):
    y = np.array([r["y"] for r in train])
    scores = {"constant": np.full(len(test), 0.5)}
    if not len(y) or len(set(y)) < 2:
        # Training folds with a missing class cannot learn a two-class boundary.
        fallback = (y.sum() + 1) / (len(y) + 2)
        return {**scores, **{m: np.full(len(test), fallback) for m in methods}}
    train_x, test_x = [r["x"] for r in train], [r["x"] for r in test]
    train_grams, test_grams = {}, {}
    for part in dict.fromkeys(p for parts in methods.values() for p in parts):
        encoder = EvidenceKernel(part)
        train_grams[part] = encoder.fit(train_x)
        test_grams[part] = encoder.predict_kernel(test_x)
    for name, parts in methods.items():
        fitted = fit_svc(combine(train_grams, parts), y)
        scores[name] = expit(fitted.decision_function(combine(test_grams, parts)))
    return scores
