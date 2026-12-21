"""Neuron search: reply extraction, blind judge batches and within-review cross-validated analysis.
Pure functions on numpy arrays and plain Python, no model loading. Rows are replies; rows of one review are contiguous."""
import json
import random

import numpy as np

from roastlm.schema import FIELDS

KS = (10, 50, 200, 1000)


# ---------- replies ----------

def reply_prefix(row) -> str:
    """Gold JSON of the four labels up to and including the opening quote of the reply (as student.target_json)."""
    return json.dumps({k: row[k] for k in FIELDS}, ensure_ascii=False)[:-1] + ', "reply": "'


def close_index(text):
    """Index of the first unescaped double quote, or None."""
    i = 0
    while i < len(text):
        if text[i] == "\\":
            i += 2
        elif text[i] == '"':
            return i
        else:
            i += 1
    return None


def has_close(text) -> bool:
    return close_index(text) is not None


def extract_reply(text):
    """Reply = text before the first unescaped quote, JSON-unescaped and stripped. None if no closing quote or empty."""
    end = close_index(text)
    if end is None:
        return None
    raw = text[:end]
    try:
        raw = json.loads(f'"{raw}"', strict=False)
    except ValueError:
        pass
    return raw.strip() or None


def escape_reply(reply) -> str:
    """The reply as it stands inside a JSON string, followed by the closing quote."""
    return json.dumps(reply, ensure_ascii=False)[1:-1] + '"'


def is_prefix(a, b) -> bool:
    return list(b[:len(a)]) == list(a)


def n_reply_tokens(n_ids) -> int:
    """Tokens of reply + closing quote: the last one holds the closing quote and is not a reply token."""
    return max(1, n_ids - 1)


# ---------- blind judge batches ----------

def render(names, rows):
    """rows: dicts with product_name, text, options. Same layout as scripts/judge.py."""
    out = []
    for name, r in zip(names, rows):
        out.append(f"{name}\nТовар: {r['product_name']}\nОтзыв: {r['text']}")
        out += [f"  {k}. {o}" for k, o in enumerate(r["options"], 1)]
        out.append("")
    return "\n".join(out)


def judge_prep(samples, batch, shuffles=(("a", 1), ("b", 2))):
    """Returns ({file: text}, key). Files are a0, a1, ..., b0, ...; names R001.. restart in every file."""
    texts, key = {}, {}
    for variant, seed in shuffles:
        rng = random.Random(seed)
        order = rng.sample(range(len(samples)), len(samples))
        shown = [(i, rng.sample(range(len(samples[i]["replies"])), len(samples[i]["replies"]))) for i in order]
        for f, s in enumerate(range(0, len(shown), batch)):
            part = shown[s:s + batch]
            names = [f"R{k:03d}" for k in range(1, len(part) + 1)]
            rows = [{"product_name": samples[i]["product_name"], "text": samples[i]["text"],
                     "options": [samples[i]["replies"][j] for j in perm]} for i, perm in part]
            texts[f"{variant}{f}"] = render(names, rows)
            key[f"{variant}{f}"] = {n: {"review_index": i, "replies": perm} for n, (i, perm) in zip(names, part)}
    return texts, key


def judge_join(key, outs, n_replies):
    """outs: {file: {name: [scores]}}. Returns, per review, a list of [score_a, score_b] in reply order."""
    got = {}
    for f, names in key.items():
        if f not in outs:
            raise ValueError(f"missing output for {f}")
        for name, k in names.items():
            s = outs[f].get(name)
            if s is None:
                raise ValueError(f"{f}: {name} is missing")
            if len(s) != len(k["replies"]) or not all(type(x) in (int, float) and 0 <= x <= 10 for x in s):
                raise ValueError(f"{f}: {name} needs {len(k['replies'])} scores in 0..10, got {s}")
            got.setdefault(k["review_index"], {})[f[0]] = {r: float(x) for r, x in zip(k["replies"], s)}
    res = []
    for i, m in enumerate(n_replies):
        if sorted(got.get(i, {})) != ["a", "b"]:
            raise ValueError(f"review {i} is not scored in both variants")
        res.append([[got[i]["a"][j], got[i]["b"][j]] for j in range(m)])
    return res


def rankdata(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        ranks[m] = ranks[m].mean()
    return ranks


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def pair_agreement(scores):
    """scores: per review a list of [a, b]. Among pairs untied in both variants: (share with the same order, n, all pairs)."""
    agree = both = total = 0
    for rev in scores:
        for i in range(len(rev)):
            for j in range(i + 1, len(rev)):
                total += 1
                da, db = rev[i][0] - rev[j][0], rev[i][1] - rev[j][1]
                if da and db:
                    both += 1
                    agree += (da > 0) == (db > 0)
    return agree / both if both else float("nan"), both, total


# ---------- within-review statistics ----------

def blocks(review):
    """(start, end) of every run of equal values; rows of one review must be contiguous."""
    review = np.asarray(review)
    cut = np.r_[0, np.flatnonzero(review[1:] != review[:-1]) + 1, len(review)]
    if len(set(review.tolist())) != len(cut) - 1:
        raise ValueError("rows of one review are not contiguous")
    return list(zip(cut[:-1], cut[1:]))


def centre(x, review):
    """Subtract the review mean from every row, in place (x: (N, ...) float array). Returns x."""
    for s, e in blocks(review):
        x[s:e] -= x[s:e].mean(0)
    return x


def keep_rows(review, y):
    """Rows of reviews with at least two replies and not all scores equal."""
    keep = np.zeros(len(review), bool)
    for s, e in blocks(review):
        keep[s:e] = e - s > 1 and np.ptp(y[s:e]) > 0
    return keep


def make_pairs(review):
    """All within-review row pairs (I, J) with I < J, and the offset of every review's first pair."""
    I, J, starts, n = [], [], [], 0
    for s, e in blocks(review):
        i, j = np.triu_indices(e - s, 1)
        I.append(i + s), J.append(j + s), starts.append(n)
        n += len(i)
    return np.concatenate(I), np.concatenate(J), np.array(starts)


def pair_correct(pred, y, pairs):
    """pred, y: (P, N). Per column and review: correct pairs (ties in pred count half) and pairs untied in y. (P, R) each."""
    I, J, starts = pairs
    dy, dp = y[:, I] - y[:, J], pred[:, I] - pred[:, J]
    ok = dy != 0
    right = ok * ((dy * dp > 0) + 0.5 * (dp == 0))
    return np.add.reduceat(right, starts, axis=1), np.add.reduceat(ok.astype(float), starts, axis=1)


def pair_accuracy(pred, y, review):
    """Within-review pair accuracy of 1-D pred against 1-D y."""
    c, n = pair_correct(np.asarray(pred, float)[None], np.asarray(y, float)[None], make_pairs(review))
    return float(c.sum() / n.sum())


def bootstrap_ci(c, n, draws=1000, seed=0):
    """95% interval of sum(c) / sum(n), resampling reviews (c, n: per-review vectors)."""
    idx = np.random.default_rng(seed).integers(0, len(c), (draws, len(c)))
    r = c[idx].sum(1) / n[idx].sum(1)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def group_folds(groups, k=5, seed=0):
    """Fold of every row; all rows of a group (product) share a fold. Greedy balancing by group size."""
    groups = np.asarray(groups)
    names, counts = np.unique(groups, return_counts=True)
    if len(names) < k:
        raise ValueError(f"{len(names)} groups for {k} folds")
    order = np.random.default_rng(seed).permutation(len(names))
    order = order[np.argsort(-counts[order], kind="stable")]
    load, fold_of = np.zeros(k), {}
    for g in order:
        f = int(np.argmin(load))
        fold_of[names[g]] = f
        load[f] += counts[g]
    return np.array([fold_of[g] for g in groups])


def permute_within(y, review, nperm, seed=0):
    """(N, 1 + nperm): column 0 is y, the others shuffle y inside every review."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, np.float64)
    out = np.repeat(y[:, None], nperm + 1, axis=1)
    for s, e in blocks(review):
        for p in range(1, nperm + 1):
            out[s:e, p] = y[s:e][rng.permutation(e - s)]
    return out


# ---------- cross-validated prediction ----------

def cv_predict(X, Y, Z, fold, width, ks, kind):
    """Out-of-fold predictions for every column of Y (column 0 true scores, the rest permutations).
    X (N, D) float32, Y (N, P) and covariates Z (N, q) to regress out (q may be 0), all centred within review.
    kind 'neurons': per layer (blocks of `width` columns) and over all columns, the sum of sign(r) * x / std over the
    top k neurons by |r|. kind 'resid': per layer, the projection on sum(y * x). Training statistics come from sums per
    fold, so the training part of X is never copied. Returns ({(group, k): (P, N)}, y_eval (P, N)); y_eval is Y with the
    covariates removed (coefficients fitted on the training folds), the target the predictions are scored against."""
    N, D = X.shape
    P, q, nf = Y.shape[1], Z.shape[1], int(fold.max()) + 1
    Y32, Z32 = Y.astype(np.float32), Z.astype(np.float32)
    rows = [np.flatnonzero(fold == f) for f in range(nf)]
    st = []
    for r in rows:  # sums over the rows of each fold
        Xf = X[r]
        st.append((Xf.T @ Y32[r], Xf.T @ Z32[r], np.einsum("ij,ij->j", Xf, Xf, dtype=np.float64)))
        st[-1] = tuple(a.astype(np.float64) for a in st[-1])
    tot = [sum(s[i] for s in st) for i in range(3)]
    layers = [slice(l * width, (l + 1) * width) for l in range(D // width)]
    groups = layers + ([slice(0, D)] if kind == "neurons" else [])
    out = {(g, k): np.zeros((P, N)) for g in range(len(groups)) for k in (ks if kind == "neurons" else [0])}
    y_eval = np.zeros((P, N))
    for f, te in enumerate(rows):
        trm = fold != f
        n_tr = int(trm.sum())
        XY, XZ, XX = (tot[i] - st[f][i] for i in range(3))
        Ztr, Ytr = Z[trm].astype(np.float64), Y[trm].astype(np.float64)
        if q:
            pinv = np.linalg.pinv(Ztr.T @ Ztr)
            ZY = Ztr.T @ Ytr
            A, Bx = pinv @ ZY, pinv @ XZ.T
            XY, XX = XY - XZ @ A, XX - np.einsum("dq,qd->d", XZ, Bx)
            YY = (Ytr ** 2).sum(0) - (ZY * A).sum(0)
        else:
            A, Bx, YY = np.zeros((0, P)), np.zeros((0, D)), (Ytr ** 2).sum(0)
        y_eval[:, te] = (Y[te] - Z[te] @ A).T
        Xte, Zte = X[te], Z[te].astype(np.float64)
        good = XX > 1e-10
        if kind == "resid":
            for g, sl in enumerate(layers):
                xs = Xte[:, sl] - (Zte @ Bx[:, sl] if q else 0)
                out[g, 0][:, te] = (xs @ XY[sl]).T
            continue
        r = XY / np.sqrt(np.where(good, XX, 1)[:, None] * np.maximum(YY, 1e-10)[None])
        r[~good] = 0
        std = np.where(good, np.sqrt(XX / n_tr), 1)
        for g, sl in enumerate(groups):
            rg, kmax = r[sl], min(max(ks), sl.stop - sl.start)
            for p in range(P):
                a = np.abs(rg[:, p])
                top = np.argpartition(-a, kmax - 1)[:kmax]
                top = top[np.argsort(-a[top], kind="stable")]
                j = top + sl.start
                xs = Xte[:, j] - (Zte @ Bx[:, j] if q else 0)
                cs = np.cumsum(xs * (np.sign(rg[top, p]) / std[j]), axis=1)
                for k in ks:
                    out[g, k][p, te] = cs[:, min(k, kmax) - 1]
    return out, y_eval


def _evaluate(preds, y_eval, pairs, n_layers):
    """Accuracy with bootstrap interval and permutation null per layer and k, plus the maximum over layers."""
    res, acc = {}, {}
    for (g, k), pred in preds.items():
        c, n = pair_correct(pred, y_eval, pairs)
        a = c.sum(1) / n.sum(1)
        acc[g, k] = a
        res.setdefault(f"L{g}" if g < n_layers else "all", {})[f"k{k}" if k else "dir"] = {
            "acc": float(a[0]), "ci": bootstrap_ci(c[0], n[0]), "null_mean": float(a[1:].mean()),
            "null_p95": float(np.percentile(a[1:], 95))}
    for k in sorted({k for _, k in acc}):
        m = np.stack([acc[g, k] for g in range(n_layers)])
        res.setdefault("max_layers", {})[f"k{k}" if k else "dir"] = {
            "acc": float(m[:, 0].max()), "layer": int(m[:, 0].argmax()), "null_mean": float(m.max(0)[1:].mean()),
            "null_p95": float(np.percentile(m.max(0)[1:], 95))}
    return res


def analyse(X, R, y, review, product, n_tok, logprob, width_x, width_r, ks=KS, nperm=50, folds=5, seed=0):
    """Full analysis on kept rows only (see keep_rows). X (N, L*width_x) and R (N, L*width_r) float32 are centred
    IN PLACE. y: mean judge scores. Returns a JSON-able dict."""
    pairs = make_pairs(review)
    centre(X, review), centre(R, review)
    yc = centre(np.asarray(y, np.float64).copy(), review)
    Z = np.stack([centre(np.asarray(n_tok, np.float64).copy(), review),
                  centre(np.asarray(logprob, np.float64).copy(), review)], 1)
    Y = permute_within(yc, review, nperm, seed)
    fold = group_folds(product, folds, seed)
    res = {"n_replies": len(yc), "n_reviews": len(pairs[2]), "n_pairs": int(len(pairs[0])), "ks": list(ks),
           "nperm": nperm, "baselines": {}}
    for name, v in (("n_tok", n_tok), ("-n_tok", -np.asarray(n_tok, float)), ("logprob", logprob)):
        c, n = pair_correct(np.asarray(v, float)[None], yc[None], pairs)
        res["baselines"][name] = [float(c.sum() / n.sum()), *bootstrap_ci(c[0], n[0])]
    for mode, cov in (("raw", Z[:, :0]), ("confound_adjusted", Z)):
        for kind, M, w in (("neurons", X, width_x), ("resid", R, width_r)):
            preds, y_eval = cv_predict(M, Y, cov, fold, w, ks, kind)
            res.setdefault(mode, {})[kind] = _evaluate(preds, y_eval, pairs, M.shape[1] // w)
    return res


def top_neurons(X, y, width, k=200):
    """Top k neurons by |Pearson r| with the score over all rows; X centred within review, (N, L*width); y centred."""
    yc = np.asarray(y, np.float64)
    sxy = (X.T @ yc.astype(np.float32)).astype(np.float64)
    sxx = np.einsum("ij,ij->j", X, X, dtype=np.float64)
    r = np.where(sxx > 1e-10, sxy / np.sqrt(np.maximum(sxx, 1e-10) * (yc ** 2).sum()), 0)
    top = np.argsort(-np.abs(r), kind="stable")[:k]
    return [{"layer": int(j // width), "index": int(j % width), "r": float(r[j])} for j in top]
