"""Plot helpers for the EDA notebook. Each function takes a flow frame and returns a Figure
(and a table when numbers are worth reading). Large frames are sampled inside, with a fixed seed,
so notebooks stay responsive on millions of rows. Matplotlib only; no seaborn dependency.

Every plot answers one question that changes a decision later (see the notebook's reading guides).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import Preprocessor, feature_groups, signed_log1p

FAMILY_ORDER = ["BENIGN", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Botnet", "Infiltration",
                "Heartbleed", "OtherAttack"]
# Okabe-Ito colour-blind-safe palette, fixed per family so colours never change between figures.
FAMILY_COLOR = {"BENIGN": "#9AA0A6", "DoS": "#D55E00", "DDoS": "#E69F00", "PortScan": "#0072B2",
                "BruteForce": "#CC79A7", "WebAttack": "#009E73", "Botnet": "#56B4E9", "Infiltration": "#F0E442",
                "Heartbleed": "#000000", "OtherAttack": "#7F3C8D"}

_DEFAULT = object()


def published_windows(dataset_id: str = "cic_ids2017") -> dict[str, list[tuple[float, float]]]:
    """Published attack windows by family (hours, 24-hour clock) from the ONE schedule file
    configs/datasets/<id>_schedule.json, mapped to families with the dataset profile's own label rules.
    Plausibility reference only: the source states no time zone and mixes AM/PM notation."""
    from .datasets import load_dataset_config
    from .datasets.schedule import load_schedule, windows_by_family
    cfg = load_dataset_config(dataset_id)
    return windows_by_family(load_schedule(dataset_id), cfg["labels"]["families"])


def _plt():
    import matplotlib
    import matplotlib.pyplot as plt
    return plt, matplotlib


def _families(series: pd.Series) -> list[str]:
    present = list(pd.unique(series))
    return [f for f in FAMILY_ORDER if f in present] + sorted(f for f in present if f not in FAMILY_ORDER)


def _color(fam: str) -> str:
    return FAMILY_COLOR.get(fam, "#444444")


def _sample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n, random_state=seed)


def _stratified(df: pd.DataFrame, per_family: int, seed: int = 42) -> pd.DataFrame:
    parts = [g.sample(min(len(g), per_family), random_state=seed) for _, g in df.groupby("family", observed=True)]
    return pd.concat(parts) if parts else df


# ------------------------------------------------------------------------------ class balance
def class_balance(flows: pd.DataFrame, benign: str = "BENIGN"):
    """Left: every family on a log axis. Right: attack families only, as a share of ATTACK flows."""
    plt, _ = _plt()
    counts = flows["family"].value_counts()
    order = _families(counts.index)[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.15, 1]})
    vals = counts.reindex(order)
    a.barh(order, vals.values, color=[_color(f) for f in order])
    a.set_xscale("log")
    for i, (_f, v) in enumerate(vals.items()):
        a.text(v * 1.08, i, f"{v:,}  ({v / counts.sum():.2%})", va="center", fontsize=9)
    a.set(title="All flows (log scale)", xlabel="flows")
    a.set_xlim(right=vals.max() * 12)
    atk = counts.drop(labels=[benign], errors="ignore")
    atk = atk.reindex([f for f in _families(atk.index)][::-1])
    b.barh(atk.index, atk.values / max(atk.sum(), 1) * 100, color=[_color(f) for f in atk.index])
    b.set(title="Attack flows only: share of attacks", xlabel="% of attack flows")
    fig.suptitle("Class balance: the benign majority hides how unequal the attack families are", y=1.02)
    fig.tight_layout()
    table = pd.DataFrame({"flows": counts, "percent": (counts / counts.sum() * 100).round(4)}).loc[_families(counts.index)]
    return fig, table


# ------------------------------------------------------------------------------ time
def episode_table(flows: pd.DataFrame, benign: str = "BENIGN") -> pd.DataFrame:
    g = flows.loc[flows["family"] != benign].groupby(["family", "episode"], observed=True)["timestamp"]
    t = g.agg(start="min", end="max", flows="size").reset_index()
    t["minutes"] = ((t["end"] - t["start"]).dt.total_seconds() / 60).round(1)
    return t.sort_values("start").reset_index(drop=True)


def timeline(flows: pd.DataFrame, benign: str = "BENIGN"):
    """Top: hourly flow rate. Bottom: one lane per attack family, one bar per episode."""
    plt, _ = _plt()
    ep = episode_table(flows, benign)
    fams = _families(ep["family"])[::-1] if len(ep) else []
    fig, (a, b) = plt.subplots(2, 1, figsize=(14, 7), sharex=True, gridspec_kw={"height_ratios": [1, 1.3]})
    hourly = flows.set_index("timestamp").groupby("family", observed=True).resample("1h").size().unstack(0).fillna(0)
    hourly = hourly.where(hourly > 0)                      # no traffic = no point (a log axis cannot show zero)
    for f in _families(hourly.columns):
        a.plot(hourly.index, hourly[f], color=_color(f), label=f, lw=1.2, marker="o", ms=3)
    a.set(yscale="log", ylabel="flows / hour", title="Hourly flow rate by family (log scale)")
    a.legend(ncol=5, fontsize=8, frameon=False)
    for i, f in enumerate(fams):
        for _, r in ep[ep["family"] == f].iterrows():
            b.barh(i, max((r["end"] - r["start"]).total_seconds() / 86400, 0.02), left=r["start"], height=0.6,
                   color=_color(f))
    b.set_yticks(range(len(fams)), fams)
    b.set(title="Attack episodes (a family needs >= 2 independent episodes to be held out)", xlabel="time")
    fig.tight_layout()
    return fig, ep


def hour_of_day(flows: pd.DataFrame, schedule: dict | None = _DEFAULT, benign: str = "BENIGN"):
    """Clock sanity check. Bars: share of each family's flows by hour. Shaded: published attack window.

    Plausibility only: the source names no time zone and mixes AM/PM notation, so agreement is not proof that
    timestamps were parsed correctly. Read it as: do the observed hours sit on the shaded hours? A constant shift = time zone.
    Afternoon families sitting 12 hours EARLY (e.g. DDoS at 3-4 instead of 15-16) = 12-hour clock without AM/PM.
    """
    plt, _ = _plt()
    if schedule is _DEFAULT:
        schedule = published_windows()
    atk = flows.loc[flows["family"] != benign]
    fams = _families(atk["family"])
    n = max(len(fams), 1)
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 2.4 * rows), squeeze=False, sharex=True)
    hours = atk["timestamp"].dt.hour + atk["timestamp"].dt.minute / 60
    for ax, f in zip(axes.ravel(), fams):
        h = hours[atk["family"] == f]
        ax.hist(h, bins=np.arange(0, 24.5, 0.5), color=_color(f), weights=np.full(len(h), 100 / max(len(h), 1)))
        for lo, hi in (schedule or {}).get(f, []):
            ax.axvspan(lo, hi, color="black", alpha=0.12, lw=0)
        ax.set_title(f, loc="left", fontsize=10)
        ax.set_ylabel("% flows")
    for ax in axes.ravel()[len(fams):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 3))
        ax.set_xlabel("hour of day (as stored in the file)")
    fig.suptitle("Clock sanity check" + (" (grey = published window, plausibility only)" if schedule else " (no schedule overlay)"), y=1.0)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------ quality
def missing_inf(flows: pd.DataFrame, feats: list[str], raw_inf: dict | None = None, top: int = 15):
    """NaN share per feature after cleaning. (Infinities were converted to NaN by the loader.)"""
    plt, _ = _plt()
    miss = flows[feats].isna().mean().mul(100).sort_values(ascending=False)
    t = miss.head(top)
    fig, ax = plt.subplots(figsize=(9, 0.32 * max(len(t), 3) + 1.2))
    ax.barh(t.index[::-1], t.values[::-1], color="#0072B2")
    ax.set(title=f"Features with the most missing / non-finite values (top {len(t)} of {len(feats)})", xlabel="% of flows")
    fig.tight_layout()
    return fig, miss.rename("missing_percent").to_frame()


def duplicates_by_family(flows: pd.DataFrame):
    plt, _ = _plt()
    d = flows.groupby("family", observed=True)["is_duplicate"].agg(["mean", "sum", "size"])
    d["mean"] *= 100
    d = d.loc[_families(d.index)]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(d.index, d["mean"], color=[_color(f) for f in d.index])
    ax.set(title="Exact duplicate flows by family", ylabel="% of the family's flows")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return fig, d.rename(columns={"mean": "duplicate_percent", "sum": "duplicates", "size": "flows"})


def attacker_sources(flows: pd.DataFrame, key: str = "src_ip", benign: str = "BENIGN"):
    """How concentrated are attackers? Labels in CIC-IDS2017 are defined by (source IP, time), so a handful of
    attacker IPs means incident-level recall is optimistic: a detector can win by learning 'this is the attacker host'."""
    plt, _ = _plt()
    atk = flows.loc[flows["family"] != benign]
    g = atk.groupby("family", observed=True)[key]
    t = pd.DataFrame({"distinct_sources": g.nunique(), "flows": g.size(),
                      "top_source_share": g.agg(lambda s: s.value_counts(normalize=True).iloc[0])})
    t = t.loc[_families(t.index)]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(t.index, t["distinct_sources"], color=[_color(f) for f in t.index])
    for i, v in enumerate(t["distinct_sources"]):
        ax.text(i, v, str(int(v)), ha="center", va="bottom")
    ax.set(title=f"Distinct {key} per attack family (few sources = optimistic incident recall)", ylabel="distinct sources")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return fig, t


# ------------------------------------------------------------------------------ features
def _signed_log_frame(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    x = df[feats].to_numpy(dtype="float64", na_value=np.nan)
    x = np.where(np.isfinite(x), x, np.nan)
    return pd.DataFrame(signed_log1p(x), columns=feats, index=df.index)


LOW_N = 30   # a class with fewer finite values than this is still used, but flagged


def family_sample_table(flows: pd.DataFrame, min_n: int = LOW_N) -> pd.DataFrame:
    """Row count per family, including benign and every rare family. Nothing is hidden or dropped."""
    vc = flows["family"].value_counts()
    t = vc.rename("flows").to_frame()
    t["share_percent"] = (100 * t["flows"] / max(len(flows), 1)).round(4)
    t["low_n"] = t["flows"] < min_n
    order = _families(pd.Series(t.index))
    return t.loc[order]


def _class_moments(values: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    """Exact per-class count, mean and population variance of the finite values.

    Values are first shifted by the smallest finite value, so the class means are means of (x - min). That makes the
    result translation-equivariant by construction (adding c to every value changes nothing) and makes a constant
    feature exactly zero everywhere, without any tolerance. eta-squared only uses differences of class means and
    within-class variances, which a common shift leaves unchanged.
    """
    ok = np.isfinite(values)
    if not ok.any():
        return pd.DataFrame({"n": [], "mean": [], "var": []})
    v = values[ok]
    g = pd.Series(v - v.min()).groupby(groups[ok], observed=True)
    out = pd.DataFrame({"n": g.size(), "mean": g.mean(), "var": g.var(ddof=0)})
    return out[out["n"] > 0]


def separation_stats(m: pd.DataFrame) -> tuple[float, float]:
    """(eta2_natural, eta2_balanced) from per-class moments n_k, mean_k, var_k (population variance).

    Natural, class weights w_k = n_k / N (the observed distribution):
        eta2_natural = sum_k n_k (m_k - m)^2 / sum_k [ n_k (m_k - m)^2 + n_k v_k ],   m = sum_k w_k m_k.
    Balanced, EQUAL class weights w_k = 1 / K over all K classes with finite values (benign counts as one class):
        B = (1/K) sum_k (m_k - mbar)^2,  W = (1/K) sum_k v_k,  mbar = (1/K) sum_k m_k,
        eta2_balanced = B / (B + W).
    This is the variance decomposition (law of total variance) of the mixture in which every class is equally
    likely, so B, W >= 0 gives 0 <= eta2_balanced <= 1.

    Both statistics depend only on differences of class means and on within-class variances, so they are invariant to
    adding a constant to every value and to multiplying every value by a nonzero constant. There is no tolerance:
    when both variance components are exactly zero (a constant feature, which `_class_moments` makes exactly zero)
    the result is defined as 0. A class with one value contributes v_k = 0 but still counts as a class (low_n flags).
    """
    if len(m) == 0:
        return 0.0, 0.0
    n, mu, var = m["n"].to_numpy(float), m["mean"].to_numpy(float), m["var"].to_numpy(float)
    grand = (n * mu).sum() / n.sum()
    ssb, ssw = (n * (mu - grand) ** 2).sum(), (n * var).sum()
    nat = 0.0 if (ssb + ssw) <= 0.0 else float(np.clip(ssb / (ssb + ssw), 0.0, 1.0))
    b = ((mu - mu.mean()) ** 2).mean()
    w = var.mean()
    bal = 0.0 if (b + w) <= 0.0 else float(np.clip(b / (b + w), 0.0, 1.0))
    return nat, bal


def rank_features_by_separation(flows: pd.DataFrame, feats: list[str], min_n: int = LOW_N) -> pd.DataFrame:
    """Per-feature separation of the families on signed-log values, computed EXACTLY on every row (no sampling).

    eta2_natural   conventional eta-squared under the observed class mix; a rare family barely moves it.
    eta2_balanced  eta-squared under EQUAL class weights (definition in separation_stats); it exposes features that
                   separate a rare family. It is a diagnostic ranking, not proof of generalisation or predictive power.
    min_class_n    smallest per-family count of finite values for that feature over ALL families (0 if one has none).
    low_n_families families with 1..min_n-1 finite values: used, but their variance estimate is unreliable.
    no_finite_families families with NO finite value for that feature: they cannot enter the weights and are listed.
    The statistic is invariant to scale and to a common shift of the transformed values; the signed-log transform itself is neither.
    """
    fam = flows["family"].to_numpy()
    all_fams = list(pd.unique(fam))
    rows = []
    for f in feats:
        z = _signed_log_frame(flows, [f])[f].to_numpy()
        m = _class_moments(z, fam)
        nat, bal = separation_stats(m)
        counts = {k: int(m.loc[k, "n"]) if k in m.index else 0 for k in all_fams}
        low = sorted(str(k) for k, c in counts.items() if 0 < c < min_n)
        none = sorted(str(k) for k, c in counts.items() if c == 0)
        rows.append((f, nat, bal, len(m), len(all_fams), min(counts.values()) if counts else 0, ", ".join(low), ", ".join(none)))
    out = pd.DataFrame(rows, columns=["feature", "eta2_natural", "eta2_balanced", "n_classes_used", "n_families",
                                      "min_class_n", "low_n_families", "no_finite_families"])
    out["rank_natural"] = out["eta2_natural"].rank(ascending=False, method="min").astype(int)
    out["rank_balanced"] = out["eta2_balanced"].rank(ascending=False, method="min").astype(int)
    return out.sort_values(["eta2_balanced", "eta2_natural"], ascending=False).reset_index(drop=True)


def feature_by_family(flows: pd.DataFrame, features: list[str], per_family: int = 1500):
    """Box plots on a signed-log axis, one panel per feature, one box per family."""
    plt, _ = _plt()
    s = _stratified(flows, per_family)
    fams = _families(s["family"])
    n = len(features)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.6 * rows), squeeze=False)
    z = _signed_log_frame(s, features)
    for ax, f in zip(axes.ravel(), features):
        data = [z.loc[s["family"] == fam, f].dropna().to_numpy() for fam in fams]
        bp = ax.boxplot(data, vert=False, patch_artist=True, showfliers=False, widths=0.65)
        for patch, fam in zip(bp["boxes"], fams):
            patch.set_facecolor(_color(fam))
            patch.set_alpha(0.85)
        ax.set_yticks(range(1, len(fams) + 1), fams, fontsize=8)
        ax.set_title(f, fontsize=10)
        ax.set_xlabel("signed log1p(value)")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def correlation(flows: pd.DataFrame, feats: list[str], per_family: int = 5_000, threshold: float = 0.95):
    """Pearson correlation on signed-log values of a PER-FAMILY-CAPPED sample (every family keeps up to `per_family`
    rows, rare ones all of them), ordered by hierarchical clustering so blocks of redundant features sit together.
    It describes redundancy in this class-capped mixture, not in the natural traffic mix, and it is separate from
    the exact eta-squared ranking. Returns the figure, the most correlated pairs and the constant columns dropped."""
    plt, _ = _plt()
    from scipy.cluster.hierarchy import leaves_list, linkage
    z = _signed_log_frame(_stratified(flows, per_family), feats)
    keep = [c for c in feats if z[c].nunique(dropna=True) > 1]
    c = z[keep].corr().fillna(0.0)
    order = leaves_list(linkage(1 - np.abs(c.to_numpy()), "average", optimal_ordering=False)) if len(keep) > 2 else range(len(keep))
    cols = [keep[i] for i in order]
    c = c.loc[cols, cols]
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(c.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.035, label="Pearson r (signed-log values)")
    ax.set_title(f"Feature correlation, clustered ({len(cols)} non-constant features; red/blue blocks = redundancy)")
    fig.tight_layout()
    u = c.where(np.triu(np.ones(c.shape, dtype=bool), 1)).stack()
    pairs = u[u.abs() >= threshold].rename("r").reset_index()
    pairs.columns = ["feature_a", "feature_b", "r"]
    pairs = pairs.reindex(pairs["r"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return fig, pairs, [f for f in feats if f not in keep]


def pca_scatter(flows: pd.DataFrame, feats: list[str], per_family: int = 1200):
    """2-D PCA of a stratified sample after the same preprocessing the linear models use. If families overlap
    here it does NOT mean they are inseparable (two components keep little variance), but clear islands are
    a good sign a simple model will already do well."""
    plt, _ = _plt()
    from sklearn.decomposition import PCA
    s = _stratified(flows, per_family)
    pre = Preprocessor(feats, "linear").fit(s)
    X = pre.transform(s)
    p = PCA(2, random_state=0).fit(X)
    Z = p.transform(X)
    fig, ax = plt.subplots(figsize=(9.5, 7))
    for fam in _families(s["family"])[::-1]:
        m = (s["family"] == fam).to_numpy()
        ax.scatter(Z[m, 0], Z[m, 1], s=10, alpha=0.55, color=_color(fam), label=fam, linewidths=0)
    ax.legend(markerscale=2.5, fontsize=8, frameon=False)
    ev = p.explained_variance_ratio_
    ax.set(xlabel=f"PC1 ({ev[0]:.0%} of variance)", ylabel=f"PC2 ({ev[1]:.0%})",
           title=f"PCA of a stratified sample ({ev.sum():.0%} of variance shown)")
    fig.tight_layout()
    return fig, float(ev.sum())


def group_map(feats: list[str]) -> pd.DataFrame:
    g = feature_groups(feats)
    return pd.DataFrame({"group": list(g), "features": [len(v) for v in g.values()],
                         "examples": [", ".join(v[:4]) for v in g.values()]})


# ------------------------------------------------------------------------------ narrative
def findings(flows: pd.DataFrame, feats: list[str], cfg: dict, pairs: pd.DataFrame | None = None) -> list[str]:
    """Plain-language facts computed from the data, so the written interpretation cannot drift from it."""
    b = cfg["labels"]["benign_label"]
    out = []
    vc = flows["family"].value_counts()
    atk = vc.drop(labels=[b], errors="ignore")
    out.append(f"{len(flows):,} flows, {len(feats)} model features; benign is {vc.get(b, 0) / len(flows):.1%} of flows.")
    if len(atk) >= 2:
        out.append(f"Attack imbalance: {atk.index[0]} has {atk.iloc[0]:,} flows, {atk.index[-1]} only {atk.iloc[-1]:,} "
                   f"({atk.iloc[0] / max(atk.iloc[-1], 1):,.0f}x).")
    ep = flows.loc[flows["family"] != b].groupby("family", observed=True)["episode"].nunique()
    few = ep[ep < cfg["splits"]["min_episodes_for_holdout"]]
    if len(few):
        out.append(f"Too few independent episodes to hold out as an unseen family: {', '.join(few.index)} "
                   f"(< {cfg['splits']['min_episodes_for_holdout']}).")
    src = flows.loc[flows["family"] != b, cfg["incidents"]["key"]].nunique()
    out.append(f"Only {src} distinct attacker {cfg['incidents']['key']} values: incident-level recall is optimistic; "
               "false alerts per benign hour is the credible incident metric.")
    out.append(f"Exact duplicates: {int(flows['is_duplicate'].sum()):,} ({flows['is_duplicate'].mean():.2%}); "
               "they are flagged, excluded from training and evaluation, and kept for incident flow counts.")
    if pairs is not None and len(pairs):
        out.append(f"{len(pairs)} feature pairs have |r| >= 0.95; expect unstable linear coefficients and split SHAP credit.")
    days = flows.groupby(flows["timestamp"].dt.date)["family"].apply(lambda s: (s != b).any())
    benign_days = [str(d) for d, has in days.items() if not has]
    out.append(f"Benign-only days (the false-alert yardstick): {', '.join(benign_days) if benign_days else 'none'}.")
    return out
