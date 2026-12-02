"""Find Simpson's paradoxes in a pandas DataFrame."""

from __future__ import annotations

import html
import itertools
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from pandas.api import types as pdt

Kind = Literal["rate", "trend"]


# ======================================================================= model
@dataclass(frozen=True)
class Finding:
    """One Simpson's paradox: an effect that reverses once you condition on a third variable.

    ``kind == "rate"``: a categorical ``predictor``. The mean of ``target``
    (a rate, when the target is binary) is higher for ``level_a`` than for
    ``level_b`` overall, but lower after adjusting for ``conditioner``.

    ``kind == "trend"``: a numeric ``predictor``. The overall correlation with
    ``target`` has the opposite sign to the correlation within the
    ``conditioner`` groups.
    """

    kind: Kind
    target: Hashable
    predictor: Hashable
    conditioner: Hashable
    overall: float
    adjusted: float
    strata_reversed: int
    strata_total: int
    strength: float
    z: float
    explanation: str
    table: pd.DataFrame = field(repr=False)
    level_a: Any = None
    level_b: Any = None
    binary_target: bool = False
    _data: pd.DataFrame | None = field(default=None, repr=False, compare=False)
    _weights: Hashable | None = field(default=None, repr=False, compare=False)

    # ------------------------------------------------------------ text
    def _fmt(self, v: float, signed: bool = False) -> str:
        if self.kind == "trend":
            return f"{v:+.2f}" if signed else f"{v:.2f}"
        if self.binary_target:
            return f"{v * 100:+.1f} pp" if signed else f"{v:.1%}"
        return f"{v:+.3g}" if signed else f"{v:.3g}"

    def headline(self) -> str:
        if self.kind == "rate":
            return (f"{self.predictor!r} -> {self.target!r} reverses within {self.conditioner!r}: "
                    f"{self.level_a!r} vs {self.level_b!r}")
        return f"{self.predictor!r} -> {self.target!r} trend reverses within {self.conditioner!r}"

    def describe(self) -> str:
        """Multi-line plain-English description."""
        if self.kind == "rate":
            what = "rate" if self.binary_target else f"mean {self.target}"
            lines = [
                self.headline(),
                f"  overall:  {self.level_a!r} has the higher {what} by {self._fmt(self.overall, True)}",
                f"  adjusted for {self.conditioner!r}: {self.level_b!r} is higher by "
                f"{self._fmt(-self.adjusted, True)} "
                f"({self.strata_reversed} of {self.strata_total} groups favour {self.level_b!r})",
            ]
        else:
            lines = [
                self.headline(),
                f"  overall correlation:      r = {self._fmt(self.overall, True)}",
                f"  within {self.conditioner!r} groups: r = {self._fmt(self.adjusted, True)} "
                f"({self.strata_reversed} of {self.strata_total} groups go the other way)",
            ]
        lines.append(f"  why: {self.explanation}")
        lines.append(f"  evidence: both effects are at least {self.z:.1f} standard errors from zero")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.describe()

    # ------------------------------------------------------------ plot
    def plot(self, ax: Any = None) -> Any:
        """Draw the paradox (needs matplotlib). Returns the matplotlib Figure."""
        from ._plot import plot_finding

        return plot_finding(self, ax=ax)


@dataclass(frozen=True)
class ScanReport:
    """Result of :func:`scan`. Iterate over it to get :class:`Finding` objects."""

    findings: list[Finding]
    target: Hashable
    rows: int
    pairs_checked: int

    def __iter__(self):
        return iter(self.findings)

    def __len__(self) -> int:
        return len(self.findings)

    def __getitem__(self, i: int) -> Finding:
        return self.findings[i]

    @property
    def found(self) -> bool:
        return bool(self.findings)

    def to_frame(self) -> pd.DataFrame:
        """One row per finding, strongest first."""
        cols = ["kind", "predictor", "conditioner", "level_a", "level_b", "overall",
                "adjusted", "strata_reversed", "strata_total", "strength", "explanation"]
        return pd.DataFrame([{c: getattr(f, c) for c in cols} for f in self.findings], columns=cols)

    def summary(self) -> str:
        head = (f"SimpsonScan  target={self.target!r}  rows={self.rows:,}  "
                f"combinations checked={self.pairs_checked:,}")
        lines = [head, "-" * 60]
        if not self.findings:
            lines.append("No Simpson's paradox found.")
        for i, f in enumerate(self.findings, 1):
            lines.append(f"[{i}] " + f.describe().replace("\n", "\n    "))
            lines.append("")
        return "\n".join(lines).rstrip()

    __str__ = summary

    def __repr__(self) -> str:
        return self.summary()

    def _repr_html_(self) -> str:
        if not self.findings:
            return "<p><b>SimpsonScan</b>: no Simpson's paradox found.</p>"
        items = "".join(
            f"<li><pre style='white-space:pre-wrap'>{html.escape(f.describe())}</pre></li>"
            for f in self.findings
        )
        return (f"<div><p><b>SimpsonScan</b> target=<code>{html.escape(repr(self.target))}</code>"
                f" &middot; {len(self.findings)} paradox(es)</p><ol>{items}</ol></div>")


# ==================================================================== helpers
def _wmean(v: np.ndarray, w: np.ndarray) -> float:
    s = w.sum()
    return float((v * w).sum() / s) if s > 0 else float("nan")


def _wcorr(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    mx, my = _wmean(x, w), _wmean(y, w)
    dx, dy = x - mx, y - my
    vx, vy = (w * dx * dx).sum(), (w * dy * dy).sum()
    if vx <= 0 or vy <= 0:
        return float("nan")
    return float((w * dx * dy).sum() / np.sqrt(vx * vy))


def _is_binary(s: pd.Series) -> bool:
    if pdt.is_bool_dtype(s):
        return True
    if pdt.is_numeric_dtype(s):
        vals = pd.unique(s.dropna())
        return len(vals) <= 2 and set(np.asarray(vals, float)) <= {0.0, 1.0}
    return False


def _as_target(s: pd.Series) -> pd.Series:
    if pdt.is_bool_dtype(s):
        return s.astype(float)
    if pdt.is_numeric_dtype(s):
        return s.astype(float)
    vals = pd.unique(s.dropna())
    if len(vals) == 2:
        raise ValueError(
            f"target column {s.name!r} has two text values {list(vals)!r}; convert it to "
            f"True/False first, e.g. df[{s.name!r}] == {vals[0]!r}."
        )
    raise ValueError(f"target column {s.name!r} must be numeric or boolean.")


def _is_categorical(s: pd.Series, max_levels: int) -> bool:
    if isinstance(s.dtype, pd.CategoricalDtype) or pdt.is_bool_dtype(s) or pdt.is_object_dtype(s) \
            or pdt.is_string_dtype(s):
        return 2 <= s.nunique(dropna=True) <= max_levels
    if pdt.is_numeric_dtype(s):
        return 2 <= s.nunique(dropna=True) <= max_levels
    return False


def _is_continuous(s: pd.Series, max_levels: int) -> bool:
    return (pdt.is_numeric_dtype(s) and not pdt.is_bool_dtype(s)
            and s.nunique(dropna=True) > max_levels)


def _label(v: Any) -> str:
    return repr(v)


# ================================================================= rate check
def _rate_findings(
    d: pd.DataFrame, target: Hashable, x: Hashable, z: Hashable, w: str,
    *, min_group: float, min_effect: float, sd: float, binary: bool,
    weights_col: Hashable | None, min_z: float,
) -> list[Finding]:
    cell = d.groupby([x, z], observed=True, sort=False).agg(
        w=(w, "sum"), wy=("__wy", "sum"), wy2=("__wy2", "sum")
    )
    cell = cell[cell["w"] > 0]
    cell["rate"] = cell["wy"] / cell["w"]
    cell["var"] = (cell["wy2"] / cell["w"] - cell["rate"] ** 2).clip(lower=0)
    zsum = d.groupby(z, observed=True, sort=False)[["__wy", w]].sum()
    zbase = zsum["__wy"] / zsum[w]  # target level of each group, all levels pooled
    levels = list(cell.index.get_level_values(0).unique())
    out: list[Finding] = []
    for a, b in itertools.combinations(levels, 2):
        # xs() rather than .loc: .loc[True] would be read as a boolean mask
        ca, cb = cell.xs(a, level=0), cell.xs(b, level=0)
        common = ca.index.intersection(cb.index)
        common = [s for s in common if ca.at[s, "w"] >= min_group and cb.at[s, "w"] >= min_group]
        if len(common) < 2:
            continue
        ca, cb = ca.reindex(common), cb.reindex(common)  # by label, safe for bool keys
        overall = ca["wy"].sum() / ca["w"].sum() - cb["wy"].sum() / cb["w"].sum()
        diffs = ca["rate"] - cb["rate"]
        sw = ca["w"] + cb["w"]
        adjusted = float((diffs * sw).sum() / sw.sum())
        if np.sign(overall) == np.sign(adjusted) or overall == 0 or adjusted == 0:
            continue
        if abs(overall) / sd < min_effect or abs(adjusted) / sd < min_effect:
            continue
        # standard errors (weights are treated as frequency counts)
        na, nb = ca["w"].sum(), cb["w"].sum()
        va = ((ca["wy2"].sum() / na) - (ca["wy"].sum() / na) ** 2)
        vb = ((cb["wy2"].sum() / nb) - (cb["wy"].sum() / nb) ** 2)
        se_overall = float(np.sqrt(max(va, 0) / na + max(vb, 0) / nb))
        share = sw / sw.sum()
        se_adjusted = float(np.sqrt((share ** 2 * (ca["var"] / ca["w"] + cb["var"] / cb["w"])).sum()))
        z_overall = abs(overall) / se_overall if se_overall > 0 else np.inf
        z_adjusted = abs(adjusted) / se_adjusted if se_adjusted > 0 else np.inf
        if min(z_overall, z_adjusted) < min_z:
            continue
        if overall < 0:  # orient so that level_a is favoured overall
            a, b, ca, cb = b, a, cb, ca
            overall, adjusted, diffs = -overall, -adjusted, -diffs
        reversed_n = int((diffs < 0).sum())
        table = pd.DataFrame({
            "group": list(common),
            f"n_{a}": ca["w"].to_numpy(), f"{target}_{a}": ca["rate"].to_numpy(),
            f"n_{b}": cb["w"].to_numpy(), f"{target}_{b}": cb["rate"].to_numpy(),
            "difference": diffs.to_numpy(),
        })
        # composition: where does each level sit, and how high is the target there?
        base = zbase.reindex(common)
        share_a = ca["w"] / ca["w"].sum()
        share_b = cb["w"] / cb["w"].sum()
        exp_a, exp_b = float((share_a * base).sum()), float((share_b * base).sum())
        top_b = share_b.idxmax()
        f = Finding(
            kind="rate", target=target, predictor=x, conditioner=z,
            overall=float(overall), adjusted=float(adjusted),
            strata_reversed=reversed_n, strata_total=len(common),
            strength=float(min(abs(overall), abs(adjusted)) / sd),
            z=float(min(z_overall, z_adjusted)),
            explanation="",
            table=table, level_a=a, level_b=b, binary_target=binary,
            _data=None, _weights=weights_col,
        )
        fmt = (lambda v: f"{v:.1%}") if binary else (lambda v: f"{v:.3g}")
        explanation = (
            f"{b!r} is concentrated in {z!r} groups where {target!r} is low "
            f"(their mix alone predicts {fmt(exp_b)} vs {fmt(exp_a)} for {a!r}; "
            f"{share_b[top_b]:.0%} of {b!r} is in {top_b!r})."
            if exp_b < exp_a else
            f"{a!r} and {b!r} are spread differently across {z!r} groups, and comparing them "
            f"group by group gives the opposite answer."
        )
        out.append(_replace(f, explanation=explanation))
    return out


def _replace(f: Finding, **kw: Any) -> Finding:
    from dataclasses import replace

    return replace(f, **kw)


# ================================================================ trend check
def _trend_finding(
    d: pd.DataFrame, target: Hashable, x: Hashable, z: Hashable, w: str,
    *, min_group: float, min_corr: float, weights_col: Hashable | None, min_z: float,
) -> Finding | None:
    sizes = d.groupby(z, observed=True, sort=False)[w].transform("sum")
    d = d[sizes >= min_group]
    if d[z].nunique() < 2:
        return None
    xv, yv, wv = d[x].to_numpy(float), d["__y"].to_numpy(float), d[w].to_numpy(float)
    r_all = _wcorr(xv, yv, wv)
    gx = d.groupby(z, observed=True, sort=False)
    mx = (d[x] * d[w]).groupby(d[z], observed=True).transform("sum") / gx[w].transform("sum")
    my = (d["__y"] * d[w]).groupby(d[z], observed=True).transform("sum") / gx[w].transform("sum")
    r_within = _wcorr(xv - mx.to_numpy(), yv - my.to_numpy(), wv)
    if not (np.isfinite(r_all) and np.isfinite(r_within)):
        return None
    if np.sign(r_all) == np.sign(r_within):
        return None
    if abs(r_all) < min_corr or abs(r_within) < min_corr:
        return None
    n_eff = float(wv.sum())
    k = d[z].nunique()

    def _zr(r: float, dof: float) -> float:
        return abs(r) * np.sqrt(max(dof, 1)) / np.sqrt(max(1 - r * r, 1e-12))

    z_stat = min(_zr(r_all, n_eff - 2), _zr(r_within, n_eff - k - 1))
    if z_stat < min_z:
        return None
    rows = []
    for key, g in gx:
        r = _wcorr(g[x].to_numpy(float), g["__y"].to_numpy(float), g[w].to_numpy(float))
        rows.append({"group": key, "n": float(g[w].sum()), "r": r,
                     f"mean_{x}": _wmean(g[x].to_numpy(float), g[w].to_numpy(float)),
                     f"mean_{target}": _wmean(g["__y"].to_numpy(float), g[w].to_numpy(float))})
    table = pd.DataFrame(rows)
    reversed_n = int((np.sign(table["r"]) == np.sign(r_within)).sum())
    gm = table[[f"mean_{x}", f"mean_{target}"]].to_numpy(float)
    between = _wcorr(gm[:, 0], gm[:, 1], table["n"].to_numpy(float)) if len(table) > 1 else np.nan
    explanation = (
        f"{z!r} groups with higher {x!r} also have "
        f"{'higher' if between > 0 else 'lower'} {target!r} (r = {between:+.2f} between group means), "
        f"which hides the {'negative' if r_within < 0 else 'positive'} relationship inside each group."
    )
    return Finding(
        kind="trend", target=target, predictor=x, conditioner=z,
        overall=float(r_all), adjusted=float(r_within),
        strata_reversed=reversed_n, strata_total=len(table),
        strength=float(min(abs(r_all), abs(r_within))),
        z=float(z_stat),
        explanation=explanation, table=table, _weights=weights_col,
    )


# ======================================================================= API
def scan(
    df: pd.DataFrame,
    target: Hashable,
    *,
    predictors: Sequence[Hashable] | None = None,
    conditioners: Sequence[Hashable] | None = None,
    weights: Hashable | None = None,
    max_levels: int = 12,
    bins: int | None = 4,
    min_group: float = 20,
    min_effect: float = 0.05,
    min_corr: float = 0.1,
    min_z: float = 2.0,
    top: int | None = 20,
) -> ScanReport:
    """Search a DataFrame for Simpson's paradoxes involving ``target``.

    Every predictor column is checked against every conditioner column:

    * **categorical predictor** (e.g. gender): is a group's average ``target``
      higher overall but lower once you compare within each conditioner
      group (e.g. department)?  For a binary target this is a rate.
    * **numeric predictor** (e.g. exercise hours): does the overall
      correlation with ``target`` have the opposite sign to the correlation
      within conditioner groups?

    Parameters
    ----------
    df:
        The data. Use one row per observation, or aggregated rows plus ``weights``.
    target:
        Numeric or boolean outcome column (booleans and 0/1 are treated as rates).
    predictors, conditioners:
        Columns to consider. Default: every other column. Conditioners must be
        categorical; numeric conditioners are cut into ``bins`` quantiles.
    weights:
        Optional column of row counts or weights (for aggregated tables).
    max_levels:
        Columns with at most this many distinct values are treated as categorical.
    bins:
        Quantile bins for numeric conditioners (``None`` to skip them).
    min_group:
        Ignore groups smaller than this (rows, or total weight).
    min_effect:
        For categorical predictors, both the overall and the adjusted gap must
        be at least this many standard deviations of ``target`` (0.05 is about
        2.5 percentage points for a 50% rate).
    min_corr:
        For numeric predictors, both correlations must be at least this large.
    min_z:
        Both the overall and the adjusted effect must be at least this many
        standard errors from zero, so that random noise in small groups is not
        reported as a paradox. A reversal needs both effects to be significant
        in opposite directions, which noise alone rarely produces (0 false
        alarms in 300 random-data scans in the test suite). Weights are treated
        as frequency counts.
    top:
        Keep only the strongest findings (``None`` for all).

    Returns
    -------
    ScanReport
        Findings sorted by strength, strongest first.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if target not in df.columns:
        raise KeyError(f"target column {target!r} not found.")
    if weights is not None and weights not in df.columns:
        raise KeyError(f"weights column {weights!r} not found.")

    exclude = {target, weights}
    cols = [c for c in df.columns if c not in exclude]
    preds = list(predictors) if predictors is not None else cols
    conds = list(conditioners) if conditioners is not None else cols
    for c in [*preds, *conds]:
        if c not in df.columns:
            raise KeyError(f"column {c!r} not found.")

    y = _as_target(df[target])
    binary = _is_binary(df[target])
    w = df[weights].astype(float) if weights is not None else pd.Series(1.0, index=df.index)
    if (w < 0).any():
        raise ValueError("weights must be non-negative.")
    base = pd.DataFrame({"__y": y, "__w": w})
    base["__wy"] = base["__y"] * base["__w"]
    base["__wy2"] = base["__y"] ** 2 * base["__w"]
    sd = float(np.sqrt(np.cov(y.dropna(), aweights=w[y.notna()]))) if y.notna().sum() > 1 else 0.0
    if not np.isfinite(sd) or sd == 0:
        return ScanReport([], target, len(df), 0)

    # prepare conditioners (categorical, or binned numeric)
    cond_series: dict[Hashable, pd.Series] = {}
    for c in conds:
        s = df[c]
        if _is_categorical(s, max_levels):
            cond_series[c] = s
        elif bins and _is_continuous(s, max_levels):
            try:
                cond_series[f"{c} (binned)"] = pd.qcut(s, bins, duplicates="drop")
            except ValueError:
                continue

    findings: list[Finding] = []
    checked = 0
    for x in preds:
        sx = df[x]
        cat_x = _is_categorical(sx, max_levels)
        cont_x = _is_continuous(sx, max_levels)
        if not (cat_x or cont_x):
            continue
        for zname, zs in cond_series.items():
            if zname == x or zname == f"{x} (binned)":
                continue
            d = base.copy()
            d[x] = sx
            d[zname] = zs
            d = d.dropna(subset=["__y", x, zname])
            d = d[d["__w"] > 0]
            if d.empty:
                continue
            checked += 1
            if cat_x:
                findings += _rate_findings(
                    d, target, x, zname, "__w", min_group=min_group, min_effect=min_effect,
                    sd=sd, binary=binary, weights_col=weights, min_z=min_z,
                )
            else:
                f = _trend_finding(d, target, x, zname, "__w", min_group=min_group,
                                   min_corr=min_corr, weights_col=weights, min_z=min_z)
                if f is not None:
                    findings.append(f)

    findings.sort(key=lambda f: f.strength, reverse=True)
    if top is not None:
        findings = findings[:top]
    # attach source data for plotting
    findings = [_replace(f, _data=df) for f in findings]
    return ScanReport(findings, target, len(df), checked)


def check(
    df: pd.DataFrame,
    x: Hashable,
    y: Hashable,
    by: Hashable,
    *,
    weights: Hashable | None = None,
    min_group: float = 1,
    min_effect: float = 0.0,
    min_corr: float = 0.0,
    min_z: float = 1.96,
    max_levels: int = 50,
) -> list[Finding]:
    """Check one specific question: does ``x -> y`` reverse within groups of ``by``?

    Returns the findings (an empty list means no reversal). Because you chose
    the variables yourself, effect-size thresholds are off and the usual 95%
    significance level (``min_z=1.96``) applies.
    """
    report = scan(df, y, predictors=[x], conditioners=[by], weights=weights,
                  min_group=min_group, min_effect=min_effect, min_corr=min_corr,
                  min_z=min_z, max_levels=max_levels, bins=None, top=None)
    return report.findings
