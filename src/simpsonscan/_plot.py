"""Plots for findings (matplotlib is imported lazily)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from ._scan import Finding

_A, _B, _MUTED = "#2563eb", "#e8590c", "#868e96"


def _clean(ax: Any) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def plot_finding(f: Finding, ax: Any = None) -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("plotting needs matplotlib: pip install matplotlib") from exc
    if f.kind == "rate":
        return _plot_rate(f, plt)
    return _plot_trend(f, plt, ax)


def _plot_rate(f: Finding, plt: Any) -> Any:
    t = f.table
    a, b = f.level_a, f.level_b
    ra, rb = t[f"{f.target}_{a}"].to_numpy(), t[f"{f.target}_{b}"].to_numpy()
    na, nb = t[f"n_{a}"].to_numpy(), t[f"n_{b}"].to_numpy()
    overall_a, overall_b = (ra * na).sum() / na.sum(), (rb * nb).sum() / nb.sum()
    scale = 100 if f.binary_target else 1
    unit = "%" if f.binary_target else ""

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9, 3.6), gridspec_kw={"width_ratios": [1, max(2, len(t) * 0.6)]}
    )
    ax1.bar([str(a), str(b)], [overall_a * scale, overall_b * scale], color=[_A, _B], width=0.6)
    ax1.set_title("Overall", fontsize=11)
    ax1.set_ylabel(f"{f.target}{' (%)' if unit else ''}")
    x = np.arange(len(t))
    ax2.bar(x - 0.2, ra * scale, 0.4, color=_A, label=str(a))
    ax2.bar(x + 0.2, rb * scale, 0.4, color=_B, label=str(b))
    ax2.set_xticks(x, [str(g) for g in t["group"]])
    ax2.set_title(f"Within each {f.conditioner}", fontsize=11)
    ax2.legend(frameon=False)
    ymax = max(ra.max(), rb.max(), overall_a, overall_b) * scale * 1.12
    for ax in (ax1, ax2):
        _clean(ax)
        ax.set_ylim(0, ymax if ymax > 0 else None)
    fig.suptitle(
        f"{a} looks higher overall, but {b} is higher in "
        f"{f.strata_reversed} of {f.strata_total} {f.conditioner} groups",
        fontsize=11.5,
    )
    fig.tight_layout()
    return fig


def _plot_trend(f: Finding, plt: Any, ax: Any) -> Any:
    df = f._data
    if df is None:
        raise ValueError("this finding has no data attached; re-run scan().")
    z = f.conditioner
    zcol = z
    if z not in df.columns and str(z).endswith(" (binned)"):
        import pandas as pd

        src = str(z)[: -len(" (binned)")]
        zvals = pd.qcut(df[src], f.strata_total, duplicates="drop")
    else:
        zvals = df[zcol]
    fig = ax.figure if ax is not None else plt.subplots(figsize=(6.5, 4.2))[1].figure
    ax = ax if ax is not None else fig.axes[0]
    x, y = df[f.predictor].to_numpy(float), df[f.target].to_numpy(float)
    groups = [g for g in f.table["group"]]
    cmap = plt.get_cmap("viridis")
    for i, g in enumerate(groups):
        m = (zvals == g).to_numpy() & np.isfinite(x) & np.isfinite(y)
        if m.sum() < 2:
            continue
        c = cmap(i / max(1, len(groups) - 1))
        ax.scatter(x[m], y[m], s=10, alpha=0.45, color=c, label=str(g))
        k, b0 = np.polyfit(x[m], y[m], 1)
        xs = np.linspace(x[m].min(), x[m].max(), 2)
        ax.plot(xs, k * xs + b0, color=c, lw=2)
    m = np.isfinite(x) & np.isfinite(y)
    k, b0 = np.polyfit(x[m], y[m], 1)
    xs = np.linspace(x[m].min(), x[m].max(), 2)
    ax.plot(xs, k * xs + b0, color="black", lw=2.5, ls="--", label="all data")
    ax.set_xlabel(str(f.predictor))
    ax.set_ylabel(str(f.target))
    ax.legend(title=str(z), frameon=False, fontsize=8, title_fontsize=9)
    ax.set_title(f"Overall r = {f.overall:+.2f}, but within {z} r = {f.adjusted:+.2f}", fontsize=11)
    _clean(ax)
    fig.tight_layout()
    return fig
