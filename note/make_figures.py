"""Figures for the note on gap times in bins of a Poisson sample.

fig_ideal.pdf : one long sample, survival of gaps, whole square and one bin
fig_window.pdf: fixed observation period T, tail ratio, whole square and bins
fig_count.pdf : ideal sample of M events (stop by count), whole square vs bin
"""
import os
import numpy as np
from scipy import special
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "legend.fontsize": 8.5,
                     "font.family": "serif", "mathtext.fontset": "cm"})
rate, K, N = 50.0, 4, 16
p = 1 / N
BLUE, ORANGE, GREY, DARK = "#257de0", "#f47230", "#9c9c9c", "#333333"
RAMP = {5: "#84b9f3", 20: "#338ced", 100: "#0e3d7e"}


def bins_of(rng, n):
    x, y = rng.uniform(0, 1, (2, n))
    return (x * K).astype(int) * K + (y * K).astype(int)


def ratio_fixed_T(k, m):
    r = (m - k - 1 + np.exp(k - m)) / (m - 1 + np.exp(-m))
    return np.where(k < m, r, 0.0)


def surv_ratio(g, ks):
    g = np.sort(g)
    obs = g.size - np.searchsorted(g, ks, side="right")
    return obs / (g.size * np.exp(-ks)), obs


def gaps(t, grp, b, sub, r_eff):
    out = []
    for sel in ([b == j for j in range(N)] if sub else [slice(None)]):
        tj, gj = t[sel], grp[sel]
        out.append(np.diff(tj)[gj[1:] == gj[:-1]] * r_eff)
    return np.concatenate(out)


# ---------- fig_ideal: one long sample (as in the first simulation) ----------
rng = np.random.default_rng(1)
T = 20000.0
n = rng.poisson(rate * T)
t = np.sort(rng.uniform(0, T, n))
b = bins_of(rng, n)
g_all = np.diff(t) * rate
g_bin = np.diff(t[b == 1 * K + 2]) * rate * p

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for a, g, title in [(ax[0], g_all, "Whole square"), (ax[1], g_bin, "One bin ($N=16$)")]:
    gs = np.sort(g)
    S = 1 - np.arange(1, gs.size + 1) / gs.size
    xx = np.linspace(0, 12, 400)
    band = 2 * np.sqrt(np.exp(-xx) * (1 - np.exp(-xx)) / gs.size)
    a.fill_between(xx, np.clip(np.exp(-xx) - band, 1e-9, None), np.exp(-xx) + band,
                   color="#cce3fd", label=r"$e^{-k}\pm2\sigma$")
    a.plot(xx, np.exp(-xx), color="#0e3d7e", lw=1)
    a.step(gs[:-1], S[:-1], where="post", color=ORANGE, lw=1.5,
           label=f"simulated ({gs.size:,} gaps)")
    a.set_yscale("log")
    a.set_ylim(1e-6, 1.5)
    a.set_xlim(0, 12)
    a.set_title(title, fontsize=10)
    a.set_xlabel(r"$k$ (gap / mean gap)")
    a.legend(loc="lower left")
ax[0].set_ylabel(r"$P(\mathrm{gap}>k)$")
fig.tight_layout()
fig.savefig(OUT + "fig_ideal.pdf")
print("fig_ideal: m_bin =", rate * T * p)

# ---------- fig_window: fixed T, many periods cut from one long run ----------
rng = np.random.default_rng(3)
Ttot = 80000.0
n = rng.poisson(rate * Ttot)
t = np.sort(rng.uniform(0, Ttot, n))
b = bins_of(rng, n)
ks = np.linspace(0, 8, 33)

fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for m in [5, 20, 100]:
    Tw = m / (rate * p)
    grp = (t // Tw).astype(int)
    for a, sub, r_eff, mm in [(ax[0], False, rate, m * N), (ax[1], True, rate * p, m)]:
        g = gaps(t, grp, b, sub, r_eff)
        rr, obs = surv_ratio(g, ks)
        ok = obs > 0
        a.errorbar(ks[ok], rr[ok], rr[ok] / np.sqrt(obs[ok]), fmt="o", ms=3,
                   color=RAMP[m], label=f"$m={mm}$")
        a.plot(ks, ratio_fixed_T(ks, mm), color=RAMP[m], lw=1.2)
        print(f"fig_window: m={mm} sub={sub}: {g.size} gaps, "
              f"ratio at k=2,4: {rr[8]:.3f} {rr[16]:.3f}")
ax[0].set_title(r"Whole square, $m=\lambda T$", fontsize=10)
ax[1].set_title(r"One bin (pooled over 16), $m=\lambda T/N$", fontsize=10)
for a in ax:
    a.axhline(1, color=GREY, lw=0.8, ls="--")
    a.set_ylim(0, 1.15)
    a.set_xlabel(r"$k$ (gap / mean gap)")
    a.legend(loc="lower left", title="same periods $T$", title_fontsize=8.5)
ax[0].set_ylabel(r"$S_{\rm obs}(k)\,/\,e^{-k}$")
fig.tight_layout()
fig.savefig(OUT + "fig_window.pdf")

# ---------- fig_count: ideal sample of M events ----------
rng = np.random.default_rng(5)
M, R = 80, 50000
t = np.cumsum(rng.exponential(1 / rate, R * M))
b = bins_of(rng, t.size)
grp = np.arange(t.size) // M
ks = np.linspace(0, 6, 25)


def ratio_count_bin(k):
    G = np.arange(1, M)
    w = (M - G) * p**2 * (1 - p) ** (G - 1)
    S = (w[:, None] * special.gammaincc(G[:, None], k[None, :] / p)).sum(0) / w.sum()
    return S / np.exp(-k)


fig, ax = plt.subplots(figsize=(4.6, 3.1))
for sub, r_eff, col, lab in [(False, rate, DARK, f"whole square ({M} events)"),
                             (True, rate * p, ORANGE, f"one bin (mean {M//N} events)")]:
    g = gaps(t, grp, b, sub, r_eff)
    rr, obs = surv_ratio(g, ks)
    ok = obs > 0
    ax.errorbar(ks[ok], rr[ok], rr[ok] / np.sqrt(obs[ok]), fmt="o", ms=3, color=col,
                label=lab)
    print(f"fig_count: sub={sub}: ratio at k=2,4: {rr[8]:.3f} {rr[16]:.3f}")
ax.plot(ks, np.ones_like(ks), color=DARK, lw=1.2)
ax.plot(ks, ratio_count_bin(ks), color=ORANGE, lw=1.2, label="exact (fixed $M$)")
ax.plot(ks, ratio_fixed_T(ks, M / N), color=ORANGE, lw=1, ls="--",
        label=r"fixed-$T$ formula, $m=5$")
ax.axhline(1, color=GREY, lw=0.8, ls="--")
ax.set_ylim(0, 1.15)
ax.set_xlabel(r"$k$ (gap / mean gap)")
ax.set_ylabel(r"$S_{\rm obs}(k)\,/\,e^{-k}$")
ax.legend(loc="center right")
fig.tight_layout()
fig.savefig(OUT + "fig_count.pdf")
