"""
Load saved null-hypothesis MC outputs and make plots.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import scipy.stats as scp

def main(results_dir: str | Path) -> None:
    """
    Load a saved Monte Carlo run and create the plots.
    """
    results_dir = Path(results_dir)

    results_path = results_dir / "results.npz"
    metadata_path = results_dir / "metadata.json"

    if not results_path.exists():
        raise FileNotFoundError(f"Could not find results file: {results_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Could not find metadata file: {metadata_path}")

    data = np.load(results_path)

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # ------------------------------------------------------------------
    # Load outputs and metadata
    # ------------------------------------------------------------------

    # data from `results.npz`
    lambda_mc = data["lambda_mc"]
    n_sample = data["n_sample_window"]

    p_values_conditional = data["p_values_conditional"]
    p_values_spatial = data["p_values_spatial"]

    # metadata from `metadata.json`
    expected_n = metadata["expected_n"]
    n_sim = metadata["n_simulations_successful"]
    T_obs_days = metadata["T_obs_days"]

    # Scientific notation for the plots
    def sci_label(n: int) -> str:
        exponent = int(np.floor(np.log10(n)))
        mantissa = n / 10**exponent

        if np.isclose(mantissa, 1.0):
            return rf"10^{{{exponent}}}"
        return rf"{mantissa:.1f}\times10^{{{exponent}}}"

    # ------------------------------------------------------------------
    # Lambda estimator plot
    # ------------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(lambda_mc, bins="sqrt", density=True, histtype="step",
        linewidth=1.5, label="MC",)

    ax.set_xlabel("Lambda estimator")
    ax.set_ylabel("Density")
    ax.set_title("Histogram of Lambda estimator")
    #ax.set_yscale("log")
    ax.legend()

    # Info box
    info_text = (
        rf"$N_{{\rm sim}} = {sci_label(n_sim)}$" "\n"
        rf"$\mu = {expected_n:.2f}$" "\n"
        rf"$T_{{\rm obs}} = {T_obs_days}\,\mathrm{{d}}$"
    )

    ax.text(
        0.98,
        0.98,
        info_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )

    fig.tight_layout()
    fig.savefig(results_dir / "lambda.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # number of events inside window plot
    # ------------------------------------------------------------------


    fig, ax = plt.subplots(figsize=(8, 5)) # Create bins of width 1 centered on integers
    bin_edges = np.arange(min(n_sample) - 0.5, max(n_sample) + 1.5, 1)
    ax.hist(n_sample, 
            bins=bin_edges, 
            density=False, histtype="step", linewidth=1.5, label="MC")
    ax.axvline(expected_n, color="black", linestyle="--", linewidth=1.5, label=fr"$\mu={expected_n:.2f}$")

    k = np.arange(min(n_sample), max(n_sample) + 1)
    pmf = scp.poisson.pmf(k, expected_n)
    N = len(n_sample)
    expected_counts = N * pmf

    step_y = np.r_[expected_counts, expected_counts[-1]]
    ax.step(
        bin_edges,
        step_y,
        where="post",
        linewidth=2.0,
        linestyle="-",
        label="Poisson",
    )

    ax.set_xlabel("Number of events")
    ax.set_ylabel("Counts")
    ax.set_title("Number of events inside window")
    #ax.set_yscale("log")
    ax.legend()

    info_text = (
        rf"$N_{{\rm sim}} = {sci_label(n_sim)}$" "\n"
        rf"$T_{{\rm obs}} = {T_obs_days}\,\mathrm{{d}}$"
    )

    ax.text(
        0.98,
        0.98,
        info_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )

    fig.tight_layout()
    fig.savefig(results_dir/ "n_sample.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # p-value plot
    # ------------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(p_values_conditional, bins=30, density=True, histtype="step",
            linewidth=1.5, label=fr"$f_{{\Lambda}}(x|n,\mu)$")
    ax.axhline(y=1, color="black", linestyle="--", linewidth=1.5,
           label="Uniform")

    ax.set_xlabel("p-value")
    ax.set_ylabel("Density")
    ax.set_title("Histogram of p-values")
    #ax.set_yscale("log")
    #ax.set_xscale("log")
    ax.legend()

    fig.tight_layout()
    fig.savefig(results_dir/ "p_values.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    # The project root, found from this file's own location (scripts/plots/ is
    # two levels below it), so the path works on any machine.
    project_root = Path(__file__).resolve().parents[2]

    # Change this to the run you want to plot
    run_dir = project_root / "output" / "montecarlo" / "null"
    sim_id = "20260518_164126_seed42"
    main(run_dir/sim_id)