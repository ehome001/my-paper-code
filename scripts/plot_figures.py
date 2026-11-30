"""Regenerate manuscript-style numerical figures from the supplied CSV files."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "figures"
FIGURES = ROOT / "figures"


def save(fig, name, output):
    output.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output / name, dpi=600, bbox_inches="tight")
    plt.close(fig)


def figure3(output):
    data = pd.read_csv(DATA / "figure3_adsorption_vs_temperature.csv")
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for name, group in data.groupby("adsorbate", sort=False):
        ax.plot(group["temperature_K"], group["E_ads_eV"], marker="o", label=name)
    ax.set(xlabel="Temperature (K)", ylabel=r"$E_{ads}(T)$ (eV)")
    ax.legend(ncol=2)
    ax.grid(alpha=0.2)
    save(fig, "figure3_adsorption_vs_temperature.png", output)


def figure4(output):
    data = pd.read_csv(DATA / "figure4_md_energy_timeseries.csv")
    temperatures = sorted(data["temperature_K"].unique())
    fig, axes = plt.subplots(len(temperatures), 1, figsize=(9, 7.5), sharex=True)
    for ax, temperature in zip(axes, temperatures):
        group = data[data["temperature_K"] == temperature]
        ax.plot(group["time_ps"], group["potential_energy_eV_per_atom"], lw=1)
        averaging = group[group["averaging_region"]]
        ax.axvspan(averaging["time_ps"].min(), averaging["time_ps"].max(), alpha=0.10)
        ax.set_ylabel(f"{temperature} K\neV/atom")
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Time (ps)")
    save(fig, "figure4_md_energy_timeseries.png", output)


def figure7(output):
    data = pd.read_csv(DATA / "figure7_response_vs_temperature.csv")
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    twin = ax.twinx()
    line1 = ax.plot(data["temperature_K"], data["response_normalized"], "o-", color="#C45A0A", label=r"$S/S_{max}$")
    line2 = twin.plot(data["temperature_K"], data["theta_CO"], "s--", color="#087E8B", label=r"$\theta_{CO}$")
    line3 = twin.plot(data["temperature_K"], data["theta_O"], "^--", color="#1B9E77", label=r"$\theta_O$")
    ax.set(xlabel="Temperature (K)", ylabel=r"Normalized response $S/S_{max}$")
    twin.set_ylabel(r"Coverage $\theta$")
    ax.legend(line1 + line2 + line3, [line.get_label() for line in line1 + line2 + line3])
    ax.grid(alpha=0.2)
    save(fig, "figure7_response_vs_temperature.png", output)


def figure8(output):
    data = pd.read_csv(DATA / "figure8_response_vs_pressure.csv")
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for pressure, group in data.groupby("CO_pressure_ppm", sort=True):
        ax.plot(group["temperature_K"], group["response_normalized"], marker="o", label=f"{pressure:g} ppm")
    ax.set(xlabel="Temperature (K)", ylabel=r"$S/S_{max}$")
    ax.legend(title=r"$P_{CO}$")
    ax.grid(alpha=0.2)
    save(fig, "figure8_response_vs_pressure.png", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=["3", "4", "7", "8", "all"], default="all")
    parser.add_argument("--output", type=Path, default=FIGURES)
    args = parser.parse_args()
    functions = {"3": figure3, "4": figure4, "7": figure7, "8": figure8}
    for number, function in functions.items():
        if args.figure in (number, "all"):
            function(args.output)
            print(f"Generated Figure {number}")


if __name__ == "__main__":
    main()
