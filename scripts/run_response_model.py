"""Generate the CSV data for manuscript Figures 7 and 8."""

import argparse
import csv
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sno2_chgnet.response_model import ResponseParameters, normalized_response


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/response.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "data/figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    parameters = ResponseParameters(
        e_ads_co=config["e_ads_co_eV"],
        e_ads_o=config["e_ads_o_eV"],
        delta_s_co=config["delta_s_co_eV_per_K"],
        delta_s_o=config["delta_s_o_eV_per_K"],
        activation_energy=config["activation_energy_eV"],
        p_co=config["reference_CO_pressure_ppm"] * 1e-6,
        p_o2=config["p_o2"],
        beta=config["beta"],
    )
    temperatures = config["temperature_K"]
    result = normalized_response(temperatures, parameters)
    rows7 = [
        {
            "temperature_K": int(t),
            "theta_CO": f"{co:.10g}",
            "theta_O": f"{o:.10g}",
            "response": f"{s:.10g}",
            "response_normalized": f"{sn:.10g}",
        }
        for t, co, o, s, sn in zip(
            result["temperature_K"], result["theta_CO"], result["theta_O"],
            result["response"], result["response_normalized"]
        )
    ]
    write_csv(
        args.output / "figure7_response_vs_temperature.csv",
        ["temperature_K", "theta_CO", "theta_O", "response", "response_normalized"],
        rows7,
    )

    rows8 = []
    for ppm in config["pressure_scan_CO_ppm"]:
        curve = normalized_response(temperatures, parameters, p_co=ppm * 1e-6)
        for t, response, normalized in zip(
            curve["temperature_K"], curve["response"], curve["response_normalized"]
        ):
            rows8.append({
                "CO_pressure_ppm": ppm,
                "temperature_K": int(t),
                "response": f"{response:.10g}",
                "response_normalized": f"{normalized:.10g}",
            })
    write_csv(
        args.output / "figure8_response_vs_pressure.csv",
        ["CO_pressure_ppm", "temperature_K", "response", "response_normalized"],
        rows8,
    )
    optimum = rows7[max(range(len(rows7)), key=lambda i: float(rows7[i]["response"]))]
    print(f"Maximum on the manuscript temperature grid: {optimum['temperature_K']} K")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
