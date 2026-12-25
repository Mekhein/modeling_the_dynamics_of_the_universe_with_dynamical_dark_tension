from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from quintessence.analysis import model_id, summarize_model
from quintessence.cosmology import Cosmology
from quintessence.observations import DESI_DR2_CMB_PANTHEON_PLUS
from quintessence.plotting import (
    plot_exponential_phase_portraits,
    plot_power_law_phase_portraits,
    plot_wz_comparison,
)
from quintessence.potentials import ExponentialPotential, InversePowerLawPotential
from quintessence.solver import QuintessenceModel

EXPONENTIAL_LAMBDAS = (0.5, 1.0, 1.3)
POWER_LAW_ALPHAS = (0.5, 1.0, 1.5)

REPRESENTATIVE_EXP_LAMBDA = 1.0
REPRESENTATIVE_POW_ALPHA = 1.0
Z_MAX = 2.0


def build_models(cosmology: Cosmology) -> list[QuintessenceModel]:
    models: list[QuintessenceModel] = []

    for lam in EXPONENTIAL_LAMBDAS:
        models.append(
            QuintessenceModel(
                potential=ExponentialPotential(lam),
                cosmology=cosmology,
                phi_initial=0.0,
                u_initial=0.0,
            )
        )

    for alpha in POWER_LAW_ALPHAS:
        models.append(
            QuintessenceModel(
                potential=InversePowerLawPotential(alpha),
                cosmology=cosmology,
                phi_initial=1.0,
                u_initial=0.0,
            )
        )

    return models


def write_xlsx(path: Path, rows: list[dict], sheet_name: str = "data") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Нет данных для записи.")
    fieldnames = list(rows[0].keys())
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = sheet_name
    sheet.append(fieldnames)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for row in rows:
        sheet.append([row.get(field) for field in fieldnames])
    for index, field in enumerate(fieldnames, start=1):
        width = max([len(str(field))] + [len(str(row.get(field, ""))) for row in rows])
        sheet.column_dimensions[get_column_letter(index)].width = min(
            max(width + 2, 10), 40
        )
    workbook.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path.cwd() / "results",
        help="Каталог для таблиц (по умолчанию results/ в текущей директории).",
    )
    args = parser.parse_args()
    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    cosmology = Cosmology()
    constraint = DESI_DR2_CMB_PANTHEON_PLUS
    models = build_models(cosmology)

    runs = []
    print("Расчёт моделей квинтэссенции")
    print(
        f"Фон: H0={cosmology.H0:.2f}, Omega_m0={cosmology.Omega_m0:.4f}, "
        f"Omega_r0={cosmology.Omega_r0:.2e}"
    )
    print(f"Наблюдательное ограничение: {constraint}\n")

    for model in models:
        run = model.solve()
        runs.append(run)
        print(
            f"{run.model.label:32s} U0={run.amplitude:.6f}  "
            f"w0={float(run.w(0.0)[0]): .4f}  age={run.age_Gyr:.3f} Gyr"
        )

    rows = [summarize_model(run) for run in runs]

    write_xlsx(outdir / "models_summary.xlsx", rows, "models")

    z_grid = np.linspace(0.0, Z_MAX, 150)
    curves = {"z": z_grid, "lcdm": -np.ones_like(z_grid)}
    for run in runs:
        curves[model_id(run)] = run.w(z_grid)
    z_rows = []
    for i, z in enumerate(z_grid):
        row = {name: float(values[i]) for name, values in curves.items()}
        z_rows.append(row)
    write_xlsx(outdir / "wz_curves.xlsx", z_rows, "wz")

    representative_runs = [
        next(
            run
            for run in runs
            if run.model.potential.name == "exponential"
            and np.isclose(run.model.potential.parameter, REPRESENTATIVE_EXP_LAMBDA)
        ),
        next(
            run
            for run in runs
            if run.model.potential.name == "inverse_power_law"
            and np.isclose(run.model.potential.parameter, REPRESENTATIVE_POW_ALPHA)
        ),
    ]
    one_plus_z = np.geomspace(1.0, 1.0e10, 150)
    energy_rows: list[dict[str, float]] = []
    states = [run.state(z=one_plus_z - 1.0) for run in representative_runs]
    for i, zp1 in enumerate(one_plus_z):
        row = {"z": float(zp1 - 1.0)}
        for run, state in zip(representative_runs, states):
            prefix = model_id(run)
            row[f"{prefix}_Omega_r"] = float(state.Omega_r[i])
            row[f"{prefix}_Omega_m"] = float(state.Omega_m[i])
            row[f"{prefix}_Omega_DE"] = float(state.Omega_phi[i])
        energy_rows.append(row)
    write_xlsx(outdir / "energy_densities.xlsx", energy_rows, "energy_densities")

    N_values = np.linspace(float(representative_runs[0].model.N_initial), 0.0, 150)
    states_N = [run.state(N=N_values) for run in representative_runs]
    background_rows: list[dict[str, float]] = []
    for i, N in enumerate(N_values):
        row = {
            "N": float(N),
            "z": float(states_N[0].z[i]),
            "a": float(states_N[0].a[i]),
        }
        for run, state in zip(representative_runs, states_N):
            prefix = model_id(run)
            row[f"t_Gyr_{prefix}"] = float(state.t_Gyr[i])
            row[f"phi_{prefix}"] = float(state.phi[i])
        background_rows.append(row)
    write_xlsx(
        outdir / "background_evolution.xlsx",
        background_rows,
        "background",
    )

    exp_runs = [run for run in runs if run.model.potential.name == "exponential"]
    pow_runs = [run for run in runs if run.model.potential.name == "inverse_power_law"]
    figures = [
        plot_exponential_phase_portraits(exp_runs),
        plot_power_law_phase_portraits(pow_runs),
        plot_wz_comparison(exp_runs, pow_runs, constraint, z_max=Z_MAX),
    ]

    lines = [
        "Численное моделирование квинтэссенции",
        "=" * 40,
        f"Фон: H0={cosmology.H0:.2f} км/с/Мпк, "
        f"Omega_m0={cosmology.Omega_m0:.4f}, "
        f"Omega_r0={cosmology.Omega_r0:.2e}",
        f"DESI DR2 + CMB + Pantheon+: "
        f"w0={constraint.w0:.3f}+/-{constraint.sigma_w0:.3f}, "
        f"wa={constraint.wa:.3f}+/-{constraint.sigma_wa:.3f}",
        "",
        f"{'model':30s} {'U0':>10s} {'w(0)':>9s} {'age,Gyr':>8s}",
    ]
    for row in rows:
        lines.append(
            f"{row['model']:30s} {row['U0']:10.5f} {row['w_phi_0']:9.4f} "
            f"{row['age_Gyr']:8.3f}"
        )
    print("\n" + "\n".join(lines))
    print(f"\nТаблицы: {outdir}")
    print(f"Открываются окна с графиками: {len(figures)} шт.")
    plt.show()


if __name__ == "__main__":
    main()
