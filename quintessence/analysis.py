from __future__ import annotations

from .solver import ModelRun


def model_id(run: ModelRun) -> str:
    p = run.model.potential
    prefix = {"exponential": "exp", "inverse_power_law": "pow"}.get(p.name, p.name)
    return f"{prefix}_{p.parameter_name}{p.parameter:g}"


def potential_short_name(run: ModelRun) -> str:
    return {
        "exponential": "Экспоненциальный",
        "inverse_power_law": "Обратный степенной",
    }.get(run.model.potential.name, run.model.potential.name)


def summarize_model(
    run: ModelRun,
    z_early: float = 1100.0,
    z_bbn: float = 4.0e9,
) -> dict[str, float | str]:
    s0 = run.state(z=0.0)
    s_early = run.state(z=z_early)
    s_bbn = run.state(z=z_bbn)
    pot = run.model.potential

    row: dict[str, float | str] = {
        "model": model_id(run),
        "potential": pot.name,
        "parameter_name": pot.parameter_name,
        "parameter_value": float(pot.parameter),
        "phi_initial": float(run.model.phi_initial),
        "U0": float(run.amplitude),
        "V0_quarter_meV": run.model.cosmology.potential_scale_meV(run.amplitude),
        "phi_today": float(s0.phi[0]),
        "u_today": float(s0.u[0]),
        "w_phi_0": float(s0.w_phi[0]),
        "Omega_DE_0": float(s0.Omega_phi[0]),
        "Omega_m_0": float(s0.Omega_m[0]),
        "Omega_r_0": float(s0.Omega_r[0]),
        "Omega_DE_z1100": float(s_early.Omega_phi[0]),
        "Omega_DE_BBN": float(s_bbn.Omega_phi[0]),
        "age_Gyr": float(run.age_Gyr),
        "sum_Omega_0": float(s0.Omega_phi[0] + s0.Omega_m[0] + s0.Omega_r[0]),
        "E2_0": float(s0.E2[0]),
    }
    return row
