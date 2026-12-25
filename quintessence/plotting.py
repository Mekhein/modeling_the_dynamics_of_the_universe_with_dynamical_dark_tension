from __future__ import annotations

from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .observations import CPLConstraint
from .phase_space import (
    ExponentialPhaseSpace,
    PowerLawPhaseSpace,
    trajectory_from_run,
)
from .solver import ModelRun

EXP_COLORS = ("#66c2a4", "#2ca25f", "#006d2c")
POW_COLORS = ("#fdae6b", "#e6550d", "#a63603")

_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "mathtext.fontset": "dejavusans",
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
}


def _apply_style() -> None:
    plt.rcParams.update(_RC)


def _model_line_label(run: ModelRun) -> str:
    p = run.model.potential
    if p.name == "exponential":
        return rf"$\lambda={p.parameter:g}$"
    if p.name == "inverse_power_law":
        return rf"$\alpha={p.parameter:g}$"
    return rf"${p.parameter_name}={p.parameter:g}$"


def plot_wz_comparison(
    exp_runs: Iterable[ModelRun],
    pow_runs: Iterable[ModelRun],
    constraint: CPLConstraint,
    z_max: float = 2.0,
) -> Figure:
    _apply_style()
    exp_runs = list(exp_runs)
    pow_runs = list(pow_runs)
    z = np.linspace(0.0, z_max, 500)
    median, low, high, central = constraint.w_band(z)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), sharey=True)
    panels = [
        (axes[0], exp_runs, EXP_COLORS, "Экспоненциальный потенциал"),
        (axes[1], pow_runs, POW_COLORS, "Обратный степенной потенциал"),
    ]

    for ax, runs, colors, title in panels:
        ax.fill_between(
            z,
            low,
            high,
            color="0.75",
            alpha=0.45,
            label="DESI DR2+CMB+Pantheon+ (68%)",
        )
        ax.plot(z, central, color="0.35", lw=1.2, ls="-.", label="DESI CPL, среднее")
        ax.axhline(-1.0, color="black", lw=1.4, ls="--", label=r"$\Lambda$CDM")
        for run, color in zip(runs, colors):
            ax.plot(z, run.w(z), lw=2.1, color=color, label=_model_line_label(run))
        ax.set_xlim(0.0, z_max)
        ax.set_ylim(-1.65, -0.50)
        ax.set_xlabel(r"Красное смещение $z$")
        ax.set_title(title)
        ax.legend(loc="lower left", ncol=1, frameon=True, framealpha=0.95)

    axes[0].set_ylabel(r"Параметр состояния $w_\phi(z)$")
    fig.suptitle(
        "Динамика параметра уравнения состояния квинтэссенции", y=0.98, fontsize=13
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return fig


def plot_exponential_phase_portraits(
    runs: Iterable[ModelRun],
    N_max: float = 30.0,
) -> Figure:
    _apply_style()
    runs = list(runs)
    fig, axes = plt.subplots(
        1,
        len(runs),
        figsize=(5.2 * len(runs), 4.9),
        sharey=True,
    )
    if len(runs) == 1:
        axes = [axes]

    initial_conditions = [
        (0.05, 0.08),
        (0.75, 0.20),
        (-0.55, 0.35),
        (0.25, 0.85),
        (-0.20, 0.65),
        (0.55, 0.55),
    ]

    for ax, run in zip(axes, runs):
        lam = float(run.model.potential.parameter)
        system = ExponentialPhaseSpace(lam)

        grid_x = np.linspace(-1.0, 1.0, 80)
        grid_y = np.linspace(0.0, 1.05, 80)
        X, Y = np.meshgrid(grid_x, grid_y)
        physical = X * X + Y * Y <= 1.0
        U = np.where(
            physical,
            -3.0 * X
            + np.sqrt(6.0) / 2.0 * lam * Y * Y
            + 1.5 * X * (1.0 + X * X - Y * Y),
            np.nan,
        )
        V = np.where(
            physical,
            -np.sqrt(6.0) / 2.0 * lam * X * Y + 1.5 * Y * (1.0 + X * X - Y * Y),
            np.nan,
        )
        ax.streamplot(
            X,
            Y,
            np.ma.masked_invalid(U),
            np.ma.masked_invalid(V),
            color="0.78",
            linewidth=0.65,
            density=1.15,
            arrowsize=0.75,
        )

        theta = np.linspace(0.0, np.pi, 401)
        ax.plot(np.cos(theta), np.sin(theta), color="0.25", lw=0.9)

        for initial in initial_conditions:
            sol = system.integrate(initial, N_span=(0.0, N_max))
            N = np.linspace(0.0, N_max, 400)
            Ysol = sol.sol(N)
            ax.plot(Ysol[0], Ysol[1], color="#2c7fb8", lw=1.15, alpha=0.85)
            ax.scatter(
                initial[0],
                initial[1],
                s=15,
                color="#d62728",
                edgecolor="white",
                linewidth=0.35,
                zorder=4,
            )

        traj = trajectory_from_run(run, z_early=10.0, z_late=0.0)
        ax.plot(traj.x, traj.y, color="black", ls="--", lw=1.8, zorder=4)
        ax.scatter(
            traj.x[-1],
            traj.y[-1],
            marker="D",
            s=55,
            color="#9467bd",
            edgecolor="white",
            zorder=6,
        )

        point = system.scaling_point
        if point is not None:
            ax.scatter(
                point.x,
                point.y,
                marker="*",
                s=170,
                color="black",
                zorder=7,
            )
            ax.set_title(
                rf"$\lambda={lam:g}$, $w_*={point.w:.3f}$",
            )
        else:
            ax.set_title(rf"$\lambda={lam:g}$")

        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(0.0, 1.05)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x=\kappa\dot\phi/(\sqrt{6}H)$")
        if ax is axes[0]:
            ax.set_ylabel(r"$y=\kappa\sqrt{V}/(\sqrt{3}H)$")

    handles = [
        Line2D([0], [0], color="0.78", lw=1.0, label="линии тока"),
        Line2D(
            [0], [0], color="#2c7fb8", lw=1.5, label="траектории из разных нач. условий"
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#d62728",
            markeredgecolor="white",
            markersize=5,
            label="начальные условия",
        ),
        Line2D(
            [0], [0], color="black", lw=1.8, ls="--", label="полная модель, $z=10\\to0$"
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor="#9467bd",
            markeredgecolor="white",
            markersize=7,
            label="$z=0$",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor="black",
            markersize=11,
            label="аттрактор",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        columnspacing=1.5,
        handletextpad=0.7,
        labelspacing=0.4,
    )
    fig.suptitle(
        "Фазовые портреты: экспоненциальный потенциал",
        y=0.98,
        fontsize=13,
    )
    fig.tight_layout(rect=(0.05, 0.15, 1.0, 0.94))
    return fig


def plot_power_law_phase_portraits(
    runs: Iterable[ModelRun],
    N_max: float = 400.0,
) -> Figure:
    _apply_style()
    runs = list(runs)
    fig = plt.figure(figsize=(5.2 * len(runs), 5.4))

    initial_conditions = [
        (0.10, 0.10, 2.0),
        (0.60, 0.20, 1.0),
        (-0.40, 0.50, 1.0),
        (0.30, 0.85, 0.5),
    ]

    for index, run in enumerate(runs, start=1):
        ax = fig.add_subplot(1, len(runs), index, projection="3d")
        alpha = float(run.model.potential.parameter)
        system = PowerLawPhaseSpace(alpha)

        for initial in initial_conditions:
            sol = system.integrate(initial, N_span=(0.0, N_max))
            N = np.linspace(0.0, N_max, 700)
            Ysol = sol.sol(N)
            ax.plot(Ysol[0], Ysol[1], Ysol[2], color="#2c7fb8", lw=1.15, alpha=0.85)
            ax.scatter(
                initial[0],
                initial[1],
                initial[2],
                s=14,
                color="#d62728",
                alpha=0.85,
            )

        traj = trajectory_from_run(run, z_early=10.0, z_late=0.0)
        ax.plot(
            traj.x,
            traj.y,
            traj.lam,
            color="black",
            ls="--",
            lw=1.7,
        )
        ax.scatter(
            traj.x[-1],
            traj.y[-1],
            traj.lam[-1],
            marker="D",
            s=50,
            color="#9467bd",
            edgecolor="white",
        )

        attractor = system.asymptotic_point
        ax.scatter(
            [attractor.x],
            [attractor.y],
            [attractor.lam],
            marker="*",
            s=170,
            color="black",
        )
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        ax.set_zlabel(r"$\lambda$")
        ax.set_xlim(-0.65, 0.80)
        ax.set_ylim(0.0, 1.03)
        ax.set_zlim(0.0, 2.2)
        ax.set_xticks([-0.6, -0.3, 0.0, 0.3, 0.6])
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_zticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax.tick_params(axis="x", labelsize=8.5, pad=0)
        ax.tick_params(axis="y", labelsize=8.5, pad=0)
        ax.tick_params(axis="z", labelsize=8.5, pad=1)
        ax.view_init(elev=22, azim=-65)
        ax.set_title(rf"$\alpha={alpha:g}$")
        ax.text2D(
            0.02,
            0.95,
            r"$(x,y,\lambda)\to(0,1,0)$",
            transform=ax.transAxes,
            fontsize=8,
            va="top",
        )

    handles = [
        Line2D(
            [0], [0], color="#2c7fb8", lw=1.5, label="траектории из разных нач. условий"
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#d62728",
            markeredgecolor="white",
            markersize=5,
            label="начальные условия",
        ),
        Line2D(
            [0], [0], color="black", lw=1.7, ls="--", label="полная модель, $z=10\\to0$"
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor="#9467bd",
            markeredgecolor="white",
            markersize=7,
            label="$z=0$",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor="black",
            markersize=11,
            label="аттрактор",
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False)
    fig.suptitle(
        "Фазовые портреты: обратный степенной потенциал",
        y=0.98,
        fontsize=13,
    )
    fig.tight_layout(rect=(0.01, 0.11, 0.94, 0.93))
    return fig
