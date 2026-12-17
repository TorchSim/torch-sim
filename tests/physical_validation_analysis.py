# %% [markdown]
# # Physical validation of TorchSim integrators
#
# Plots and summarizes the runs that `tests/test_physical_validation.py` saves to
# `tests/physical_validation_data/`. Generate them (CUDA, long-running), then run this
# script or its cells:
#
#     uv run pytest -m physical_validation -v --validation-plots
#     uv run tests/physical_validation_analysis.py
#
# `--validation-plots` saves physical_validation's own KE and ensemble plots. The
# summary table here decorrelates every check, so its verdicts can differ from the
# tests', which treat ensemble frames as uncorrelated. The quick plots use every frame
# instead: consecutive MD frames are correlated, so histogram shapes are meaningful
# but deviations computed from them overstate the significance. They are saved to
# `tests/physical_validation_data/plots/`.

# %%
from collections.abc import Callable, Iterable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import physical_validation
from matplotlib.figure import Figure
from physical_validation.data import SimulationData
from physical_validation.util.error import InputError
from scipy import stats

from torch_sim.units import MetalUnits


plt.rcParams.update(
    {"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3, "figure.facecolor": "white"}
)

DATA_DIR = Path(__file__).parent / "physical_validation_data"
PLOTS_DIR = DATA_DIR / "plots"
K_B_EV = float(MetalUnits.temperature)
THRESHOLD = 3.0  # pass if every deviation is below this many sigma
# integrators and temperatures as parametrized in test_physical_validation.py
NVT_INTEGRATORS = ["nvt_langevin", "nvt_nose_hoover", "nvt_vrescale"]
NPT_INTEGRATORS = [
    "npt_langevin_anisotropic",
    "npt_langevin_isotropic",
    "npt_langevin_triclinic",
    "npt_nose_hoover_isotropic",
    "npt_nose_hoover_triclinic",
    "npt_crescale_isotropic",
    "npt_crescale_triclinic",
]
TEMP_LOW, TEMP_HIGH = 58.3, 60.0
PRESSURES_BAR = (0, 90)  # pressure sweep at TEMP_HIGH


def load(label: str) -> dict[str, np.ndarray]:
    """Load a saved run with its degrees of freedom and temperature in K.

    Langevin integrators don't conserve the center-of-mass momentum, so they keep
    all 3N translational degrees of freedom; the others lose 3.
    """
    run = dict(np.load(DATA_DIR / f"{label}.npz"))
    langevin = "langevin" in str(run["integrator"])
    run["n_dof"] = 3 * int(run["natoms"]) - (0 if langevin else 3)
    run["temperature"] = 2 * run["kinetic_energy"] / (run["n_dof"] * K_B_EV)
    return run


def save(fig: Figure, name: str) -> None:
    """Save a figure to PLOTS_DIR."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS_DIR / f"{name}.png", bbox_inches="tight")
    print(f"saved {PLOTS_DIR / name}.png")


def build_sim_data(
    run: dict[str, np.ndarray], temperature: float, pressure: float = 0.0
) -> SimulationData:
    """Build physical_validation SimulationData from a saved run (pressure in bar)."""
    units = physical_validation.data.UnitData(
        kb=K_B_EV,
        energy_str="eV",
        energy_conversion=96.485,
        length_str="Ang",
        length_conversion=1e-1,
        volume_str="Ang^3",
        volume_conversion=1e-3,
        temperature_str="K",
        temperature_conversion=1.0,
        pressure_str="bar",
        pressure_conversion=1,
        time_str="ps",
        time_conversion=1.0,
    )
    n_atoms = int(run["natoms"])
    system = physical_validation.data.SystemData(
        natoms=n_atoms,
        nconstraints=0,
        ndof_reduction_tra=3 * n_atoms - int(run["n_dof"]),
        ndof_reduction_rot=0,
        mass=run["masses"],
    )
    npt = "volumes" in run
    ensemble_kwargs = {
        "ensemble": "NPT" if npt else "NVT",
        "natoms": n_atoms,
        "temperature": temperature,
    }
    if npt:
        ensemble_kwargs["pressure"] = pressure
    else:
        ensemble_kwargs["volume"] = float(run["volume"])
    observables = {
        key: run[key] for key in ("kinetic_energy", "potential_energy", "total_energy")
    }
    if "volumes" in run:
        observables["volume"] = run["volumes"]
    return physical_validation.data.SimulationData(
        units=units,
        dt=float(run["timestep_ps"]),
        system=system,
        ensemble=physical_validation.data.EnsembleData(**ensemble_kwargs),
        observables=physical_validation.data.ObservableData(**observables),
    )


def plot_time_series(series: dict[str, list[tuple[str, str]]], ensemble: str) -> Figure:
    """Plot temperature, total energy and (NPT) volume per run.

    Args:
        series: {integrator: [(trace label, run label), ...]}
        ensemble: "NVT" or "NPT"
    """
    n_cols = 3 if ensemble == "NPT" else 2
    fig, axes = plt.subplots(
        len(series), n_cols, figsize=(5 * n_cols, 3.5 * len(series)), squeeze=False
    )
    columns = [("temperature", "Temperature (K)"), ("total_energy", "Total Energy (eV)")]
    columns += [("volumes", "Volume (Å³)")] if ensemble == "NPT" else []
    for row, (name, runs) in enumerate(series.items()):
        for tag, label in runs:
            run = load(label)
            steps = np.arange(len(run["temperature"]))
            for ax, (key, y_label) in zip(axes[row], columns, strict=True):
                ax.plot(steps, run[key], alpha=0.5, lw=0.5, label=tag)
                ax.set(ylabel=y_label, title=name)
                ax.legend(fontsize=7)
            axes[row, 0].axhline(run["target_temperature"], color="k", ls="--", lw=0.8)
    for ax in axes[-1]:
        ax.set_xlabel("Step")
    fig.tight_layout()
    return fig


def plot_ke_distribution(integrators: list[str], ensemble: str) -> Figure:
    """Plot each run's KE histogram against Maxwell-Boltzmann, Gamma(N_f/2, k_B T)."""
    fig, axes = plt.subplots(
        1, len(integrators), figsize=(5 * len(integrators), 4), squeeze=False
    )
    fig.suptitle(f"KE distribution vs Maxwell-Boltzmann ({ensemble}, T={TEMP_HIGH}K)")
    for ax, name in zip(axes[0], integrators, strict=True):
        run = load(f"{name}_T{TEMP_HIGH:.1f}K_ke")
        kinetic = run["kinetic_energy"]
        n_dof = run["n_dof"]
        shape, scale = n_dof / 2, K_B_EV * float(run["target_temperature"])
        ax.hist(kinetic, bins=60, density=True, alpha=0.6, label="observed")
        energies = np.linspace(kinetic.min(), kinetic.max(), 300)
        ax.plot(energies, stats.gamma.pdf(energies, a=shape, scale=scale), "r-")
        # deviations in standard errors, as if the frames were independent
        std = scale * np.sqrt(shape)
        d_mean = (kinetic.mean() - shape * scale) / (std / np.sqrt(len(kinetic)))
        d_width = (kinetic.std() - std) / (std / np.sqrt(2 * len(kinetic)))
        deviations = rf"d_mean={d_mean:.2f}$\sigma$  d_width={d_width:.2f}$\sigma$"
        ax.set_title(f"{name}\n{deviations}", fontsize=9)
        ax.set_xlabel("Kinetic Energy (eV)")
    axes[0, 0].set_ylabel("Probability Density")
    fig.tight_layout()
    return fig


def plot_ensemble_check(integrators: list[str], ensemble: str) -> Figure:
    """Plot total-energy histograms at both temperatures and their log ratio.

    P(E) ∝ g(E) exp(-E/k_B T), so ln(P_low/P_high) is linear in E with the negative
    slope 1/k_B T_high - 1/k_B T_low.
    """
    theory_slope = 1 / (K_B_EV * TEMP_HIGH) - 1 / (K_B_EV * TEMP_LOW)
    fig, axes = plt.subplots(
        1, len(integrators), figsize=(5 * len(integrators), 4), squeeze=False
    )
    fig.suptitle(f"{ensemble} ensemble check, T={TEMP_LOW}K vs T={TEMP_HIGH}K")
    for ax, name in zip(axes[0], integrators, strict=True):
        e_low, e_high = (
            load(f"{name}_T{temp:.1f}K_ens")["total_energy"]
            for temp in (TEMP_LOW, TEMP_HIGH)
        )
        both = np.concatenate([e_low, e_high])
        bins = np.linspace(both.min(), both.max(), 54)
        centers = (bins[:-1] + bins[1:]) / 2
        hist_low = ax.hist(e_low, bins=bins, density=True, alpha=0.5, label="T_low")[0]
        hist_high = ax.hist(e_high, bins=bins, density=True, alpha=0.5, label="T_high")[0]
        overlap = (hist_low > 0) & (hist_high > 0)
        if overlap.sum() > 2:
            log_ratio = np.log(hist_low[overlap] / hist_high[overlap])
            slope, intercept = np.polyfit(centers[overlap], log_ratio, 1)
            inset = ax.inset_axes([0.55, 0.55, 0.42, 0.42])
            inset.scatter(centers[overlap], log_ratio, s=8, color="k")
            inset.plot(
                centers[overlap],
                slope * centers[overlap] + intercept,
                "r-",
                label=f"fit: {slope:.1f}\ntheory: {theory_slope:.1f}",
            )
            inset.set(xlabel="E (eV)", ylabel="ln(P_low/P_high)")
            inset.legend(fontsize=6)
            inset.tick_params(labelsize=6)
        ax.set(title=name, xlabel="Total Energy (eV)")
        ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("Probability Density")
    fig.tight_layout()
    return fig


# %% NVT and NPT at two temperatures
for ensemble, integrators in (("NVT", NVT_INTEGRATORS), ("NPT", NPT_INTEGRATORS)):
    series = {
        name: [
            (f"T={temp:.1f}K", f"{name}_T{temp:.1f}K_ens")
            for temp in (TEMP_LOW, TEMP_HIGH)
        ]
        for name in integrators
    }
    save(plot_time_series(series, ensemble), f"{ensemble.lower()}_time_series")
    save(plot_ke_distribution(integrators, ensemble), f"{ensemble.lower()}_ke_quick")
    save(plot_ensemble_check(integrators, ensemble), f"{ensemble.lower()}_ens_quick")

# %% NPT pressure sweep: same T, different P
sweeps = {
    name: [(p_bar, f"{name}_T{TEMP_HIGH:.1f}K_P{p_bar}bar") for p_bar in PRESSURES_BAR]
    for name in NPT_INTEGRATORS
}
series = {
    name: [(f"P={p_bar:.0f}bar", label) for p_bar, label in runs]
    for name, runs in sweeps.items()
}
save(plot_time_series(series, "NPT"), "npt_pressure_time_series")

fig, axes = plt.subplots(1, len(sweeps), figsize=(5 * len(sweeps), 4), squeeze=False)
fig.suptitle(f"Volume distributions at T={TEMP_HIGH}K, different P")
for ax, (name, runs) in zip(axes[0], sweeps.items(), strict=True):
    for p_bar, label in runs:
        volumes = load(label)["volumes"]
        ax.hist(volumes, bins=54, density=True, alpha=0.5, label=f"P={p_bar:.0f} bar")
    ax.set(title=name, xlabel="Volume (Å³)")
    ax.legend(fontsize=8)
axes[0, 0].set_ylabel("Probability Density")
fig.tight_layout()
save(fig, "npt_volume_quick")


# %% Summary: physical_validation checks with decorrelation, |deviation| < 3 sigma passes
def verdict(
    check: Callable[..., float | Iterable[float]],
    *sims: SimulationData,
    **kwargs: object,
) -> str:
    """Run a physical_validation check and format PASS/FAIL with its worst sigma."""
    try:
        deviations = check(*sims, verbosity=0, **kwargs)
    except InputError as exc:
        # only report distributions that don't overlap, not setup errors
        if "traj1" not in exc.argument:
            raise
        return f"FAIL ({exc.message.splitlines()[0]})"
    # strict=True checks return a p-value instead of deviations in sigma
    assert not isinstance(deviations, int | float), "verdict needs strict=False checks"
    worst = max(abs(dev) for dev in deviations)
    return f"{'PASS' if worst < THRESHOLD else 'FAIL'} (max {worst:.2f} sigma)"


print(f"{'Integrator':<28}{'KE distribution':<24}{'Ensemble (T)':<36}Ensemble (P)")
for name in NVT_INTEGRATORS + NPT_INTEGRATORS:
    ke_verdict = verdict(
        physical_validation.kinetic_energy.distribution,
        build_sim_data(load(f"{name}_T{TEMP_HIGH:.1f}K_ke"), TEMP_HIGH),
        strict=False,
    )
    temp_verdict = verdict(
        physical_validation.ensemble.check,
        *(
            build_sim_data(load(f"{name}_T{temp:.1f}K_ens"), temp)
            for temp in (TEMP_LOW, TEMP_HIGH)
        ),
        total_energy=False,
        data_is_uncorrelated=False,
    )
    pressure_verdict = "N/A"
    if name in sweeps:
        pressure_verdict = verdict(
            physical_validation.ensemble.check,
            *(
                build_sim_data(load(label), TEMP_HIGH, p_bar)
                for p_bar, label in sweeps[name]
            ),
            total_energy=False,
            data_is_uncorrelated=False,
        )
    print(f"{name:<28}{ke_verdict:<24}{temp_verdict:<36}{pressure_verdict}")
