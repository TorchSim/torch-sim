# %% [markdown]
# # Physical validation of TorchSim integrators
#
# Plots and summarizes the runs that `tests/test_physical_validation.py` saves to
# `tests/physical_validation_data/`. Generate them (CUDA, long-running), then run this
# script or its cells:
#
#     uv run pytest -m physical_validation -v --validation-plots
#     matterviz=git+https://github.com/janosh/matterviz#subdirectory=extensions/python
#     uv run --with "matterviz @ $matterviz" tests/physical_validation_analysis.py
#
# `--validation-plots` saves physical_validation's own KE and ensemble plots. The
# summary table here decorrelates every check, so its verdicts can differ from the
# tests', which treat ensemble frames as uncorrelated. The quick plots use every frame
# instead: consecutive MD frames are correlated, so histogram shapes are meaningful
# but deviations computed from them overstate the significance. They are saved to
# `tests/physical_validation_data/plots/` as interactive HTML pages.

# %%
from collections.abc import Callable, Iterable
from pathlib import Path

import matterviz as mv
import numpy as np
import physical_validation
from physical_validation.data import SimulationData
from physical_validation.util.error import InputError
from scipy import stats

from torch_sim.units import MetalUnits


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


def save(grid: mv.WidgetGrid, name: str) -> None:
    """Save a grid of plots to PLOTS_DIR."""
    grid.to_html(f"{PLOTS_DIR}/{name}.html")
    print(f"saved {PLOTS_DIR}/{name}.html")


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


def plot_time_series(
    series: dict[str, list[tuple[str, str]]], ensemble: str
) -> mv.WidgetGrid:
    """Plot temperature, total energy and (NPT) volume per run.

    Args:
        series: {integrator: [(trace label, run label), ...]}
        ensemble: "NVT" or "NPT"
    """
    columns = {"temperature": "Temperature (K)", "total_energy": "Total energy (eV)"}
    if ensemble == "NPT":
        columns["volumes"] = "Volume (Å³)"
    panels = {}
    for name, labels in series.items():
        runs = {tag: load(label) for tag, label in labels}
        targets = {float(run["target_temperature"]) for run in runs.values()}
        for key, y_label in columns.items():
            panels[f"{name}: {key.replace('_', ' ')}"] = mv.scatter_plot(
                [
                    {
                        "x": np.arange(len(run[key])),
                        "y": run[key],
                        "label": tag,
                        "markers": "line",
                        "line_style": {"width": 0.5},
                    }
                    for tag, run in runs.items()
                ],
                x_axis={"label": "Frame"},
                y_axis={"label": y_label},
                ref_lines=[
                    {
                        "type": "horizontal",
                        "y": target,
                        "style": {"dash": "4 4"},
                        "z_index": "above-all",
                    }
                    for target in targets
                    if key == "temperature"
                ],
            )
    return mv.widget_grid(panels, n_cols=len(columns))


def plot_ke_distribution(integrators: list[str]) -> mv.WidgetGrid:
    """Plot each run's KE histogram against Maxwell-Boltzmann, Gamma(N_f/2, k_B T)."""
    panels = {}
    for name in integrators:
        run = load(f"{name}_T{TEMP_HIGH:.1f}K_ke")
        kinetic = run["kinetic_energy"]
        shape, scale = run["n_dof"] / 2, K_B_EV * float(run["target_temperature"])
        density, edges = np.histogram(kinetic, bins=60, density=True)
        energies = np.linspace(kinetic.min(), kinetic.max(), 300)
        # deviations in standard errors, as if the frames were independent
        std = scale * np.sqrt(shape)
        d_mean = (kinetic.mean() - shape * scale) / (std / np.sqrt(len(kinetic)))
        d_width = (kinetic.std() - std) / (std / np.sqrt(2 * len(kinetic)))
        title = f"{name}: mean {d_mean:+.2f}, width {d_width:+.2f} sigma"
        panels[title] = mv.scatter_plot(
            [
                {
                    "x": (edges[:-1] + edges[1:]) / 2,
                    "y": density,
                    "label": "observed",
                    "markers": "points",
                },
                {
                    "x": energies,
                    "y": stats.gamma.pdf(energies, a=shape, scale=scale),
                    "label": "Maxwell-Boltzmann",
                    "markers": "line",
                },
            ],
            x_axis={"label": f"Kinetic energy at {TEMP_HIGH} K (eV)"},
            y_axis={"label": "Probability density (1/eV)"},
        )
    return mv.widget_grid(panels)


def plot_ensemble_check(integrators: list[str]) -> mv.WidgetGrid:
    """Plot total-energy histograms at both temperatures and their log ratio.

    P(E) ∝ g(E) exp(-E/k_B T), so ln(P_low/P_high) is linear in E with the negative
    slope 1/k_B T_high - 1/k_B T_low.
    """
    theory_slope = 1 / (K_B_EV * TEMP_HIGH) - 1 / (K_B_EV * TEMP_LOW)
    histograms, log_ratios = {}, {}
    for name in integrators:
        energies = {
            f"{temp} K": load(f"{name}_T{temp:.1f}K_ens")["total_energy"]
            for temp in (TEMP_LOW, TEMP_HIGH)
        }
        bins = np.histogram_bin_edges(np.concatenate([*energies.values()]), bins=53)
        histograms[name] = mv.histogram(
            energies,
            bins=bins,
            normalize="density",
            x_axis={"label": "Total energy (eV)"},
            y_axis={"label": "Probability density (1/eV)"},
        )
        hist_low, hist_high = (
            np.histogram(values, bins=bins, density=True)[0]
            for values in energies.values()
        )
        overlap = (hist_low > 0) & (hist_high > 0)
        if overlap.sum() <= 2:
            continue  # too few points to fit
        centers = ((bins[:-1] + bins[1:]) / 2)[overlap]
        log_ratio = np.log(hist_low[overlap] / hist_high[overlap])
        slope, intercept = np.polyfit(centers, log_ratio, 1)
        title = f"{name}: slope {slope:.1f}/eV, theory {theory_slope:.1f}/eV"
        log_ratios[title] = mv.scatter_plot(
            [
                {"x": centers, "y": log_ratio, "label": "observed", "markers": "points"},
                {
                    "x": centers,
                    "y": slope * centers + intercept,
                    "label": "fit",
                    "markers": "line",
                },
            ],
            x_axis={"label": "Total energy (eV)"},
            y_axis={"label": f"ln(P({TEMP_LOW} K) / P({TEMP_HIGH} K))"},
        )
    return mv.widget_grid(histograms | log_ratios)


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
    save(plot_ke_distribution(integrators), f"{ensemble.lower()}_ke_quick")
    save(plot_ensemble_check(integrators), f"{ensemble.lower()}_ens_quick")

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

panels = {
    name: mv.histogram(
        {f"P={p_bar} bar": load(label)["volumes"] for p_bar, label in runs},
        bins=53,
        normalize="density",
        x_axis={"label": f"Volume at {TEMP_HIGH} K (Å³)"},
        y_axis={"label": "Probability density (1/Å³)"},
    )
    for name, runs in sweeps.items()
}
save(mv.widget_grid(panels), "npt_volume_quick")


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
