# %%
# /// script
# dependencies = [
#     "matterviz @ git+https://github.com/janosh/matterviz#subdirectory=extensions/python",
#     "torch_sim_atomistic",
# ]
# ///

# %% [markdown]
"""
# Differentiable Simulation

In this tutorial, we will explore how to use TorchSim to perform differentiable simulations.
This tutorial will reproduce the bubble raft example from [JAX-MD](https://github.com/jax-md/jax-md/blob/main/notebooks/meta_optimization.ipynb)
and perform meta-optimization to find the optimal diameter.
"""

# %%
import os
import matterviz as mv
import torch
from torch_sim.state import SimState
from torch_sim.models.soft_sphere import (
    SoftSphereMultiModel,
    soft_sphere_pair,
)
from torch_sim.neighbors import torch_nl_n2
from torch_sim.optimizers.gradient_descent import (
    gradient_descent_init,
    gradient_descent_step,
)


# %%
def draw_raft(
    positions: torch.Tensor,
    box_size: torch.Tensor,
    diameter: float,
    color: str = "gray",
    width: int = 300,
) -> mv.widgets.ScatterPlotWidget:
    """Draw the small (A) and large (B) bubbles of a raft, and their periodic images."""
    angles = torch.linspace(0, 2 * torch.pi, 33)
    circle = torch.stack([angles.cos(), angles.sin()], dim=1) / 2
    diameters = torch.tensor([diameter] * N_2 + [1.0] * N_2)
    box = float(box_size)
    shifts = box * torch.cartesian_prod(*[torch.tensor([-1.0, 0.0, 1.0])] * 2)
    centers = positions[:, None, :2].detach() % box + shifts
    outlines = centers[:, :, None] + diameters[:, None, None, None] * circle
    is_visible = ((centers > -0.5) & (centers < box + 0.5)).all(dim=2)
    points = outlines[is_visible].flatten(0, 1).double().round(decimals=3)
    x_vals, y_vals = points.T.tolist()
    axis = {"range": [0, box], "ticks": []}
    return mv.scatter_plot(
        [
            {
                "x": x_vals,
                "y": y_vals,
                "markers": "line",
                "line_style": {"color": color, "width": 2},
                "line_breaks": list(range(len(angles), len(x_vals), len(angles))),
            }
        ],
        x_axis=axis,
        y_axis=axis,
        display={"x_grid": False, "y_grid": False},
        padding={"t": 5, "b": 5, "l": 5, "r": 5},
        show_controls=False,
        css=f"width: {width}px; height: {width}px",
    )


def plot_mean_std(
    diameters: torch.Tensor, values: torch.Tensor, label: str
) -> mv.widgets.ScatterPlotWidget:
    """Plot the mean and standard deviation over seeds against the diameter."""
    mean, std = values.mean(dim=1).tolist(), values.std(dim=1).tolist()
    return mv.scatter_plot(
        [{"x": diameters.tolist(), "y": mean, "markers": "line"}],
        error_bands=[{"series": {"type": "series", "series_idx": 0}, "error": std}],
        x_axis={"label": "D"},
        y_axis={"label": label},
    )


# %% [markdown]
"""
## Soft Sphere potential

We will use the soft sphere potential as our model.

$$
U(r_{ij}) = \begin{cases}
    \frac{1}{2}\left(1 - \frac{r_{ij}}{\sigma_{ij}}\right)^2 & \text{if } r_{ij} < \sigma_{ij} \\
    0 & \text{if } r_{ij} \geq \sigma_{ij}
\end{cases}
$$
"""
# %%
dr = torch.linspace(0, 1.5, 80)
_z = torch.zeros_like(dr, dtype=torch.long)
mv.scatter_plot(
    [
        {
            "x": dr.tolist(),
            "y": soft_sphere_pair(dr, _z, _z, sigma=1).tolist(),
            "markers": "line",
        }
    ],
    fill_regions=[
        {"upper": {"type": "series", "series_idx": 0}, "lower": 0, "fill_opacity": 0.3}
    ],
    x_axis={"label": "r"},
    y_axis={"label": "U(r)"},
)

# %% [markdown]
"""
## Setup the simulation environment.
"""


# %%
def box_size_at_packing_fraction(
    diameter: torch.Tensor, packing_fraction: float
) -> torch.Tensor:
    bubble_volume = N_2 * torch.pi * (diameter**2 + 1) / 4
    return torch.sqrt(bubble_volume / packing_fraction)


def species_sigma(diameter: torch.Tensor) -> torch.Tensor:
    d_BB = torch.ones_like(diameter)
    d_AB = 0.5 * (diameter + 1)
    return torch.stack([diameter, d_AB, d_AB, d_BB]).reshape(2, 2)


N = 128
N_2 = N // 2
species = torch.tensor([0] * (N_2) + [1] * (N_2), dtype=torch.long)
SMOKE_TEST = os.getenv("CI") is not None  # shortens all runs in CI
simulation_steps = 30 if SMOKE_TEST else 1000
packing_fraction = 0.98


# %%
def relax(
    diameter: torch.Tensor,
    positions: torch.Tensor,
    n_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Relax a bubble raft with gradient descent, return box size, energy, positions."""
    box_size = box_size_at_packing_fraction(diameter, packing_fraction)
    model = SoftSphereMultiModel(
        atomic_numbers=species,
        sigma_matrix=species_sigma(diameter),
        dtype=torch.float32,
        neighbor_list_fn=torch_nl_n2,
        retain_graph=True,
    )
    state = SimState(
        positions=positions,
        masses=torch.ones(N),
        cell=(torch.eye(3) * box_size).unsqueeze(0),
        pbc=True,
        atomic_numbers=species,
    )
    state = gradient_descent_init(state, model, pos_lr=0.1)
    for _ in range(n_steps):
        state = gradient_descent_step(state, model)
    return box_size, model(state)["energy"], state.positions


def simulation(
    diameter: torch.Tensor, seed: int = 42
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    box_size = box_size_at_packing_fraction(diameter, packing_fraction)
    positions = torch.rand(N, 3) * box_size
    positions[:, 2] = 0  # the raft is two-dimensional
    return relax(diameter, positions, simulation_steps)


# %% [markdown]
"""
## Packing at different diameters.
"""
# %%
rafts = {}
for diameter in (1.0, 0.8):
    box_size, _, bubble_positions = simulation(torch.tensor(diameter))
    rafts[f"D = {diameter}"] = draw_raft(bubble_positions, box_size, diameter)
mv.widget_grid(rafts, n_cols=2)

# %% [markdown]
"""
## Forward simulation for different diameters and seeds.
"""
# %%
diameters = torch.linspace(0.4, 1.0, 4 if SMOKE_TEST else 10)
seeds = torch.arange(1, 3 if SMOKE_TEST else 6)
box_size_tensor = torch.zeros(len(diameters), len(seeds))
raft_energy_tensor = torch.zeros(len(diameters), len(seeds))
bubble_positions_tensor = torch.zeros(len(diameters), len(seeds), N, 3)
for i, d in enumerate(diameters):
    for j, s in enumerate(seeds):
        box_size, raft_energy, bubble_positions = simulation(d, s)
        box_size_tensor[i, j] = box_size
        raft_energy_tensor[i, j] = raft_energy.detach()
        bubble_positions_tensor[i, j] = bubble_positions
    print(f"Diameter {d:.2f}: mean final energy {raft_energy_tensor[i].mean():.4f}")
# %%
plot_mean_std(diameters, raft_energy_tensor, "U")
# %%
U_mean = raft_energy_tensor.mean(dim=1)
rafts = {}
for i, d in enumerate(diameters):
    red = round(255 * min(1, max(0, (U_mean[i].item() - 0.4) * 4)))  # high energy
    rafts[f"D = {d:.2f}"] = draw_raft(
        bubble_positions_tensor[i, 0],
        box_size_tensor[i, 0],
        d.item(),
        color=f"rgb({red}, 0, {255 - red})",
        width=130,
    )
mv.widget_grid(rafts, n_cols=5)

# %% [markdown]
"""
## Meta-optimization with differentiable simulation.
"""
# %%
short_simulation_steps = 10


def short_simulation(
    diameter: torch.Tensor, R: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    diameter = diameter.requires_grad_(True)
    _, energy, _ = relax(diameter, R, short_simulation_steps)
    (dU_dd,) = torch.autograd.grad(energy, diameter, create_graph=True)
    return energy, dU_dd


# %%
dU_dD = torch.zeros(len(diameters), len(seeds))
for i, d in enumerate(diameters):
    for j, s in enumerate(seeds):
        _, dU_dD[i, j] = short_simulation(d, bubble_positions_tensor[i, j])

# %%
plots = {
    "Gradient of the energy": plot_mean_std(diameters, dU_dD.detach(), "⟨dU/dD⟩"),
    "Energy": plot_mean_std(diameters, raft_energy_tensor, "U"),
}
mv.widget_grid(plots, n_cols=2)
