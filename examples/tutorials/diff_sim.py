# %%
# /// script
# dependencies = ["matplotlib",]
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
import typing
import torch
import matplotlib.pyplot as plt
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
from torch._functorch import config

config.donated_buffer = False  # ty: ignore[invalid-assignment]  # torch types it Literal[True]


# %%
def finalize_plot(shape: tuple[int, int] = (1, 1)) -> None:
    """Finalize the plot by setting the size and layout."""
    plt.gcf().set_size_inches(
        shape[0] * 1.5 * plt.gcf().get_size_inches()[1],
        shape[1] * 1.5 * plt.gcf().get_size_inches()[1],
    )
    plt.tight_layout()


def draw_system(
    R: torch.Tensor, box_size: float, marker_size: float, color: list[float] | None = None
) -> None:
    """Draw a system of particles on the plot."""
    if color is None:
        color = [64 / 256] * 3
    ms = marker_size / box_size

    positions = torch.as_tensor(R).detach().cpu()
    x_coords = positions[:, 0].numpy()
    y_coords = positions[:, 1].numpy()

    for x_offset, y_offset in (
        (0.0, 0.0),
        (box_size, 0.0),
        (0.0, box_size),
        (box_size, box_size),
        (-box_size, 0.0),
        (0.0, -box_size),
        (-box_size, -box_size),
    ):
        plt.plot(
            x_coords + x_offset,
            y_coords + y_offset,
            linestyle="none",
            markeredgewidth=3,
            marker="o",
            markersize=float(ms),
            color=color,
            fillstyle="none",
        )

    plt.xlim((0, box_size))
    plt.ylim((0, box_size))
    plt.axis("off")
    plt.gca().set_facecolor((1, 1, 1))


def draw_raft(
    positions: torch.Tensor,
    box_size: torch.Tensor,
    diameter: float,
    marker_size: float,
    color: list[float] | None = None,
) -> None:
    """Draw the small (A) and large (B) bubbles of a raft at their relative sizes."""
    draw_system(positions[:N_2], float(box_size), diameter * marker_size, color)
    draw_system(positions[N_2:], float(box_size), marker_size, color)


def plot_mean_std(values: torch.Tensor, ylabel: str) -> None:
    """Plot the mean and standard deviation over seeds against the diameter."""
    mean, std = values.mean(dim=1), values.std(dim=1)
    plt.plot(diameters, mean, linewidth=3)
    plt.fill_between(diameters, mean + std, mean - std, alpha=0.4)
    plt.xlim((0.4, 1.0))
    plt.xlabel(r"$D$", fontsize=20)
    plt.ylabel(ylabel, fontsize=20)


# %% [markdown]
"""
## Soft Sphere potential

We will use the soft sphere potential as our model.

$$
U(r_{ij}) = \begin{cases}
    \left(1 - \frac{r_{ij}}{\sigma_{ij}}\right)^2 & \text{if } r_{ij} < \sigma_{ij} \\
    0 & \text{if } r_{ij} \geq \sigma_{ij}
\end{cases}
$$
"""
# %%
plt.gca().axhline(y=0, color="k")
plt.xlim((0, 1.5))
plt.ylim((-0.2, 0.8))

dr = torch.linspace(0, 3.0, 80)
_z = torch.zeros_like(dr, dtype=torch.long)
plt.plot(dr, soft_sphere_pair(dr, _z, _z, sigma=1), "b-", linewidth=3)
plt.fill_between(dr, soft_sphere_pair(dr, _z, _z), alpha=0.4)

plt.xlabel(r"$r$", fontsize=20)
plt.ylabel(r"$U(r)$", fontsize=20)

plt.show()

# %% [markdown]
"""
## Setup the simulation environment.
"""


# %%
def box_size_at_number_density(
    particle_count: int, number_density: torch.Tensor
) -> torch.Tensor:
    return (particle_count / number_density) ** 0.5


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
markersize = 260


# %%
def relax(
    diameter: torch.Tensor,
    positions: torch.Tensor,
    n_steps: int,
    *,
    compile_model: bool = False,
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
    if compile_model:
        # Use aot_eager backend as Inductor has issues with scatter operations (index_add/scatter_add)
        model = typing.cast(
            SoftSphereMultiModel, torch.compile(model, backend="aot_eager")
        )
    state = SimState(
        positions=positions,
        masses=torch.ones(N),
        cell=(torch.eye(3) * box_size).unsqueeze(0),
        pbc=True,
        atomic_numbers=species,
    )
    state = gradient_descent_init(state, model)
    for _ in range(n_steps):
        state = gradient_descent_step(state, model, pos_lr=0.1)
    return box_size, model(state)["energy"], state.positions


def simulation(
    diameter: torch.Tensor, seed: int = 42
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    box_size = box_size_at_packing_fraction(diameter, packing_fraction)
    positions = torch.rand(N, 3) * box_size
    return relax(diameter, positions, simulation_steps, compile_model=True)


# %% [markdown]
"""
## Packing at different diameters.
"""
# %%
plt.subplot(1, 2, 1)

box_size, raft_energy, bubble_positions = simulation(torch.tensor(1.0))
draw_raft(bubble_positions, box_size, 1.0, markersize)
finalize_plot((1, 1))

plt.subplot(1, 2, 2)

box_size, raft_energy, bubble_positions = simulation(torch.tensor(0.8))
draw_raft(bubble_positions, box_size, 0.8, markersize)
finalize_plot((2, 1))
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
    print(f"Finished simulation for diameter {d}, final energy: {raft_energy.detach()}")
# %%
plot_mean_std(raft_energy_tensor, r"$U$")
plt.show()
# %%
U_mean = raft_energy_tensor.mean(dim=1)
for i, d in enumerate(diameters):
    plt.subplot(2, 5, i + 1)
    c = min(1, max(0, (U_mean[i].item() - 0.4) * 4))
    draw_raft(
        bubble_positions_tensor[i, 0], box_size_tensor[i, 0], d.item(), 185, [c, 0, 1 - c]
    )

finalize_plot((2, 1))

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
plt.subplot(2, 1, 1)
plot_mean_std(dU_dD.detach(), r"$\langle{dU}/{dD}\rangle$")
plt.subplot(2, 1, 2)
plot_mean_std(raft_energy_tensor, r"$U$")

finalize_plot((1, 1))
