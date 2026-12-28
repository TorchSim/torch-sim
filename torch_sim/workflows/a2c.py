"""Generate random packed structures, and crystallize subcells of amorphous ones.

Ported from https://github.com/jax-md/jax-md/tree/main/jax_md/a2c.
"""

# ruff: noqa: T201
import itertools
import warnings
from collections.abc import Sequence

import numpy as np
import torch
from pymatgen.core import Composition, Element, Species

import torch_sim as ts
from torch_sim import transforms
from torch_sim._duecredit import dcite
from torch_sim.models.interface import ModelInterface
from torch_sim.models.soft_sphere import SoftSphereModel, SoftSphereMultiModel
from torch_sim.optimizers import FireState
from torch_sim.quantities import calc_pressure


def min_distance(
    positions: torch.Tensor,
    cell: torch.Tensor,
) -> torch.Tensor:
    """The smallest periodic distance between two different atoms.

    Args:
        positions: Atomic positions [n_atoms, 3]
        cell: Unit cell [3, 3] with lattice vectors as columns

    Returns:
        torch.Tensor: Scalar distance, zero if two atoms are at the same position
    """
    _, distances = transforms.get_pair_displacements(
        positions=positions, cell=cell, pbc=True
    )
    return distances.min()


def get_diameter(composition: Composition) -> float:
    """Estimate the closest approach of two atoms from element radii.

    Args:
        composition (Composition): Elements to consider

    Returns:
        float: Smallest sum of the ionic radii of two elements in Å, or for a single
            element, twice its metallic radius if it is a metal, else its atomic one

    Examples:
        >>> from pymatgen.core import Composition
        >>> print(f"{get_diameter(Composition('Cu')):.2f}")
        2.56
    """
    elements = composition.elements
    if len(elements) > 1:  # smallest sum of ionic radii of any pair of elements
        return float(
            min(
                _radius(elem1, "average_ionic_radius")
                + _radius(elem2, "average_ionic_radius")
                for elem1, elem2 in itertools.combinations(elements, 2)
            )
        )
    return _pair_diameter(elements[0], elements[0])


def _radius(elem: Element | Species, kind: str) -> float:
    """Radius of an element, of another kind if pymatgen lacks the given one.

    Tin, lead and bismuth have no metallic radius, helium, neon and krypton only a
    calculated one.
    """
    kinds = (kind, "atomic_radius", "average_ionic_radius", "atomic_radius_calculated")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "No data available")
        for name in kinds:
            if radius := getattr(elem, name):
                return float(radius)
    raise ValueError(f"pymatgen has no radius for {elem}, give the diameter instead")


def _pair_diameter(elem1: Element | Species, elem2: Element | Species) -> float:
    """Sum of the metallic radii of two metals, else of the atomic (or ionic) radii."""
    is_metallic = elem1.is_metal and elem2.is_metal
    kind = "metallic_radius" if is_metallic else "atomic_radius"
    return _radius(elem1, kind) + _radius(elem2, kind)


def get_diameter_matrix(
    composition: Composition,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Estimate the closest approach of the atoms of each pair of elements.

    Args:
        composition (Composition): Elements to consider
        device (torch.device | None): Device of the matrix. Defaults to the CPU.
        dtype (torch.dtype): Data type of the matrix. Defaults to torch.float32.

    Returns:
        torch.Tensor: Symmetric matrix [n_elements, n_elements] with the sum of the
            metallic radii of two metals and of the atomic radii of other pairs, in Å

    Examples:
        >>> from pymatgen.core import Composition
        >>> print(get_diameter_matrix(Composition("Fe2O3")))
        tensor([[2.5200, 2.0000],
                [2.0000, 1.2000]])
    """
    elements = composition.elements
    return torch.tensor(
        [[_pair_diameter(elem1, elem2) for elem2 in elements] for elem1 in elements],
        dtype=dtype,
        device=device,
    )


@dcite("10.48550/arXiv.1912.04232", "JAX MD, which this is ported from")
def random_packed_structure(
    composition: Composition,
    cell: torch.Tensor,
    *,
    seed: int | None = 42,
    diameter: float | None = None,
    auto_diameter: bool = False,
    max_steps: int = 100,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[FireState, list[np.ndarray]]:
    """Place atoms at random in a cell and push overlapping ones apart.

    The overlaps relax with FIRE in a soft-sphere potential.

    Args:
        composition: Number of atoms of each element, e.g. Fe80B20
        cell: Cell [3, 3] with lattice vectors as columns, in Å
        seed: Random seed. None draws from torch's global generator.
        diameter: Distance in Å below which atoms overlap
        auto_diameter: Whether to estimate the diameter with :func:`get_diameter`
        max_steps: Maximum number of FIRE steps. Stops early once no atoms are closer
            than 95% of the diameter.
        device: Device of the calculation
        dtype: Data type of the calculation

    Returns:
        The final FireState and a list of the positions before each FIRE step

    Raises:
        ValueError: If neither diameter nor auto_diameter is given
    """
    if diameter is None and not auto_diameter:
        raise ValueError("random_packed_structure needs diameter or auto_diameter=True")
    # Extract number of atoms for each element from composition
    element_counts = [int(i) for i in composition.as_dict().values()]

    generator = None if seed is None else torch.Generator(device).manual_seed(seed)

    log = []
    # Generate initial random positions in fractional coordinates
    N_atoms = sum(element_counts)
    positions = torch.rand((N_atoms, 3), device=device, dtype=dtype, generator=generator)

    # Calculate appropriate diameter if auto_diameter is enabled
    if auto_diameter:
        diameter = get_diameter(composition)
        print(f"Using random pack diameter of {diameter}")

    # Perform overlap minimization if diameter is specified
    if diameter is not None:
        print("Reduce atom overlap using the soft_sphere potential")
        # Convert fractional to cartesian coordinates
        positions_cart = positions @ cell.mT

        # Initialize soft sphere potential calculator
        model = SoftSphereModel(
            sigma=diameter,
            device=device,
            dtype=dtype,
            compute_forces=True,
        )

        # Dummy atomic numbers
        atomic_numbers = torch.ones(N_atoms, device=device, dtype=torch.int)

        # Set up FIRE optimizer with unit masses
        state = ts.SimState(
            positions=positions_cart,
            masses=torch.ones(N_atoms, device=device, dtype=dtype),
            atomic_numbers=atomic_numbers,
            cell=cell,
            pbc=True,
        )
        state = ts.fire_init(state, model)
        print(f"Initial energy: {state.energy.item():.4f}")
        # Run FIRE optimization until convergence or max iterations
        for _step in range(max_steps):
            # Check if minimum distance criterion is met (95% of target diameter)
            if min_distance(state.positions, cell) > diameter * 0.95:
                break

            log.append(state.positions.detach().cpu().numpy())

            state = ts.fire_step(state, model)

        print(f"Final energy: {state.energy.item():.4f}")

    return state, log


def random_packed_structure_multi(
    composition: Composition,
    cell: torch.Tensor,
    *,
    seed: int | None = 42,
    diameter_matrix: torch.Tensor | None = None,
    auto_diameter: bool = False,
    max_steps: int = 100,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> FireState:
    """Like :func:`random_packed_structure`, with a diameter for each pair of elements.

    Args:
        composition: Number of atoms of each element, e.g. Fe80B20
        cell: Cell [3, 3] with lattice vectors as columns, in Å
        seed: Random seed. None draws from torch's global generator.
        diameter_matrix: Symmetric matrix [n_species, n_species] of the distances in Å
            below which atoms overlap
        auto_diameter: Whether to estimate them with :func:`get_diameter_matrix`
        max_steps: Maximum number of FIRE steps. Stops early once no atoms are closer
            than 95% of the smallest diameter.
        device: Device of the calculation
        dtype: Data type of the calculation

    Returns:
        FireState: The final state

    Raises:
        ValueError: If neither diameter_matrix nor auto_diameter is given
    """
    if diameter_matrix is None and not auto_diameter:
        raise ValueError(
            "random_packed_structure_multi needs diameter_matrix or auto_diameter=True"
        )
    # Extract element information from composition into a robust dictionary format
    element_dict = composition.as_dict()
    element_symbols = list(element_dict)  # Get unique elements
    element_counts = [int(element_dict[el]) for el in element_symbols]

    # Create species indices tensor mapping each atom to its species type
    # e.g. for Fe80B20: [0,0,...,0,1,1,...,1] where 0=Fe, 1=B
    species_idx = torch.tensor(
        [idx for idx, count in enumerate(element_counts) for _ in range(count)],
        device=device,
    )

    # Calculate total atoms and number of unique species
    N_atoms = sum(element_counts)
    print(f"Creating structure with {N_atoms} atoms: {element_dict}")

    generator = None if seed is None else torch.Generator(device).manual_seed(seed)

    # Generate initial random positions in fractional coordinates [0,1]
    positions = torch.rand((N_atoms, 3), device=device, dtype=dtype, generator=generator)

    # If auto_diameter enabled, calculate species-specific diameter matrix
    if auto_diameter:
        diameter_matrix = get_diameter_matrix(composition, device=device, dtype=dtype)
        print(
            f"Using random pack diameter matrix:\n"
            f"{diameter_matrix.detach().cpu().numpy()}"
        )

    # Perform overlap minimization if diameter matrix is specified
    if diameter_matrix is not None:
        print("Reduce atom overlap using the soft_sphere potential")
        # Convert fractional to cartesian coordinates
        positions_cart = positions @ cell.mT

        model = SoftSphereMultiModel(
            atomic_numbers=species_idx,
            sigma_matrix=diameter_matrix,
            device=device,
            dtype=dtype,
            compute_forces=True,
        )

        state_dict = ts.SimState(
            positions=positions_cart,
            masses=torch.ones(N_atoms, device=device, dtype=dtype),
            atomic_numbers=species_idx,  # species indices used as atomic_numbers
            cell=cell,
            pbc=True,
        )
        # Set up FIRE optimizer with unit masses for all atoms
        state = ts.fire_init(state_dict, model)
        print(f"Initial energy: {state.energy.item():.4f}")
        # Run FIRE optimization until convergence or max iterations
        for _step in range(max_steps):
            # Check if minimum distance criterion is met (95% of smallest target diameter)
            min_dist = min_distance(state.positions, cell)
            if min_dist > diameter_matrix.min() * 0.95:
                break
            state = ts.fire_step(state, model)
        print(f"Final energy: {state.energy.item():.4f}")

    return state


def valid_subcell(
    positions: torch.Tensor,
    cell: torch.Tensor,
    initial_energy: float,
    final_energy: float,
    e_tol: float = 0.001,
    e_form_lower_limit: float = -5.0,
    fe_upper_limit: float = 0.0,
    fusion_distance: float = 1.5,
) -> bool:
    """Whether a subcell relaxed to a plausible structure.

    Args:
        positions: Atomic positions [n_atoms, 3]
        cell: Unit cell [3, 3] with lattice vectors as columns
        initial_energy: Formation energy before the relaxation, in eV/atom
        final_energy: Formation energy after the relaxation, in eV/atom
        e_tol: Tolerance of the energy comparisons, in eV/atom
        e_form_lower_limit: Lowest formation energy to accept, in eV/atom
        fe_upper_limit: Highest formation energy to accept, in eV/atom
        fusion_distance: Smallest distance between two atoms to accept, in Å

    Returns:
        bool: Whether the energy is within its limits and didn't rise, and no atoms fused
    """
    # Check if formation energy is unphysically negative
    if final_energy < e_form_lower_limit:
        return False

    # Relaxation must not raise the energy beyond numerical noise
    if final_energy > initial_energy + e_tol:
        return False

    # Check if final energy is low enough to indicate good convergence
    if not (final_energy <= fe_upper_limit + e_tol):
        return False

    # Check minimum interatomic distances to detect atomic fusion
    # Uses periodic boundary conditions via min_distance function
    min_dist = min_distance(positions, cell)
    if min_dist < fusion_distance:
        print("Bad structure! Fusion found.")
        return False

    # Structure passed all validation checks
    return True


@dcite("10.1038/s43588-024-00752-y", "Amorphous-to-crystalline (a2c) workflow")
@dcite("10.48550/arXiv.1912.04232", "JAX MD, which this is ported from")
def get_subcells_to_crystallize(
    fractional_positions: torch.Tensor,
    species: list[str],
    d_frac: float = 0.05,
    n_min: int = 1,
    n_max: int = 48,
    restrict_to_compositions: Sequence[str] | None = None,
    max_coeff: int | None = None,
    elements: Sequence[str] | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Cut a large, e.g. amorphous, structure into overlapping subcells on a grid.

    Args:
        fractional_positions: Fractional positions [n_atoms, 3]
        species: Element symbol of each atom
        d_frac: Grid spacing in fractional coordinates. Smaller values give more
            overlapping subcells.
        n_min: Minimum number of atoms of a subcell
        n_max: Maximum number of atoms of a subcell
        restrict_to_compositions: Formulas to accept, e.g. ["AB", "AB2"]. Defaults to all.
        max_coeff: Accept all formulas of ``elements`` up to this stoichiometric
            coefficient too, e.g. 2 for AB2 but not AB3
        elements: Elements to combine, required with ``max_coeff``

    Returns:
        list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]: The atom indices of each
            subcell, and its lower and upper bounds in fractional coordinates [3]
    """
    if not 0 < d_frac <= 1:
        raise ValueError(f"{d_frac=} must be in (0, 1]")

    # Get device and dtype from input tensors for consistency
    device = fractional_positions.device
    dtype = fractional_positions.dtype

    # Convert species list to numpy array for easier composition handling
    species_array = np.array(species)

    if restrict_to_compositions is not None and restrict_to_compositions:
        restrict_to_compositions: set[str] = {
            Composition(comp).reduced_formula for comp in restrict_to_compositions
        }
    else:
        restrict_to_compositions: set[str] = set()

    # Generate allowed stoichiometries if max_coeff is specified
    if max_coeff is not None:
        if elements is None:
            raise ValueError("elements must be provided when max_coeff is specified")
        # Generate all possible stoichiometry combinations up to max_coeff
        stoichs = list(itertools.product(range(max_coeff + 1), repeat=len(elements)))
        stoichs.pop(0)  # Remove the empty composition (0,0,...)
        # Convert stoichiometries to composition formulas
        for stoich in stoichs:
            comp = dict(zip(elements, stoich, strict=True))
            restrict_to_compositions.add(Composition.from_dict(comp).reduced_formula)

    # Create orthorhombic grid for systematic subcell generation
    bins = int(1 / d_frac)
    grid = torch.linspace(0, 1, bins + 1, device=device, dtype=dtype)
    # A subcell is an interval between two grid points along each axis
    lower, upper = torch.triu_indices(bins, bins, device=device)
    upper = upper + 1
    axes = fractional_positions.T[:, None]
    # Whether each atom is in each interval, shape (3, n_intervals, n_atoms)
    inside = (axes >= grid[lower][:, None]) & (axes <= grid[upper][:, None])

    # Count the atoms of every subcell, one interval along x at a time to save memory
    kept = []
    for x_idx, inside_x in enumerate(inside[0]):
        counts = (inside_x & inside[1]).to(dtype) @ inside[2].T.to(dtype)
        y_idx, z_idx = torch.where((counts >= n_min) & (counts <= n_max))
        kept.append(torch.stack([torch.full_like(y_idx, x_idx), y_idx, z_idx], dim=1))
    intervals = torch.cat(kept)
    # Order by the lower corner, then by the upper one
    corners = torch.cat([lower[intervals], upper[intervals]], dim=1)
    place_values = (bins + 1) ** torch.arange(5, -1, -1, device=device)
    intervals = intervals[torch.argsort((corners * place_values).sum(dim=1))]

    candidates: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for row in range(len(intervals)):  # iterating makes tensors of all rows first
        interval = intervals[row]
        x_idx, y_idx, z_idx = interval
        ids = torch.where(inside[0, x_idx] & inside[1, y_idx] & inside[2, z_idx])[0]
        if restrict_to_compositions:
            subcell_comp = Composition("".join(species_array[ids.cpu().numpy()]))
            if subcell_comp.reduced_formula not in restrict_to_compositions:
                continue
        candidates.append((ids, grid[lower[interval]], grid[upper[interval]]))

    return candidates


def subcells_to_structures(
    candidates: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    fractional_positions: torch.Tensor,
    cell: torch.Tensor,
    species: list[str],
) -> list[tuple[torch.Tensor, torch.Tensor, list[str]]]:
    """Convert subcell candidates to structure tuples.

    Args:
        candidates: List of (ids, lower_bound, upper_bound)
        tuples from get_subcells_to_crystallize
        fractional_positions: Fractional coordinates of atoms
        cell: Unit cell tensor
        species: List of atomic species symbols

    Returns:
        list[tuple[torch.Tensor, torch.Tensor, list[str]]]: Each tuple contains:
            - fractional_positions: Fractional coordinates of atoms
            - cell: Unit cell tensor
            - species: atomic species symbols
    """
    list_subcells = []
    for ids, lower_bound, upper_bound in candidates:
        # Get positions of atoms in this subcell
        pos = fractional_positions[ids]

        # Shift positions to start from origin
        new_frac_pos = pos - lower_bound

        # Scale positions to [0,1] range
        new_frac_pos = new_frac_pos / (upper_bound - lower_bound)

        # Calculate new cell parameters
        new_cell = cell * (upper_bound - lower_bound).unsqueeze(0)

        # Get species for these atoms and convert tensor indices to list/numpy array
        # before indexing species list
        subcell_species = [species[int(i)] for i in ids.detach().cpu().numpy()]

        list_subcells.append((new_frac_pos, new_cell, subcell_species))

    return list_subcells


def get_target_temperature(
    step: int, equi_steps: int, cool_steps: int, T_high: float, T_low: float
) -> float:
    """Calculate temperature at each step of a melt-quench-equilibrate profile.

    Args:
        step: Current simulation step
        equi_steps: Number of equilibration steps at high temperature
        cool_steps: Number of cooling steps
        T_high: Initial high temperature in Kelvin
        T_low: Final low temperature in Kelvin

    Returns:
        float: Temperature
    """
    if step < equi_steps:
        return T_high
    if step < cool_steps + equi_steps:
        # Linear cooling
        cooling_fraction = 1.0 - (step - equi_steps) / cool_steps
        return T_low + (T_high - T_low) * cooling_fraction
    return T_low


def get_relaxed_structure(
    state: ts.SimState,
    model: ModelInterface,
    max_steps: int = 200,
    *,
    cell_filter: ts.CellFilter | None = None,
    verbose: bool = True,
) -> tuple[FireState, dict[str, torch.Tensor], list[float], list[float]]:
    """Relax atomic positions, and cells with a cell filter, for max_steps FIRE steps.

    Args:
        state: State containing positions, cell and atomic numbers
        model: Model to compute energies, forces, and stresses
        max_steps: Number of FIRE steps. Defaults to 200.
        cell_filter: How to relax the cells too, e.g. ``ts.CellFilter.frechet``.
            Defaults to None, which keeps them fixed.
        verbose: Whether to print initial and final energy and pressure. Defaults to True.

    Returns:
        The final state, the energy and, with a cell filter, the stress before each step,
        and the final energies in eV and pressures in eV/Å³ per system
    """
    device, dtype = model.device, model.dtype
    logger = {
        "energy": torch.zeros((max_steps, state.n_systems), device=device, dtype=dtype)
    }
    if cell_filter is not None:
        logger["stress"] = torch.zeros(
            (max_steps, state.n_systems, 3, 3), device=device, dtype=dtype
        )

    def energies_and_pressures(state: ts.SimState) -> tuple[list[float], list[float]]:
        results = model(state)
        energies = [e.item() for e in results["energy"]]
        pressures = [
            p.item() for p in calc_pressure(results["stress"], 0.0, state.volume)
        ]
        return energies, pressures

    if verbose:
        init_energy, init_pressure = energies_and_pressures(state)
        message = f"Initial energy: {[f'{e:.4f}' for e in init_energy]} eV"
        if cell_filter is not None:
            message += f", Initial pressure: {[f'{p:.4f}' for p in init_pressure]} eV/A^3"
        print(message)

    state = ts.fire_init(state=state, model=model, cell_filter=cell_filter)
    for step in range(max_steps):
        for key, values in logger.items():
            values[step] = getattr(state, key)
        state = ts.fire_step(state=state, model=model)

    final_energy, final_pressure = energies_and_pressures(state)
    if verbose:
        print(
            f"Final energy: {[f'{e:.4f}' for e in final_energy]} eV, "
            f"Final pressure: {[f'{p:.4f}' for p in final_pressure]} eV/A^3"
        )
    return state, logger, final_energy, final_pressure
