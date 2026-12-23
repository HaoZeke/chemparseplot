import logging
import os
import typing
from collections.abc import Iterator

import ase
import ase.io as aseio
import h5py
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.nwchem import NWChem
from ase.io.trajectory import Trajectory

log = logging.getLogger(__name__)

_DOUBLET_MULT = 2


def _h5_scalar(dataset) -> float:
    raw = np.asarray(dataset[()]).reshape(-1)
    if raw.size == 0 or not np.isfinite(raw[0]):
        msg = "HDF5 energy is missing or non-finite"
        raise ValueError(msg)
    return float(raw[0])


def _h5_forces(
    dataset, n_atoms: int | None = None, *, packed: bool = False
) -> np.ndarray:
    raw = np.asarray(dataset[()], dtype=float).reshape(-1)
    if n_atoms is not None:
        need = int(n_atoms) * 3
        if raw.size < need or (not packed and raw.size != need):
            msg = f"HDF5 gradients have {raw.size} values, need {need}"
            raise ValueError(msg)
        raw = raw[:need]
    elif raw.size % 3 != 0:
        msg = f"HDF5 gradient length {raw.size} is not divisible by 3"
        raise ValueError(msg)
    if raw.size == 0 or not np.isfinite(raw).all():
        msg = "HDF5 gradients are empty or non-finite"
        raise ValueError(msg)
    return raw.reshape(-1, 3) * -1.0


class HDF5CalculatorDimerMidpoint(Calculator):
    """ASE calculator reading energy/forces from an HDF5 dimer midpoint group.

    ```{versionadded} 0.0.3
    ```
    """

    implemented_properties: typing.ClassVar[list[str]] = ["energy", "forces"]

    def __init__(self, from_hdf5, natms, **kwargs):
        Calculator.__init__(self, **kwargs)
        # Reference to the HDF5 group or dataset
        self.from_hdf5 = from_hdf5
        self.natoms = natms

    def calculate(
        self,
        atoms=None,
        properties=None,
        system_changes=all_changes,
    ):
        if properties is None:
            properties = ["energy", "forces"]
        Calculator.calculate(self, atoms, properties, system_changes)

        # Access energy and gradients from the referenced HDF5 object.
        # Flatten before the atom cutoff: a 2-D slice would keep rows, not
        # the packed forward-dimer values.
        energy = _h5_scalar(self.from_hdf5["energy"])
        forces = _h5_forces(self.from_hdf5["gradients"], self.natoms, packed=True)
        if atoms is not None and len(forces) != len(atoms):
            msg = f"HDF5 forces ({len(forces)}) do not match atoms ({len(atoms)})"
            raise ValueError(msg)
        self.results["energy"] = energy
        self.results["forces"] = forces


class HDF5Calculator(Calculator):
    """ASE calculator reading energy/forces from an HDF5 group.

    ```{versionadded} 0.0.3
    ```
    """

    implemented_properties: typing.ClassVar[list[str]] = ["energy", "forces"]

    def __init__(self, from_hdf5, **kwargs):
        Calculator.__init__(self, **kwargs)
        # Reference to the HDF5 group or dataset
        self.from_hdf5 = from_hdf5

    def calculate(
        self,
        atoms=None,
        properties=None,
        system_changes=all_changes,
    ):
        if properties is None:
            properties = ["energy", "forces"]
        Calculator.calculate(self, atoms, properties, system_changes)

        energy = _h5_scalar(self.from_hdf5["energy"])
        forces = _h5_forces(self.from_hdf5["gradients"])
        if atoms is not None and len(forces) != len(atoms):
            msg = f"HDF5 forces ({len(forces)}) do not match atoms ({len(atoms)})"
            raise ValueError(msg)
        self.results["energy"] = float(energy)
        self.results["forces"] = forces


def get_atoms_from_hdf5(
    template_atoms: ase.Atoms,
    hdf5_group: h5py.Group,
) -> ase.Atoms:
    """Create an ASE Atoms object from a template and HDF5 group.

    Contains optimization data.

    ```{versionadded} 0.0.3
    ```

    Args:
        template_atoms (ase.Atoms): The template ASE Atoms
            object (initial structure).
        hdf5_group (h5py.Group): The HDF5 group containing
            'energy', 'gradients', and 'positions' datasets.

    Returns:
        ase.Atoms: An ASE Atoms object with positions, energy,
            and forces from the HDF5 group.
    """

    atoms = template_atoms.copy()
    calculator = HDF5Calculator(from_hdf5=hdf5_group)
    atoms.calc = calculator
    atoms.set_positions(hdf5_group["positions"][()].reshape(-1, 3))
    return atoms


def _open_run(hdf5_file: str) -> h5py.File | None:
    """Open a record for reading, or log why it cannot be read."""
    try:
        return h5py.File(hdf5_file, "r")
    except FileNotFoundError:
        log.error("HDF5 file '%s' not found.", hdf5_file)
    except Exception as e:
        log.error("Error opening HDF5 file: %s", e)
    return None


def _initial_structure(path: str) -> ase.Atoms | None:
    """Read the initial structure, or log why it cannot be read."""
    try:
        return aseio.read(path)
    except FileNotFoundError:
        log.error("Initial structure file '%s' not found.", path)
    except Exception as e:
        log.error("Error reading initial structure file: %s", e)
    return None


def _ordered_keys(run: h5py.File, name: str) -> list[str]:
    """The keys of a loop in the order of their number."""
    keys = [str(number) for number in sorted(int(key) for key in run[name])]
    log.info("Available %s keys: %s", name, keys)
    return keys


def _evaluated_steps(
    loop: h5py.Group, keys: list[str], init: ase.Atoms
) -> Iterator[tuple[str, ase.Atoms]]:
    """The steps with a stored energy and gradient, and their structures."""
    for key in keys:
        try:
            atoms = get_atoms_from_hdf5(init, loop[key])
            # The calculator reads the record now, while it is open.
            atoms.get_potential_energy()
        except KeyError as e:
            log.warning("Skipping key %s due to missing data: %s", key, e)
        except Exception as e:
            log.error("Error processing key %s: %s", key, e)
        else:
            yield key, atoms


def create_geom_traj_from_hdf5(
    hdf5_file: str,
    output_traj_file: str,
    initial_structure_file: str,
    outer_loop_group_name: str = "outer_loop",
):
    """
    Creates an ASE trajectory file from an HDF5 file containing optimization
    data. This only outputs the geometry steps after the initial rotations.

    ```{versionadded} 0.0.3
    ```

    Generally this is what you want to see for checking the change in geometry
    along the run. There are initial rotations and 2 additional calls (one in
    the beginning and one at the end) which are not accounted for here.

    Args:
        hdf5_file (str): Path to the HDF5 file.
        output_traj_file (str): Path to the output trajectory file (e.g.,
        'gprd_run.traj').
        initial_structure_file (str): Path to the file containing
            the initial structure (e.g., 'pos.con').
        outer_loop_group_name (str, optional): Name of the group
            containing outer loop data. Defaults to
            "outer_loop".
    """

    run = _open_run(hdf5_file)
    if run is None:
        return
    with run:
        keys = _ordered_keys(run, outer_loop_group_name)
        init = _initial_structure(initial_structure_file)
        if init is None:
            return
        with Trajectory(output_traj_file, "w") as traj:
            for _, atoms in _evaluated_steps(run[outer_loop_group_name], keys, init):
                traj.write(atoms)
    log.info(
        "Trajectory file '%s' created successfully.",
        output_traj_file,
    )


def create_nwchem_trajectory(
    template_atoms: ase.Atoms,
    hdf5_file: str,
    output_traj_file: str,
    mult=1,
    outer_loop_group_name: str = "outer_loop",
):
    """Create an ASE trajectory with NWChem energies and forces.

    Positions are taken from an HDF5 file.

    ```{versionadded} 0.0.3
    ```

    Args:
        template_atoms (ase.Atoms): The template ASE Atoms
            object (initial structure).
        hdf5_file (str): Path to the HDF5 file containing
            positions.
        output_traj_file (str): Path to the output trajectory
            file (e.g., 'nwchem_run.traj').
        outer_loop_group_name (str, optional): Name of the
            group containing outer loop data.
            Defaults to "outer_loop".
    """

    run = _open_run(hdf5_file)
    if run is None:
        return
    with run:
        keys = _ordered_keys(run, outer_loop_group_name)
        nwchem_path = os.environ["NWCHEM_COMMAND"]
        nwchem_kwargs = {
            "command": f"{nwchem_path} PREFIX.nwi > PREFIX.nwo",  # codespell:ignore nwo
            "memory": "2 gb",
            "scf": {
                "nopen": mult - 1,
                "thresh": 1e-8,
                "maxiter": 200,
            },
            "basis": "3-21G",
            "task": "gradient",
        }
        if mult == _DOUBLET_MULT:
            nwchem_kwargs["scf"]["uhf"] = None  # switch to unrestricted calculation

        with Trajectory(output_traj_file, "w") as traj:
            for key in keys:
                atoms = template_atoms.copy()
                try:
                    positions = run[outer_loop_group_name][key]["positions"][()]
                except KeyError as e:
                    log.warning("Skipping key %s due to missing data: %s", key, e)
                    continue
                atoms.positions = positions.reshape(-1, 3)
                atoms.calc = NWChem(**nwchem_kwargs)
                log.info("Calculating for %s", key)
                atoms.get_potential_energy()
                traj.write(atoms)
    log.info(
        "NWChem trajectory file '%s' created successfully.",
        output_traj_file,
    )


def create_full_traj_from_hdf5(
    hdf5_file: str,
    output_traj_file: str,
    initial_structure_file: str,
    outer_loop_group_name: str = "outer_loop",
    inner_loop_group_name: str = "initial_rotations",
):
    """Create an ASE trajectory from an HDF5 optimization file.

    Includes **estimated points** for the initial rotations
    and the endpoints.

    ```{versionadded} 0.0.3
    ```

    These are correct (correspond to the actual counts) but
    is slightly convoluted, since the HDF5 contains both the
    midpoint and the "forward dimer". Instead, the length of
    the inner rotations keys is the number of (0 energy)
    points added to the trajectory. This again makes
    intuitive sense, since we have the Elvl cutoff in the
    GPRD as well.

    Args:
        hdf5_file (str): Path to the HDF5 file.
        output_traj_file (str): Path to the output trajectory
            file (e.g., 'gprd_run.traj').
        initial_structure_file (str): Path to the file
            containing the initial structure
            (e.g., 'pos.con').
        outer_loop_group_name (str, optional): Name of the
            group containing outer loop data.
            Defaults to "outer_loop".
    """

    run = _open_run(hdf5_file)
    if run is None:
        return
    with run:
        outer_keys = _ordered_keys(run, outer_loop_group_name)
        inner_keys = _ordered_keys(run, inner_loop_group_name)
        init = _initial_structure(initial_structure_file)
        if init is None:
            return
        with Trajectory(output_traj_file, "w") as traj:
            # The first midpoint was evaluated once more before the rotations.
            for key in inner_keys[:1] + inner_keys:
                rotation = run[inner_loop_group_name][key]
                atoms = init.copy()
                atoms.calc = HDF5CalculatorDimerMidpoint(
                    from_hdf5=rotation, natms=len(atoms)
                )
                atoms.set_positions(
                    rotation["positions"][: len(atoms) * 3].reshape(-1, 3)
                )
                # The calculator reads the record now, while it is open.
                atoms.get_potential_energy()
                traj.write(atoms)
            for key, atoms in _evaluated_steps(
                run[outer_loop_group_name], outer_keys, init
            ):
                traj.write(atoms)
                # A finished run evaluated its last step once more.
                if key == outer_keys[-1]:
                    traj.write(atoms)
    log.info(
        "Trajectory file '%s' created successfully.",
        output_traj_file,
    )
