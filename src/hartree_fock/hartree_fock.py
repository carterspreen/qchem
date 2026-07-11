"""Minimal RHF/STO-3G calculation for H2.

This is deliberately written as one file for study. It implements only the
pieces needed for a closed-shell H2 calculation with s-type Gaussian basis
functions: one-electron integrals, two-electron repulsion integrals, and the
Roothaan SCF iteration.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, exp, pi, sqrt

import numpy as np


BOHR_PER_ANGSTROM = 1.8897259886

# STO-3G parameters for hydrogen 1s, from standard Pople basis data.
STO3G_H_EXPONENTS = np.array([3.42525091, 0.62391373, 0.16885540])
STO3G_H_COEFFICIENTS = np.array([0.15432897, 0.53532814, 0.44463454])


@dataclass(frozen=True)
class PrimitiveGaussian:
    """Normalized s-type primitive Gaussian."""

    exponent: float
    coefficient: float
    center: np.ndarray

    @property
    def norm(self) -> float:
        return (2.0 * self.exponent / pi) ** 0.75


def make_h_sto3g(center: np.ndarray) -> list[PrimitiveGaussian]:
    return [
        PrimitiveGaussian(float(alpha), float(coeff), center)
        for alpha, coeff in zip(STO3G_H_EXPONENTS, STO3G_H_COEFFICIENTS)
    ]


def squared_distance(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    return float(np.dot(diff, diff))


def gaussian_product_center(alpha: float, a: np.ndarray, beta: float, b: np.ndarray) -> np.ndarray:
    return (alpha * a + beta * b) / (alpha + beta)


def boys0(t: float) -> float:
    if t < 1.0e-8:
        return 1.0 - t / 3.0
    return 0.5 * sqrt(pi / t) * erf(sqrt(t))


def overlap_primitive(a: PrimitiveGaussian, b: PrimitiveGaussian) -> float:
    p = a.exponent + b.exponent
    reduced = a.exponent * b.exponent / p
    rab2 = squared_distance(a.center, b.center)
    return a.norm * b.norm * (pi / p) ** 1.5 * exp(-reduced * rab2)


def kinetic_primitive(a: PrimitiveGaussian, b: PrimitiveGaussian) -> float:
    p = a.exponent + b.exponent
    reduced = a.exponent * b.exponent / p
    rab2 = squared_distance(a.center, b.center)
    prefactor = reduced * (3.0 - 2.0 * reduced * rab2)
    return prefactor * overlap_primitive(a, b)


def nuclear_attraction_primitive(
    a: PrimitiveGaussian,
    b: PrimitiveGaussian,
    nucleus_center: np.ndarray,
    nucleus_charge: float,
) -> float:
    p = a.exponent + b.exponent
    reduced = a.exponent * b.exponent / p
    rab2 = squared_distance(a.center, b.center)
    product_center = gaussian_product_center(a.exponent, a.center, b.exponent, b.center)
    rpc2 = squared_distance(product_center, nucleus_center)
    return (
        -nucleus_charge
        * a.norm
        * b.norm
        * 2.0
        * pi
        / p
        * exp(-reduced * rab2)
        * boys0(p * rpc2)
    )


def electron_repulsion_primitive(
    a: PrimitiveGaussian,
    b: PrimitiveGaussian,
    c: PrimitiveGaussian,
    d: PrimitiveGaussian,
) -> float:
    p = a.exponent + b.exponent
    q = c.exponent + d.exponent
    reduced_ab = a.exponent * b.exponent / p
    reduced_cd = c.exponent * d.exponent / q
    rab2 = squared_distance(a.center, b.center)
    rcd2 = squared_distance(c.center, d.center)
    product_ab = gaussian_product_center(a.exponent, a.center, b.exponent, b.center)
    product_cd = gaussian_product_center(c.exponent, c.center, d.exponent, d.center)
    rpq2 = squared_distance(product_ab, product_cd)

    return (
        a.norm
        * b.norm
        * c.norm
        * d.norm
        * 2.0
        * pi**2.5
        / (p * q * sqrt(p + q))
        * exp(-reduced_ab * rab2 - reduced_cd * rcd2)
        * boys0(p * q / (p + q) * rpq2)
    )


def contracted_pair_integral(
    basis_i: list[PrimitiveGaussian],
    basis_j: list[PrimitiveGaussian],
    primitive_integral,
) -> float:
    value = 0.0
    for primitive_i in basis_i:
        for primitive_j in basis_j:
            value += (
                primitive_i.coefficient
                * primitive_j.coefficient
                * primitive_integral(primitive_i, primitive_j)
            )
    return value


def build_one_electron_integrals(
    basis: list[list[PrimitiveGaussian]],
    nuclei: list[tuple[float, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nbf = len(basis)
    overlap = np.zeros((nbf, nbf))
    kinetic = np.zeros((nbf, nbf))
    attraction = np.zeros((nbf, nbf))

    for i in range(nbf):
        for j in range(nbf):
            overlap[i, j] = contracted_pair_integral(basis[i], basis[j], overlap_primitive)
            kinetic[i, j] = contracted_pair_integral(basis[i], basis[j], kinetic_primitive)
            for charge, center in nuclei:
                attraction[i, j] += contracted_pair_integral(
                    basis[i],
                    basis[j],
                    lambda primitive_i, primitive_j, center=center, charge=charge: (
                        nuclear_attraction_primitive(primitive_i, primitive_j, center, charge)
                    ),
                )

    return overlap, kinetic, attraction


def build_electron_repulsion_tensor(basis: list[list[PrimitiveGaussian]]) -> np.ndarray:
    nbf = len(basis)
    eri = np.zeros((nbf, nbf, nbf, nbf))

    for i in range(nbf):
        for j in range(nbf):
            for k in range(nbf):
                for l in range(nbf):
                    value = 0.0
                    for primitive_i in basis[i]:
                        for primitive_j in basis[j]:
                            for primitive_k in basis[k]:
                                for primitive_l in basis[l]:
                                    value += (
                                        primitive_i.coefficient
                                        * primitive_j.coefficient
                                        * primitive_k.coefficient
                                        * primitive_l.coefficient
                                        * electron_repulsion_primitive(
                                            primitive_i,
                                            primitive_j,
                                            primitive_k,
                                            primitive_l,
                                        )
                                    )
                    eri[i, j, k, l] = value

    return eri


def symmetric_orthogonalizer(overlap: np.ndarray) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(overlap)
    return eigenvectors @ np.diag(eigenvalues ** -0.5) @ eigenvectors.T


def build_density(coefficients: np.ndarray, occupied_orbitals: int) -> np.ndarray:
    occupied_coefficients = coefficients[:, :occupied_orbitals]
    return 2.0 * occupied_coefficients @ occupied_coefficients.T


def build_fock(core_hamiltonian: np.ndarray, density: np.ndarray, eri: np.ndarray) -> np.ndarray:
    nbf = core_hamiltonian.shape[0]
    fock = core_hamiltonian.copy()

    for i in range(nbf):
        for j in range(nbf):
            for k in range(nbf):
                for l in range(nbf):
                    fock[i, j] += density[k, l] * (eri[i, j, k, l] - 0.5 * eri[i, k, j, l])

    return fock


def solve_roothaan(fock: np.ndarray, orthogonalizer: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    transformed_fock = orthogonalizer.T @ fock @ orthogonalizer
    orbital_energies, transformed_coefficients = np.linalg.eigh(transformed_fock)
    coefficients = orthogonalizer @ transformed_coefficients
    return orbital_energies, coefficients


def electronic_energy(density: np.ndarray, core_hamiltonian: np.ndarray, fock: np.ndarray) -> float:
    return 0.5 * float(np.sum(density * (core_hamiltonian + fock)))


def nuclear_repulsion(nuclei: list[tuple[float, np.ndarray]]) -> float:
    energy = 0.0
    for i, (charge_i, center_i) in enumerate(nuclei):
        for charge_j, center_j in nuclei[:i]:
            energy += charge_i * charge_j / sqrt(squared_distance(center_i, center_j))
    return energy


def rhf_h2(
    bond_length_angstrom: float = 0.7414,
    max_iterations: int = 50,
    energy_tolerance: float = 1.0e-10,
    density_tolerance: float = 1.0e-8,
) -> float:
    bond_length_bohr = bond_length_angstrom * BOHR_PER_ANGSTROM
    half_bond = 0.5 * bond_length_bohr
    h_left = np.array([0.0, 0.0, -half_bond])
    h_right = np.array([0.0, 0.0, half_bond])

    nuclei = [(1.0, h_left), (1.0, h_right)]
    basis = [make_h_sto3g(h_left), make_h_sto3g(h_right)]
    electron_count = 2
    occupied_orbitals = electron_count // 2

    overlap, kinetic, attraction = build_one_electron_integrals(basis, nuclei)
    core_hamiltonian = kinetic + attraction
    eri = build_electron_repulsion_tensor(basis)
    orthogonalizer = symmetric_orthogonalizer(overlap)

    density = np.zeros_like(core_hamiltonian)
    previous_total_energy = 0.0
    enuc = nuclear_repulsion(nuclei)

    print(f"H2 RHF/STO-3G, R = {bond_length_angstrom:.4f} Angstrom")
    print(f"Nuclear repulsion energy: {enuc:.12f} hartree")
    print()
    print("Iter        Electronic              Total          Delta E       RMS Delta P")

    for iteration in range(1, max_iterations + 1):
        fock = build_fock(core_hamiltonian, density, eri)
        orbital_energies, coefficients = solve_roothaan(fock, orthogonalizer)
        new_density = build_density(coefficients, occupied_orbitals)

        e_elec = electronic_energy(new_density, core_hamiltonian, fock)
        e_total = e_elec + enuc
        delta_e = e_total - previous_total_energy
        rms_delta_p = float(np.sqrt(np.mean((new_density - density) ** 2)))

        print(
            f"{iteration:4d}  {e_elec:20.12f}  {e_total:17.12f}"
            f"  {delta_e:15.5e}  {rms_delta_p:16.5e}"
        )

        if abs(delta_e) < energy_tolerance and rms_delta_p < density_tolerance:
            print()
            print("SCF converged")
            print(f"Orbital energies: {orbital_energies}")
            print(f"Final RHF energy: {e_total:.12f} hartree")
            return e_total

        density = new_density
        previous_total_energy = e_total

    raise RuntimeError("SCF did not converge")


if __name__ == "__main__":
    rhf_h2()
