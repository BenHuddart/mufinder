"""CODATA 2022 reference values for tests, typed independently of the code under test.

``mufinder.domain.constants`` takes its values from ``scipy.constants``. These are the
same CODATA 2022 recommended values typed out by hand, so a test that checks a formula
against them also catches a constant the code reads from the wrong place.
"""

from __future__ import annotations

import math

#: Planck constant, in J s (exact SI 2019).
PLANCK_CONSTANT_J_S = 6.626_070_15e-34

#: Reduced Planck constant, h / (2 pi), in J s.
HBAR_J_S = PLANCK_CONSTANT_J_S / (2.0 * math.pi)

#: Speed of light in vacuum, in m s^-1 (exact SI).
LIGHT_SPEED_M_S = 299_792_458.0

#: Elementary charge, in C (exact SI 2019).
ELEMENTARY_CHARGE_C = 1.602_176_634e-19

#: Boltzmann constant, in J K^-1 (exact SI 2019).
BOLTZMANN_J_K = 1.380_649e-23

#: Vacuum magnetic permeability, in T m A^-1 (CODATA 2022).
MU0_T_M_PER_A = 1.256_637_061_27e-6

#: mu_0 / 4 pi, in T m A^-1.
MU0_OVER_4PI_T_M_PER_A = MU0_T_M_PER_A / (4.0 * math.pi)

#: Vacuum electric permittivity, in F m^-1 (CODATA 2022).
VACUUM_PERMITTIVITY_F_PER_M = 8.854_187_8188e-12

#: Bohr magneton, in J T^-1 (CODATA 2022).
BOHR_MAGNETON_J_PER_T = 9.274_010_065_7e-24

#: Nuclear magneton, in J T^-1 (CODATA 2022).
NUCLEAR_MAGNETON_J_PER_T = 5.050_783_739_3e-27

#: Atomic mass constant (one dalton), in kg (CODATA 2022).
ATOMIC_MASS_KG = 1.660_539_068_92e-27

#: Metres in one angstrom (exact).
METRES_PER_ANGSTROM = 1e-10

#: Bohr radius, in m (CODATA 2022).
BOHR_RADIUS_M = 5.291_772_105_44e-11

#: Bohr radius, in angstrom (CODATA 2022).
BOHR_RADIUS_ANGSTROM = BOHR_RADIUS_M / METRES_PER_ANGSTROM

#: Hartree energy, in eV (CODATA 2022).
HARTREE_EV = 27.211_386_245_981

#: Muon mass, in unified atomic mass units (CODATA 2022).
MUON_MASS_AMU = 0.113_428_925_7

#: Muon mass, in kg (CODATA 2022).
MUON_MASS_KG = 1.883_531_627e-28

#: Muon gyromagnetic ratio over 2 pi, in MHz T^-1 (CODATA 2018 and 2022: 135.538 8094).
MUON_GAMMA_OVER_2PI_MHZ_T = 135.538_8094

#: Muon gyromagnetic ratio, in rad s^-1 T^-1.
MUON_GAMMA_RAD_S_T = 2.0 * math.pi * MUON_GAMMA_OVER_2PI_MHZ_T * 1e6
