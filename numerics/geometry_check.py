"""Interpolate radial interactions for the proposed twisted triangle in Fig. 4,
Sec. V and SM S2 F. Input lengths are in micrometers and energy divided by h is in kHz. The
two measured in-plane central values calibrate an illustrative cross-layer
geometry.
"""

import json
from math import cos, pi, sqrt
from statistics import mean

spacing_um = 0.752
near_khz = 4.2
diagonal_khz = 1.37
hop_khz = 1.7
ratio = diagonal_khz / near_khz
x = (1 - ratio) / (8 * ratio - 1)
range_um = spacing_um / x ** (1 / 6)
depth_khz = near_khz * (1 + x)


def potential(distance_um):
    """Evaluate the fitted soft-core attraction at one separation.

    Args:
        distance_um: Interatomic separation in micrometers.

    Returns:
        Attractive V/h in kHz for the central-value interpolation.
    """
    return -depth_khz / (1 + (distance_um / range_um) ** 6)


radius_um = spacing_um / sqrt(3)
height_um = 0.8 * spacing_um
angles = [20 * pi / 180 + 2 * pi * r / 3 for r in range(3)]
distances_um = [sqrt(height_um**2 + 2 * radius_um**2 * (1 - cos(a))) for a in angles]
energies_khz = [potential(d) for d in distances_um]
assert abs(potential(spacing_um) + near_khz) < 1e-13
assert abs(potential(sqrt(2) * spacing_um) + diagonal_khz) < 1e-13
assert len(set(energies_khz)) == 3

print(
    json.dumps(
        {
            "source": "https://doi.org/10.1103/PhysRevX.11.021036",
            "radial_interpolation": {
                "near_kHz": near_khz,
                "diagonal_kHz": diagonal_khz,
                "depth_kHz": depth_khz,
                "range_um": range_um,
            },
            "target": {
                "spacing_um": spacing_um,
                "radius_um": radius_um,
                "height_um": height_um,
                "twist_deg": 20,
                "distances_um": distances_um,
                "V_over_h_kHz": energies_khz,
                "V_over_t": [v / hop_khz for v in energies_khz],
                "mean_V_over_h_kHz": mean(energies_khz),
                "hbar_over_t_us": 1000 / (2 * pi * hop_khz),
                "five_hbar_over_t_ms": 5 / (2 * pi * hop_khz),
            },
            "separate_lifetime_setting": {
                "detuning_over_2pi_MHz": 30,
                "Omega_over_2pi_MHz": 9.25,
                "bare_lifetime_us": 30.5,
                "half_filling_fraction": 0.3,
                "reference_loss_lifetime_ms": 0.3 * 0.0305 * (60 / 9.25) ** 2,
            },
        },
        indent=2,
    )
)
