import os
from functools import lru_cache

import numpy as np
from scipy.constants import G, c, pi
import gwsurrogate

from constants import M_sun_kg, sec_per_year

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

DEFAULT_SURROGATE_NAME = "NRHybSur3dq8_CCE"
DEFAULT_SURROGATE_ENVVAR = "NRHybSur3dq8_CCE_PATH"


def _repo_root() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def resolve_surrogate_source(
    surrogate_path: str | None = None,
    model_name: str = DEFAULT_SURROGATE_NAME,
) -> str:
    """Return the surrogate source passed to gwsurrogate.LoadSurrogate.
    """
    candidates = [
        surrogate_path,
        os.getenv(DEFAULT_SURROGATE_ENVVAR),
        os.path.join(_repo_root(), "data", f"{DEFAULT_SURROGATE_NAME}.h5"),
    ]

    for candidate in candidates:
        if candidate is None:
            continue
        candidate = os.path.expanduser(str(candidate))
        if os.path.exists(candidate):
            return candidate

    return model_name


@lru_cache(maxsize=4)
def load_surrogate(surrogate_source: str = DEFAULT_SURROGATE_NAME):
    """Load and cache the NR surrogate model."""
    return gwsurrogate.LoadSurrogate(surrogate_source)


def chirp_mass_to_total_mass(Mc: float, q: float) -> float:
    """Convert chirp mass to total mass in solar masses."""
    return Mc * (1.0 + q) ** (6.0 / 5.0) / (q ** (3.0 / 5.0))


def h_mem_waveform(
    q: float = 1,
    chiA: list[float] | tuple[float, float, float] = (0, 0, 0),
    chiB: list[float] | tuple[float, float, float] = (0, 0, 0),
    f_low: float = 20,
    mode_list: list[tuple[int, int]] | None = None,
    M: float = 1e10,
    dist_mpc: float = 100,
    inclination: float = np.pi / 2,
    phi_ref: float = 0,
    duration_years: float = 20,
    type: str = "mem",
    surrogate_path: str | None = None,
    model_name: str = DEFAULT_SURROGATE_NAME,
):
    """Compute the SMBHB strain waveform using ``NRHybSur3dq8_CCE``.
    """
    surrogate_source = resolve_surrogate_source(
        surrogate_path=surrogate_path,
        model_name=model_name,
    )
    sur = load_surrogate(surrogate_source)

    if mode_list is None:
        mode_list = [(2, 0)]

    M_total_kg = M * M_sun_kg
    m1 = M_total_kg * q / (1 + q)
    m2 = M_total_kg / (1 + q)
    eta = m1 * m2 / (M_total_kg**2)
    chirp_mass = M_total_kg * eta ** (3 / 5)

    duration_sec = duration_years * sec_per_year
    f_low = ((8 * pi) ** (8 / 3) / 5) ** (-3 / 8) * (G * chirp_mass / c**3) ** (-5 / 8) * duration_sec ** (-3 / 8)
    f_high = c**3 / (pi * G * M_total_kg * np.sqrt(6))

    if f_low < 1.1e-9:
        f_low = 1e-11

    dt = 1 / (2 * f_high)

    if type == "mem":
        t, h, dyn = sur(
            q,
            chiA,
            chiB,
            f_low=f_low,
            dt=dt,
            mode_list=[(2, 0)],
            M=M,
            dist_mpc=dist_mpc,
            inclination=inclination,
            phi_ref=phi_ref,
            units="mks",
        )
        return t, h.real

    if type == "IMR_mem":
        t, h, dyn = sur(
            q,
            chiA,
            chiB,
            f_low=f_low,
            dt=dt,
            mode_list=[(2, 0), (2, 2), (2, 1), (3, 3)],
            M=M,
            dist_mpc=dist_mpc,
            inclination=inclination,
            phi_ref=phi_ref,
            units="mks",
        )
        return t, h.real, h.imag

    raise ValueError("type must be either 'mem' or 'IMR_mem'")
