import numpy as np
from scipy.integrate import cumulative_trapezoid

from enterprise.signals import deterministic_signals, parameter, signal_base, utils

from h_mem import chirp_mass_to_total_mass, h_mem_waveform


def integrate_strain_to_timing_residual(
    t: np.ndarray,
    t0_sec: float,
    toas_sec: np.ndarray,
    h: np.ndarray,
    final_value: float,
) -> np.ndarray:
    s = cumulative_trapezoid(h, t, initial=0)
    t_translated = t + t0_sec

    toas_before_t0 = toas_sec[toas_sec <= t0_sec]
    toas_after_t0 = toas_sec[toas_sec > t0_sec]

    if len(toas_before_t0) == 0:
        dt_toas = np.diff(toas_after_t0, prepend=t0_sec)
        return np.cumsum(dt_toas * final_value)

    s_toas_before_t0 = np.interp(toas_before_t0, t_translated, s)

    if len(toas_after_t0) > 0:
        dt_toas = np.diff(toas_after_t0, prepend=toas_before_t0[-1])
        ramp = np.cumsum(dt_toas * final_value) + s_toas_before_t0[-1]
    else:
        ramp = np.array([])

    return np.concatenate([s_toas_before_t0, ramp])


def evaluate_bhb_memory_residual(
    toas_sec: np.ndarray,
    pos: np.ndarray,
    phi_bhb: float = 0,
    costh_bhb: float = 0,
    pol: float = 0,
    lMc: float = 10,
    q: float = 1,
    lD: float = 2,
    t0: float = 56000,
    inclination: float = np.pi / 2,
    type: str = "mem",
    duration_years: float = 30,
    surrogate_path: str | None = None,
) -> np.ndarray:
    """Evaluate the deterministic residual for one pulsar."""
    Mc = 10 ** lMc
    D = 10 ** lD
    t0_sec = t0 * 86400
    M = chirp_mass_to_total_mass(Mc, q)

    apc = utils.create_gw_antenna_pattern(pos, np.arccos(costh_bhb), phi_bhb)
    fp, fc = apc[0], apc[1]

    if type == "mem":
        t, hplus = h_mem_waveform(
            q=q,
            M=M,
            dist_mpc=D,
            duration_years=duration_years,
            inclination=inclination,
            type=type,
            surrogate_path=surrogate_path,
        )
        s_plus = integrate_strain_to_timing_residual(t, t0_sec, toas_sec, hplus, hplus[-1])
        gwpol = np.cos(2 * pol) * fp + np.sin(2 * pol) * fc
        return gwpol * s_plus

    if type == "IMR_mem":
        t, hplus, hcross = h_mem_waveform(
            q=q,
            M=M,
            dist_mpc=D,
            duration_years=duration_years,
            inclination=inclination,
            type=type,
            surrogate_path=surrogate_path,
        )
        s_plus = integrate_strain_to_timing_residual(t, t0_sec, toas_sec, hplus, hplus[-1])
        s_cross = integrate_strain_to_timing_residual(t, t0_sec, toas_sec, hcross, hcross[-1])
        gwpol1 = np.cos(2 * pol) * fp + np.sin(2 * pol) * fc
        gwpol2 = -np.sin(2 * pol) * fp + np.cos(2 * pol) * fc
        return gwpol1 * s_plus + gwpol2 * s_cross

    raise ValueError("type must be either 'mem' or 'IMR_mem'")


@signal_base.function
def bhb_mem_delay(
    toas,
    pos,
    phi_bhb=0,
    costh_bhb=0,
    pol=0,
    lMc=10,
    q=1,
    lD=2,
    t0=56000,
    inclination=np.pi / 2,
    type="mem",
    duration_years=30,
    surrogate_path=None,
):
    return evaluate_bhb_memory_residual(
        toas_sec=np.asarray(toas),
        pos=np.asarray(pos),
        phi_bhb=phi_bhb,
        costh_bhb=costh_bhb,
        pol=pol,
        lMc=lMc,
        q=q,
        lD=lD,
        t0=t0,
        inclination=inclination,
        type=type,
        duration_years=duration_years,
        surrogate_path=surrogate_path,
    )


def smbhb_mem_block(
    Tmin=55611,
    Tmax=59385,
    Mc_min=8,
    Mc_max=12,
    qmin=1,
    qmax=7,
    Dmin=0,
    Dmax=5,
    inc_min=0.0,
    inc_max=np.pi,
    pol_min=0,
    pol_max=np.pi,
    costh_min=-1,
    costh_max=1,
    phi_min = 0,
    phi_max = 2 * np.pi,
    waveform_type="IMR_mem",
    duration_years=30,
    surrogate_path=None,
    name="smbhb_mem",
):
    """Enterprise like deterministic block for the SMBHB merger memory model."""
    Mc = parameter.Uniform(Mc_min, Mc_max)(f"{name}_log10_Mc")
    q = parameter.Uniform(qmin, qmax)(f"{name}_q")
    D = parameter.Uniform(Dmin, Dmax)(f"{name}_log10_D")
    incl = parameter.Uniform(inc_min, inc_max)(f"{name}_inclination")

    t0 = parameter.Uniform(Tmin, Tmax)(f"{name}_t0")
    pol = parameter.Uniform(pol_min, pol_max)(f"{name}_pol")
    costh = parameter.Uniform(costh_min, costh_max)(f"{name}_costheta")
    phi = parameter.Uniform(phi_min, phi_max)(f"{name}_phi")

    mem_wf = bhb_mem_delay(
        phi_bhb=phi,
        costh_bhb=costh,
        pol=pol,
        lMc=Mc,
        q=q,
        lD=D,
        t0=t0,
        inclination=incl,
        type=waveform_type,
        duration_years=duration_years,
        surrogate_path=surrogate_path,
    )
    return deterministic_signals.Deterministic(mem_wf, name=name)


def truth_from_injection(injection: dict, name: str = "smbhb_mem") -> dict:
    """Return a mapping from enterprise parameter names to injected values."""
    return {
        f"{name}_log10_Mc": injection["log10_Mc"],
        f"{name}_q": injection["q"],
        f"{name}_log10_D": injection["log10_D"],
        f"{name}_t0": injection["t0_mjd"],
        f"{name}_costheta": injection["costheta"],
        f"{name}_phi": injection["phi"],
        f"{name}_pol": injection["pol"],
        f"{name}_inclination": injection["inclination"],
    }
