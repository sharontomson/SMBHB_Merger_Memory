import json
from pathlib import Path

import ephem
import numpy as np
from astropy import units as u
from astropy.time import TimeDelta

from h_mem import chirp_mass_to_total_mass, h_mem_waveform
from smbhb_memblock import integrate_strain_to_timing_residual


def _pta_replicator_angles(psr):
    """Return pulsar sky angles ``(ptheta, pphi)`` from a pta_replicator pulsar."""
    if "RAJ" in psr.loc.keys() and "DECJ" in psr.loc.keys():
        ptheta = np.pi / 2 - psr.loc["DECJ"] * np.pi / 180.0
        pphi = psr.loc["RAJ"] * np.pi / 12.0
        return ptheta, pphi

    if "ELONG" in psr.loc.keys() and "ELAT" in psr.loc.keys():
        epoch = "1950" if "B" in psr.name else "2000"
        coords = ephem.Equatorial(
            ephem.Ecliptic(str(psr.loc["ELONG"]), str(psr.loc["ELAT"])),
            epoch=epoch,
        )
        ptheta = np.pi / 2 - float(repr(coords.dec))
        pphi = float(repr(coords.ra))
        return ptheta, pphi

    raise ValueError(f"Could not determine sky position for pulsar {psr.name}")


def inject_smbhb_memory(
    psr,
    phi_bhb=0,
    th_bhb=0,
    pol=0,
    Mc=1e10,
    q=1,
    D=100,
    t0=57000,
    inclination=np.pi / 2,
    type="IMR_mem",
    signal_name="smbhb_memory",
    duration_years=30,
    surrogate_path=None,
):
    """Inject the surrogate SMBHB merger memory signal into one pulsar."""
    t0_sec = t0 * 86400
    M = chirp_mass_to_total_mass(Mc, q)

    if hasattr(psr, "update_added_signals"):
        psr.update_added_signals(
            f"{psr.name}_{signal_name}",
            {
                "Chirpmass": Mc,
                "q": q,
                "Dist": D,
                "gwtheta": th_bhb,
                "gwphi": phi_bhb,
                "pol": pol,
                "t0": t0_sec,
                "inclination": inclination,
            },
        )

    cosgwtheta, cosgwphi = np.cos(th_bhb), np.cos(phi_bhb)
    singwtheta, singwphi = np.sin(th_bhb), np.sin(phi_bhb)

    m = np.array([singwphi, -cosgwphi, 0.0])
    n = np.array([-cosgwtheta * cosgwphi, -cosgwtheta * singwphi, singwtheta])
    omhat = np.array([-singwtheta * cosgwphi, -singwtheta * singwphi, -cosgwtheta])

    ptheta, pphi = _pta_replicator_angles(psr)
    phat = np.array([
        np.sin(ptheta) * np.cos(pphi),
        np.sin(ptheta) * np.sin(pphi),
        np.cos(ptheta),
    ])

    fp = 0.5 * (np.dot(m, phat) ** 2 - np.dot(n, phat) ** 2) / (1 + np.dot(omhat, phat))
    fc = (np.dot(m, phat) * np.dot(n, phat)) / (1 + np.dot(omhat, phat))

    toas_sec = psr.toas.get_mjds().value * 86400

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
        dt = gwpol * s_plus
    elif type == "IMR_mem":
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
        dt = gwpol1 * s_plus + gwpol2 * s_cross
    else:
        raise ValueError("type must be either 'mem' or 'IMR_mem'")

    dt = dt * u.s
    psr.toas.adjust_TOAs(TimeDelta(dt.to("day")))
    psr.update_residuals()
    return psr


def inject_smbhb_memory_array(psrs, **kwargs):
    """Inject the same SMBHB signal into every pulsar in ``psrs``."""
    for psr in psrs:
        inject_smbhb_memory(psr, **kwargs)
    return psrs


def save_partim_collection(psrs, outdir):
    """Write a list of simulated pulsars to ``.par``/``.tim`` files."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for psr in psrs:
        psr.write_partim(str(outdir / f"{psr.name}.par"), str(outdir / f"{psr.name}.tim"), tempo2=False)


def save_injection_json(injection: dict, outpath):
    outpath = Path(outpath)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    with open(outpath, "w") as f:
        json.dump(injection, f, indent=2)
