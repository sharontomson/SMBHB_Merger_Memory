# SMBHB Merger Memory for Enterprise

This repository contains code for simulating a supermassive black hole binary (SMBHB) merger with a gravitational-wave memory signal, and for modelling that signal in a format compatible with `enterprise`.

The repository includes:

- waveform generation code based on an NR surrogate model
- an `enterprise` ready deterministic signal block for SMBHB merger memory
- helper code for simulation with `pta_replicator`
- example Jupyter notebooks showing waveform generation, signal injection, and PTA recovery

## Purpose

The main goal of this repository is to provide a simple workflow to:

1. generate the SMBHB merger memory waveform in the strain domain
2. translate the waveform into timing residuals
3. inject the signal into simulated pulsar timing data
4. recover the injected signal with a PTA analysis using `enterprise`

This code is intended for users who already have the main PTA software stack installed and want a standalone repository for the SMBHB merger-memory model itself.

## Repository contents

Typical files in this repository include:

- `h_mem.py`  
  Waveform generator for the SMBHB merger memory signal using a surrogate waveform model.

- `constants.py`  
  Physical constants used by the waveform code.

- `smbhb_memblock.py`  
  `enterprise`-format deterministic signal block for the SMBHB merger memory model.

- `smbhb_simulation.py`  
  Utilities for injecting the signal into simulated pulsars.

- `notebooks/01_waveform_and_simulation.ipynb`  
  Example notebook showing:
  - strain-domain waveform plots
  - residual-domain waveform plots
  - simulation of pulsars with white noise, red noise, and SMBHB merger memory using `pta_replicator`

- `notebooks/02_enterprise_recovery.ipynb`  
  Example notebook showing:
  - construction of an `enterprise` PTA model
  - addition of white noise, red noise, and SMBHB merger memory
  - sampling and recovery of injected SMBHB parameters
  - corner plots for recovered parameters

## Prerequisites

This repository assumes you already have the following packages installed in your Python environment:

- `numpy`
- `scipy`
- `matplotlib`
- `jupyter`
- `corner`
- `astropy`
- `enterprise`
- `enterprise_extensions`
- `PTMCMCSampler`
- `pta_replicator`
- `gwsurrogate`

Depending on your setup, you may also need:

- `h5py`
- `libstempo` or `PINT`-related timing dependencies used by your PTA workflow

## Surrogate waveform file

This project requires access to the NR surrogate waveform model used by `gwsurrogate`, for example the memory-capable surrogate file used by the waveform code.

You must download the surrogate model separately and make sure the path used in the code points to the correct `.h5` file on your system.
