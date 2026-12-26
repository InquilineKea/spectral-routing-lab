# Spectral Routing Laboratory

A research simulation lab for cognitive control and spectral routing in the human brain, built on real human connectome data.

**Preliminary, AI-assisted work; not peer reviewed.** The model, the analyses and
this README were written by the Devin coding agent over 2026-12-13 to 2026-12-25;
apart from this disclosure, every commit in the history is the agent's. The human contribution was the
specification. There are no tests in this repository and no result has been
independently checked.

## What it does

- **Substrate**: 50 individual human connectomes from the MICA-MICs dataset (diffusion MRI tractography, measured tract lengths, resting fMRI, microstructural profile covariance), 100 Schaefer cortical parcels + subcortex (thalamus, striatum, pallidum, hippocampus, amygdala, accumbens), with the thalamus further split into 8 nuclei per hemisphere using Brainnetome atlas tractography maps. PET receptor densities (Hansen et al. 2022) and cortical hierarchy maps available per region.
- **Model**: delayed Wilson–Cowan excitatory–inhibitory neural masses with measured conduction delays, slow feedback, and a simplified basal-ganglia loop (striatum -| pallidum -| thalamus).
- **Control**: abstract routing policies (frequency, theta phase, inhibition knobs) and physically constrained policies that can only inject current into subcortical nuclei — striatum/pallidum or individual thalamic nuclei.
- **Tasks**: working memory, context switching, distractor rejection, generalization across contexts, with linear readouts.
- **Analyses**: connectome harmonics, controllability, non-normality, Koopman/DMD modes, phase-amplitude coupling, dynamic functional connectivity, and validation against empirical resting fMRI through a Balloon–Windkessel hemodynamic model (static FC, dynamic FC/FCD, subject specificity).

## What the headline result is

**The main result of the current version is null.** The causal perturbation atlas
stimulated each of 28 subcortical sites in each of six task epochs and found no
site-specific change in task performance: 0 of 3,360 cells survive FDR in any of
the three backgrounds, no cell differs from the energy-matched diffuse sham, and
split-seed reliability of the per-site working-memory change is -0.05 to 0.27, so
the matrices are noise at this sample size rather than a map of nucleus function.
`REPORT.md` section "Limits" says what sample size would be needed.

A null result is a claim about the substrate it was measured on, so read the next
section before relying on it. What the atlas is null on is a 128-node delayed
Wilson-Cowan network at the task regime (G=3, P=1.3), with 128 test trials per
condition and 3 to 6 seeds, driven through a simplified basal-ganglia loop, on
connectome data whose provenance this repository does not record. It is not a null
about the human brain.

## Data provenance, which is incomplete

`data/` holds about 83 MB of connectome and receptor data committed directly to
the repository. There is **no download script and no checksum file**, so nothing
here proves that a file is unmodified since download.

`data/bna/` now has [`SOURCES.md`](data/bna/SOURCES.md), which credits the
Brainnetome Center and Fan et al. 2016 for the three atlas files, identifies the
Schaefer parcellation and the one derived file beside them, and records that the
atlas files keep the Brainnetome Center's own terms: free for non-commercial use
by researchers and similar institutions, subject to proper attribution and an
agreement to share alike. Whatever licence this repository's code carries, it
does not cover those files.

The rest of `data/` is covered by [`SOURCES.md`](data/SOURCES.md), which credits
MICA-MICs for the 50-subject derivatives and records its licence as CC0 per the
CONP portal entry, names which files this repository derives rather than
downloads, and states plainly that two sources are **still uncredited with their
terms unchecked**: the PET receptor maps in `data/receptors/` and the HCP group
connectome tables. There are still no checksums anywhere in `data/`, so nothing
proves a file is unmodified since download, and until that is fixed treat every
number in `REPORT.md` as conditional on an unverified substrate.

There are also no tests in this repository, and `requirements.txt` pins no
versions, so the numerics that produced `results/` cannot be reproduced exactly.

See `REPORT.md` for the full results, negative ones included. The model is a research testbed, not a validated model of human brain dynamics.

## Layout

- `lab/data.py` — connectome data loading (HCP group average, MICs individuals, receptor maps)
- `lab/thalamus.py` — thalamic-nuclei split from Brainnetome tractography
- `lab/model.py` — delayed Wilson–Cowan network
- `lab/tasks.py` — control policies and task battery
- `lab/experiments.py` — experiment runners
- `lab/fit.py` — fMRI fitting/validation
- `lab/analysis.py` — harmonics, controllability, Koopman, PAC, dFC
- `data/` — connectome data (MICA-MICs, HCP/ENIGMA, Brainnetome, receptor maps)
- `results/` — run outputs

## Usage

```
python -m lab.experiments thal     # task battery with thalamic-nuclei control
python -m lab.fit crit             # rest fit scan near the gamma onset
python -m lab.analysis             # structural/dynamical analyses
python -m lab.perturb selftest     # perturbation protocol: zero current == paired sham
python -m lab.perturb run site_epoch   # also: phase, energy, switch (hours on 8 cores)
python -m lab.atlas_metrics && python -m lab.atlas && python -m lab.atlas_figs   # causal perturbation atlas (results/atlas, figs/atlas_*.png)
```

## Data sources

- MICA-MICs (micapipe v1.1, OSF): 50 healthy adults, SC/FC/tract lengths/MPC, Schaefer-100 + subcortex
- Brainnetome atlas (Fan et al. 2016): thalamic subregion tractography probability maps
- ENIGMA/HCP Schaefer-100 group connectomes
- Hansen et al. 2022 PET receptor densities
