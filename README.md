# Spectral Routing Laboratory

A research simulation lab for cognitive control and spectral routing in the human brain, built on real human connectome data.

## What it does

- **Substrate**: 50 individual human connectomes from the MICA-MICs dataset (diffusion MRI tractography, measured tract lengths, resting fMRI, microstructural profile covariance), 100 Schaefer cortical parcels + subcortex (thalamus, striatum, pallidum, hippocampus, amygdala, accumbens), with the thalamus further split into 8 nuclei per hemisphere using Brainnetome atlas tractography maps. PET receptor densities (Hansen et al. 2022) and cortical hierarchy maps available per region.
- **Model**: delayed Wilson–Cowan excitatory–inhibitory neural masses with measured conduction delays, slow feedback, and a simplified basal-ganglia loop (striatum -| pallidum -| thalamus).
- **Control**: abstract routing policies (frequency, theta phase, inhibition knobs) and physically constrained policies that can only inject current into subcortical nuclei — striatum/pallidum or individual thalamic nuclei.
- **Tasks**: working memory, context switching, distractor rejection, generalization across contexts, with linear readouts.
- **Analyses**: connectome harmonics, controllability, non-normality, Koopman/DMD modes, phase-amplitude coupling, dynamic functional connectivity, and validation against empirical resting fMRI through a Balloon–Windkessel hemodynamic model (static FC, dynamic FC/FCD, subject specificity).

See `REPORT.md` for results — including negative ones. The model is a research testbed, not a validated model of human brain dynamics.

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
