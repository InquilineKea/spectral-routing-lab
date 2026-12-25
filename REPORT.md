# v4: causal perturbation atlas (thalamic nuclei and basal ganglia)

Code: `lab/perturb.py` (protocol and sweeps), `lab/atlas_metrics.py` (analytic predictors), `lab/atlas.py` (matrices and comparison), `lab/atlas_figs.py`. Outputs: `results/atlas/`. Model: 128 nodes, task regime G=3, P=1.3.

## Protocol
- **Sites:** each of the 28 subcortical nodes on its own (16 thalamic nuclei, caudate, putamen, accumbens, pallidum, hippocampus, amygdala, both hemispheres).
- **Stimulus:** extra current into the site's excitatory population, ±2 for 200 ms, in one of six task epochs (pre, sample, early delay, distractor, late delay, response).
- **Backgrounds:** `uncontrolled` (3 seeds), `thal_transient` at gain 3 and `phys_selective` (basal-ganglia mediated) at gain 2 (6 seeds each). 128 test trials per condition and seed.
- **Paired sham:** every run holds a zero-current block next to the perturbed blocks with identical trials, initial state and noise realisation (`Net.run(tile=...)`). Zero current reproduces the sham to 0.0 exactly (`python -m lab.perturb selftest`).
- **Diffuse sham:** the same total energy (amplitude² × duration) spread over all 28 sites.
- **Phase control:** for theta-locked pulses the comparison is between phases; pulses and energy are identical.
- **Frozen readouts:** fitted once per background and seed on 384 separate unperturbed trials.
- **Sweeps:** site × epoch × polarity (348 conditions); energy (amplitudes ±0.5, ±1, ±2, ±4 at sample and late delay, `thal_transient`, 3 seeds); theta phase (4 pulses of 25 ms at amplitude 4 during the delay, 8 phases, two controlled backgrounds, 3 seeds); context switch (two consecutive trials, stimulation before or during the second sample, `thal_transient`, 3 seeds).
- **Reproduce:** `python -m lab.perturb run site_epoch|phase|energy|switch`, then `python -m lab.atlas_metrics`, `python -m lab.atlas`, `python -m lab.atlas_figs`. Each stage's condition list, seeds, parameters and a hash of the results are stored in `results/atlas/<stage>.json`.

## Result 1: no site-specific change in task performance was detected
Nucleus-by-task matrices (change versus paired sham, mean over the four in-trial epochs): `results/atlas/matrix_<background>_amp±2.csv`, full site × epoch × polarity × task tensors in `tensor_<background>.npz`, figure `figs/atlas_matrices.png`.

| Background | Seeds | Cells p<.05 in full tensor (of 3360; 5% expected by chance) | Cells after FDR | Largest matrix cell | Smallest detectable change per cell |
|---|---|---|---|---|---|
| uncontrolled | 3 | 4.8% | 0 | 0.09 | about 0.10 |
| thal_transient | 6 | 6.0% | 0 | 0.08 | about 0.03 |
| phys_selective | 6 | 3.6% | 0 | 0.05 | about 0.03 |

- No cell differs from the energy-matched diffuse sham after FDR either.
- Effects pooled over all sites are also not significant (smallest p = 0.016 among 120 epoch × polarity × task tests per background).
- Split-seed reliability of the per-site working-memory change is near zero (-0.05 to 0.27), so the matrices are noise at this sample size, not a map of nucleus function.
- Same for the context-switch sweep (0 of 672 cells after FDR) and the energy sweep: the change in motor working memory is flat from amplitude 0.5 to 4 (-0.02 to -0.03 for sample-epoch stimulation, p = 0.06 to 0.28).

## Result 2: single trials are scrambled regardless of site or dose
The decoded motor value on individual trials does change: rms 0.14 to 0.18 (targets span ±1) when stimulation ends 800 ms or more before the response. This is almost independent of amplitude (0.143 at 0.5, 0.163 at 4) and occurs even for striatal sites whose mean effect on cortex is zero. Stimulation in the late delay gives a smaller, site- and dose-dependent change (0.01 striatum, 0.03 thalamus, 0.07 hippocampus/amygdala). The network is sensitive to initial conditions: any perturbation that touches it makes trajectories diverge from the sham within about a second, which changes individual trials but not average accuracy. See `figs/atlas_timing.png`, `figs/atlas_phase_energy.png`.

## Result 3: theta phase
Pulse phase has no detectable effect on working memory (pooled permutation test over sites: p = 0.93 and 0.69 for motor, 0.85 and 0.27 for memory readout). The decoded-value shift shows weak phase dependence (p = 0.04 and 0.01 for the motor readout), first-harmonic amplitude about 0.01.

## Result 4: the basal-ganglia chain does not reach cortex
Mean absolute rate change per node while stimulating at +2:

| Stimulated group (uncontrolled) | Striatum | Pallidum | Thalamus | Cortex |
|---|---|---|---|---|
| striatum | – | 0.024 | 0.0002 | 0.0000 |
| pallidum | 0.0000 | – | 0.0020 | 0.0000 |
| thalamic nucleus | 0.0009 | 0.0027 | 0.0002 | 0.0010 |
| hippocampus / amygdala | 0.0040 | 0.0106 | 0.0013 | 0.0022 |

Striatal current changes pallidum but about 1% of that reaches thalamus and nothing measurable reaches cortex. Under `phys_selective` the striatum-to-pallidum step itself drops to 0.002. This is the likely reason basal-ganglia control was weak in v3.

## Result 5: comparison with analytic control metrics
Observed per-site quantities are compared with predictors by Spearman correlation across the 28 sites (and within the 16 thalamic nuclei); permutation p-values; full table in `results/atlas/atlas.json` and `results/atlas/summary.txt`, figure `figs/atlas_analytic.png`. Only the physiological quantities are reliable enough to predict (split-seed reliability 0.83 to 1.0); working-memory changes are not.

Correlation with the size of the cortical response during stimulation (all 28 sites / thalamic nuclei only):

| Predictor | uncontrolled | thal_transient | phys_selective |
|---|---|---|---|
| Average controllability (undirected connectome) | -0.14 / 0.94 | -0.36 / -0.47 | -0.17 / 0.90 |
| Modal controllability | 0.13 / -0.94 | 0.35 / 0.47 | 0.16 / -0.90 |
| Output controllability to motor network | -0.10 / 0.62 | -0.41 / -0.56 | -0.13 / 0.55 |
| Low connectome-harmonic weight | -0.11 / 0.37 | -0.35 / -0.70 | -0.16 / 0.29 |
| Harmonic reach to motor network | -0.22 / 0.42 | -0.57 / -0.69 | -0.28 / 0.33 |
| Non-normal excess transient gain | 0.06 / -0.96 | 0.40 / 0.78 | 0.19 / -0.92 |
| Directed signed weight onto cortex (model wiring) | 0.93 / 0.96 | 0.58 / -0.26 | 0.94 / 0.95 |
| Linearised model, 25 ms impulse response | 0.97 / 0.94 | 0.93 / 0.89 | 0.96 / 0.90 |

- **Controllability and harmonics** computed on the undirected connectome do not rank sites across the whole subcortex (|rho| ≤ 0.57, often the wrong sign), because the model's basal-ganglia projections are directed and inhibitory while these metrics treat caudate and putamen as the best-connected controllers. Within thalamic nuclei average controllability works (0.94, 0.90) but equals plain connection strength (0.96, 0.95) and adds nothing to it.
- **Under thalamic control** connection strength fails even within the thalamus (-0.26): nuclei the controller is already driving or suppressing respond differently. Only the linearisation around the controlled state captures this (0.89).
- **Non-normal excess gain** is nearly constant across sites (1.5 to 1.9, one accumbens node 0.85) and tracks local input gain, not network amplification; it does not predict responses beyond that.
- **Spatial pattern** of the cortical response per site: direct signed wiring r = 0.97 / 0.64 / 0.95, linearised model 0.76 / 0.46 / 0.72, low-pass connectome harmonics 0.48 / 0.32 / 0.50 (uncontrolled / thal_transient / phys_selective).
- **Task performance:** no metric predicts the signed change in working memory consistently; the few nominally significant correlations change sign between backgrounds and the observed quantity has no split-seed reliability.

## Limits
- 128 test trials per condition; per-cell changes below about 0.03 (6 seeds) or 0.10 (3 seeds) cannot be seen. `uncontrolled`, energy, phase and switch sweeps have 3 seeds.
- The equilibrium used for linearisation is Hopf-unstable (230 to 250 unstable eigenvalues), so linear predictions are limited to about one gamma cycle; the 25 ms horizon was fixed in advance, not tuned.
- Stimulation is current into the excitatory population only; amplitudes 0.5 to 4, 200 ms or 4 × 25 ms.
- Run at the task regime only, not at the fMRI-fitted regime. Thalamic split and basal-ganglia loop carry the approximations listed in v3.

# v3: thalamic nuclei and near-critical rest fit

Results below are from single runs of the listed seed counts; nothing here was tuned beyond what is stated.

## Thalamus split into 16 nuclei
- Source: Brainnetome atlas (Fan et al. 2016) population probabilistic-tractography maps for its 8 thalamic subregions per hemisphere (`BNA_SC_4D`, 40 HCP subjects), sampled inside the Schaefer-100 parcels and the other subcortical nuclei (`lab/thalamus.py`).
- Each MICs thalamus edge is divided among that hemisphere's 8 nuclei in proportion to these profiles; total thalamic weight per target is preserved. Tract lengths and signs are inherited from the parent thalamus node (approximation). Model has 128 nodes with `Brain(thal_nuclei=True)`.
- This is an atlas-based split, not per-subject nucleus tractography. Profiles are overlapping (between-nucleus profile correlation 0.25 to 0.95). There is no fMRI at nucleus resolution, so the 128-node model is not fitted to fMRI.
- New policies `thal_*` inject current only into individual nuclei (occipital nucleus of the cued hemisphere, parietal/prefrontal nuclei, sensory/premotor nuclei) plus theta at hippocampus. Negative current stands in for pallidal/reticular inhibition; it is not routed through the modelled pallidum.

Task regime G=3, P=1.3 (same as v2), 4 seeds, mean ± sd:

| Policy | Motor WM r | Memory WM r | Distractor leak | Uncued motor leak | Generalize ctx (motor) |
|---|---|---|---|---|---|
| uncontrolled | 0.20 ± 0.03 | 0.31 | 0.40 | 0.26 | 0.04 |
| persistent sync | 0.09 ± 0.09 | 0.12 | 0.14 | 0.10 | 0.06 |
| persistent isolation | 0.03 ± 0.05 | 0.46 | 0.39 | -0.01 | 0.00 |
| persistent selective | 0.68 ± 0.02 | 0.75 | 0.46 | -0.04 | 0.58 |
| transient selective | 0.64 ± 0.02 | 0.70 | 0.03 | 0.01 | 0.48 |
| thal sync | 0.05 ± 0.03 | 0.29 | 0.26 | 0.03 | 0.02 |
| thal isolation | 0.19 ± 0.08 | 0.36 | 0.27 | 0.31 | -0.01 |
| thal selective | 0.50 ± 0.06 | 0.57 | 0.48 | 0.42 | 0.19 |
| thal transient | 0.62 ± 0.06 | 0.55 | 0.47 | 0.38 | 0.14 |

- Nucleus-level drive raises working-memory readout well above uncontrolled; the v2 single-node thalamus did not.
- It does not gate selectively: uncued-item and distractor leak stay at or above uncontrolled, and generalization across context is weak. The gain is therefore better described as amplification of the visual-to-motor pathway than as routing.
- Effect grows with control gain 1 to 2 and plateaus (2 seeds per gain). At G=1.5 and G=4 no policy, thalamic or abstract, beats uncontrolled on motor WM (2 seeds).
- Abstract policies score higher on the 128-node model than on the 114-node v2 model (0.68 vs 0.45); the cause was not investigated.

## Updates after v3 (same seed counts unless stated)
- Thalamic control gain retuned at the rest-fitted point (G=4, P=0.92, sigma=0.15, 128 nodes, 2 seeds x gains 0.5 to 2.0): no rescue. Motor WM stays at 0.02 to 0.24 across all gains vs 0.14 uncontrolled (`results/tasks_thal_restfit_gain.log`). The failure at the rest-fitted regime is not a gain-tuning problem.
- Basal-ganglia-mediated control (v2 `phys_*` policies, driving only striatum/pallidum plus hippocampal theta) rerun on the 128-node brain at G=3, 2 seeds: phys selective motor WM 0.24 to 0.47 and phys transient 0.25 to 0.44 across seeds and gains 1 to 3, vs 0.20 uncontrolled. On the 114-node v2 brain the same policies had no effect, so nucleus-resolution thalamic anatomy does enable some basal-ganglia-mediated control, but with high seed variance and persistent distractor/uncued leak (`results/tasks_phys_thal.log`). Four further seeds at gain 2 give means: uncontrolled 0.16, phys selective 0.26, phys transient 0.20 (individual seeds -0.07 to 0.39; `results/tasks_phys_thal_s2.log`) — a small positive mean effect with overlapping distributions.
- Receptor heterogeneity (hetI/hetE 0.5 to 1.0) at the rest-fit point saturates the network (meanE about 0.5, FC undefined) at all four combinations tested; the receptor maps remain unused (`results/fit_scan_d.log`).
- No tested variation beats the structural baseline on the FC pattern: slower noise filtering (tau_n=20) raises cortex-only pattern correlation slightly (0.19 vs 0.14 cortex-only) but halves FC strength to 0.20.

## Rest fit at the edge of the gamma transition
The v2 working point (P=1.3) is deep in the oscillatory regime, where slow fluctuations are small. Lowering drive to the onset of the quiescent-to-gamma transition (G=4, P=0.92, sigma=0.15; found by a coarse scan, `results/fit_scan_*.json`, `fit_crit.json`) gives, over 8 seeds x 6 simulated sessions of 300 s on the 114-node group model:

| Measure | v2 best | v3 | empirical |
|---|---|---|---|
| FC mean | 0.03 | 0.56 ± 0.05 | 0.50 |
| FCD std | 0.016 | 0.100 ± 0.007 | 0.112 |
| FCD KS distance | ~1.0 | 0.10 ± 0.05 | 0 |
| FC pattern r (all pairs) | 0.26 | 0.29 ± 0.02 (0.30 seed-averaged) | SC baseline 0.32 |
| FC pattern r (cortex only) | | 0.21 ± 0.03 | |

- FC strength and dynamic FC now match the data. The FC pattern still does not beat the structural connectome alone.
- The high FC mean comes from network-wide transitions between quiet and active states; whether this resembles the empirical global signal was not tested.
- The regime is narrow: P=0.86 to 0.90 at sigma=0.06 gives FC mean 0.1 to 0.78 and FCD std 0.03 to 0.22.
- Subject specificity is still absent: own connectome vs own FC r=0.155, vs other subjects' FC 0.184 (8 subjects; own > other in 1 of 8).
- Tasks at this rest-fitted point on the 128-node model (2 seeds, `results/tasks_thal_restfit.log`): persistent selective 0.67, transient selective 0.55 (distractor leak 0.12), persistent sync 0.46, uncontrolled 0.14, thal selective 0.17, thal transient 0.05. Thalamic control (gain 3, not retuned) does not work here.

The model is still not validated against human resting dynamics.

# Cognitive Control and Spectral Routing Laboratory — results

# Version 2: individual human connectomes, subcortex, physically constrained control

Version 1 (below, results in `results/v1/`) used one HCP group-average cortical connectome. Version 2 rebuilds the substrate on
individual brains and restricts the controller to physical actions. **Most v2 results are negative; they are reported as such.**

## What changed
- **Individual connectomes:** MICA-MICs, 50 healthy adults (`data/mics/`): each subject's diffusion-MRI structural connectome,
  measured tract lengths, resting fMRI time series (TR 0.6 s) and cortical microstructure profiles (MPC, qT1). Group model = mean over subjects, thresholded to 25% density.
- **Subcortex:** 14 nuclei (thalamus, caudate, putamen, pallidum, accumbens, hippocampus, amygdala; left and right) -> 114 nodes.
  Striatum->pallidum and pallidum->thalamus are inhibitory; one node per nucleus per hemisphere.
- **Delays:** tract length / 6 m/s (median 10.5 ms, 5-95%: 4.1-18.6 ms) instead of straight-line distance.
- **Regional physiology:** slow recurrence graded along the measured microstructural (MPC) gradient. PET receptor maps
  (Hansen 2022; NMDA, GABA-A, 17 others; `data/receptors/`) are loaded and wired to regional excitation/inhibition (`hetE`, `hetI`), **but both are left at 0 in all runs here** - they were not fitted.
- **Validation:** model activity -> Balloon-Windkessel hemodynamics -> TR 0.6 s -> 0.01-0.1 Hz -> FC and FCD against the real fMRI (`lab/fit.py`).
- **Physically constrained control (`phys_*` policies, `lab/tasks.py`):** the controller may only inject current into subcortical nuclei.
  Opening a hemisphere's gate = drive its striatum (disinhibits thalamus); closing = drive its pallidum; theta enters only at the hippocampi.
  No region's frequency, phase or inhibition is set directly; any such effect must arise through measured tracts and delays.

## Fit to real fMRI (group model, 8 runs x 6 simulated 5-min sessions per coupling)
| | empirical | model G=1.5 | G=3 | G=4 | G=5 |
|---|---|---|---|---|---|
| BOLD FC vs empirical FC (r, averaged FC) | split-half 0.95 | 0.19 | 0.26 | 0.26 | 0.05 |
| gamma-envelope FC vs empirical FC (r) | | 0.26 | 0.21 | 0.21 | 0.22 |
| mean FC | 0.50 | 0.02 | 0.03 | 0.05 | 0.01 |
| FCD standard deviation | 0.112 | 0.014 | 0.016 | 0.048 | 0.052 |

- **The model does not beat its own input:** the structural connectome alone correlates r = 0.32 with empirical FC; the best simulated FC reaches 0.26.
- FC magnitude is ~10x too low and dynamic FC is far too stationary (FCD KS distance ~1.0 everywhere).
- **No subject specificity** (8 subjects, G=3): a subject's model fits their own fMRI at r = 0.112 vs 0.107 for other subjects' fMRI.
  The thresholded individual connectomes themselves are not subject-specific against FC either (0.246 own vs 0.245 other).
- Attempts that did not fix it (removed from the code): lower recurrent excitation with a sub-threshold working point (r <= 0.03 in BOLD),
  and slow long-range coupling (pushes FC mean to 0.4-0.9 but cortical r <= 0.06, or saturates).
- Consequence: tasks below run at G = 3 with the v1 local parameters. **This is not a model validated against human resting dynamics.**

## Tasks on the v2 model (G = 3, 4 seeds, mean +- sd across seeds)
| policy | WM motor readout (r) | WM memory readout (r) | distractor leak in memory | uncued-item leak in motor | trial-2 memory after switch |
|---|---|---|---|---|---|
| uncontrolled | 0.31 +- 0.06 | 0.43 | 0.49 | 0.23 | 0.48 |
| persistent sync | 0.32 +- 0.12 | 0.41 | 0.25 | 0.43 | 0.01 |
| persistent isolation | 0.10 +- 0.17 | 0.40 | 0.48 | 0.09 | 0.52 |
| persistent selective | 0.45 +- 0.10 | 0.63 | 0.40 | -0.01 | 0.20 |
| transient selective | 0.37 +- 0.06 | 0.54 | 0.18 | 0.00 | 0.12 |
| phys sync (subcortical current only) | 0.33 +- 0.14 | 0.46 | 0.51 | 0.26 | 0.43 |
| phys isolation | 0.29 +- 0.08 | 0.44 | 0.56 | 0.27 | 0.51 |
| phys selective | 0.23 +- 0.06 | 0.48 | 0.56 | 0.28 | 0.44 |
| phys transient | 0.37 +- 0.04 | 0.49 | 0.46 | 0.27 | 0.48 |

- **Abstract knobs:** same ordering as v1 but weaker. Persistent selective is best on plain working memory; transient selective has the lowest
  distractor leak; whole-brain synchrony lets the uncued item through; isolation blocks motor transfer. Both selective policies still fail trial 2 after a switch.
- **Physically constrained control does not route.** All four `phys_*` policies are within seed noise of the uncontrolled network on every measure,
  at control gain 0.5-4 (2 seeds each). Each thalamus supplies only ~2% of cortical input and is one node per hemisphere, so it cannot address a module (that explanation is an inference, not tested).
- **The v1 robustness claim does not carry over** (2 seeds per cell): at G = 1.5 and G = 4 every abstract policy drops to motor r <= 0.17, at or below uncontrolled (0.26, 0.39).
- Not rerun on v2: knob ablations, the 25-cell regime sweep, the reset policy.

## Analyses rerun on 114 nodes (`results/analysis.json`)
- Controllability: thalamus and pallidum are the cheapest controllers in the linear model (log10 energy 4.7 and 5.1 vs 6.0 and 6.6 for size-matched random sets);
  cortical networks need 7.7-8.7. This linear prediction is *not* borne out by the nonlinear task result above.
- Harmonics: first 10 structural harmonics carry 16% of empirical FC energy; thalamus has almost no weight in them (0.03).
- Non-normality is still strong (Henrici 0.79) and still barely changed by routing; the working point is oscillatory (208-224 unstable linear modes), so the linearisation is descriptive only.
- PAC stays weak in absolute terms (modulation index <= 0.04) and rises under abstract routing, as in v1.

## Limits
- Hand-designed schedules; nothing learned. Seeds differ by ~0.1 in r, so differences below that are not established.
- One node per subcortical nucleus; no thalamic nuclei, no subthalamic nucleus, no direct/indirect pathway split, no subcortical receptor data.
- Receptor heterogeneity is implemented but unused; conduction velocity fixed at 6 m/s.
- Figures in `figs/` are still the v1 figures.

---

# Version 1 (HCP group-average cortical connectome)

## What was built
- **Substrate (real human brain):** HCP group-average structural connectome, Schaefer-100 parcels (ENIGMA Toolbox), parcel-centroid distances for conduction delays (6 m/s), the 7 Yeo networks as modules, and the HCP resting FC for validation and for the sensory-association gradient.
- **Model:** one delayed Wilson-Cowan E-I neural mass per parcel (about 41 Hz gamma), plus a slow recurrent variable graded along the empirical gradient (stronger in association cortex).
- **Control knobs per module:** local frequency (detuning), phase of a 6 Hz theta drive, and inhibitory bias.
- **Policies:** uncontrolled; persistent synchrony (all modules bound); persistent isolation (each network on its own frequency/phase); persistent selective route (cued visual stream + control + motor, fixed); transient selective route (encode -> delay -> response re-routing); transient + reset (adds a 200 ms inhibitory flush of memory/motor networks before each trial).
- **Task:** two analog stimulus streams enter left/right visual cortex; a context says which to remember; a distractor hits both streams mid-delay; the value is decoded by a ridge readout from somatomotor cortex ("motor") or control+default cortex ("memory"). Readouts never see the context. 512 trials per run, held-out test half, 6 seeds (4 for ablations and reset, 3 per sweep cell).

Reproduce: `python3 -m lab.experiments all && python3 -m lab.experiments reset && python3 -m lab.analysis && python3 -m lab.figures`.

## Main answer
**Transient coordination clearly beats persistent synchronization, but it does not beat a persistent *selective* route on plain working memory. Its advantages are distractor rejection, robustness across coupling regimes, and (with a reset step) memory updating.**

| Measure (G=3, gain=1) | uncontrolled | persistent sync | persistent isolation | persistent selective | transient selective | transient + reset |
|---|---|---|---|---|---|---|
| Working memory, motor readout (r) | 0.19 | 0.03 | 0.02 | **0.68** | 0.65 | 0.31 |
| Working memory, memory readout (r) | 0.38 | 0.02 | 0.53 | **0.74** | 0.72 | 0.65 |
| Distractor leak into memory (r, lower is better) | 0.07 | -0.02 | 0.48 | 0.26 | **-0.02** | 0.26 |
| Trial 2 after context switch, memory readout (r) | 0.25 | 0.05 | 0.49 | 0.01 | 0.04 | **0.82** |
| Old-item intrusion on trial 2, memory readout (r) | 0.28 | -0.02 | 0.28 | 0.73 | 0.68 | **0.02** |
| Generalize across context, motor readout (r) | 0.10 | 0.04 | -0.01 | **0.52** | 0.49 | 0.15 |
| Generalize to unseen value range, memory readout (r) | 0.21 | 0.04 | 0.40 | **0.82** | 0.67 | 0.62 |

Paired over 6 matched seeds, transient vs persistent selective:
- Working memory: no significant difference (motor -0.03, p=0.18; memory -0.02, p=0.30).
- Distractor leak: transient lower by 0.28 in memory (p=0.001) and 0.19 in motor (p=0.001).
- Cross-context generalization in the memory readout: transient lower by 0.15 (p=0.002). Range generalization: lower by about 0.15, not significant.

### The two "opposite" failures
- **Excessive integration (persistent synchrony):** binding every module to one theta phase drives the network into saturation (mean rate 0.96 at G=3) and target decoding collapses to r of about 0.03 in both readouts. Specialization is destroyed.
- **Excessive isolation (persistent isolation):** the item is held in association cortex (memory r=0.53) but never reaches the output (motor r=0.02), and the distractor overwrites it (leak 0.48). Integration is prevented.

### Regimes where both coexist (Fig. 2)
Coexistence index = target decoding x (1 - worst irrelevant-information leak), over 5 global couplings x 5 control gains.

| Policy | best coexistence | cells (of 25) above 0.3 |
|---|---|---|
| persistent sync | 0.21 | 0 |
| persistent isolation | 0.21 | 0 |
| persistent selective | 0.47 | 1 |
| transient selective | **0.56** | **11** |

The persistent selective route works at essentially one operating point (G=3, gain=1). Transient routing works across G=1.5 to 8 once control gain is at least 1 (memory-readout r 0.66 to 0.85), i.e. coexistence through temporary selective coupling is the robust regime, not a fine-tuned one.

### Context switching
Without a reset, both selective policies latch the first item: trial-2 decoding is near 0 and the old item is still decoded at r of about 0.7. A 200 ms inhibitory flush (only possible in a time-varying policy) removes the intrusion and gives trial-2 memory r=0.82 with no switch cost (stay 0.82, switch 0.82). The price is weaker motor transfer (r of about 0.3) and weaker first-trial performance; I did not tune this further.

### Which knob matters (Fig. 3)
- Frequency detuning alone does almost nothing (motor r 0.12 to 0.20, about the uncontrolled level).
- Theta phase alone transmits the target but does not select (uncued-stream leak about 0.55).
- Inhibition alone selects but transmits weakly, and under the persistent route lets the distractor in (leak 0.60 in memory).
- Theta phase + inhibition reproduces the full result; adding frequency detuning changes nothing measurable.
- Route-switch timing (0 to 250 ms lag) has little effect (motor r 0.53 to 0.64).

## Analyses
- **Connectome harmonics:** the 10 lowest harmonics carry 72% of the visual network's pattern and 45% of somatomotor, but only 15% of control and salience networks, and 61% of the sensory-association gradient. Evoked task patterns sit mostly in low harmonics (75 to 97%); persistent synchrony collapses activity onto the lowest ones (97%).
- **Controllability:** average controllability tracks node strength (r=0.98) and is highest in salience/ventral attention and association networks; modal controllability is highest in visual and somatomotor. Salience and control networks are the cheapest sets from which to switch on other networks' patterns; visual, limbic and default are far more expensive than size-matched random sets.
- **Non-normality:** the linearised dynamics are strongly non-normal (Henrici index 0.79; numerical abscissa 0.78 vs spectral abscissa 0.13 per ms). This comes from the E-I asymmetry, since the structural matrix is symmetric, and the routing states change it by less than 1%. Routing does not work through non-normal amplification in this model.
- **Koopman modes (Hankel-DMD):** at rest all leading modes are gamma (38 to 44 Hz, decay up to 0.6 s). A 6 Hz mode appears only during encoding under the selective policies; slow (<2 Hz) memory modes localized to control/limbic/default cortex appear in delay and response. Saturated policies show non-decaying modes (time constants above 10 s).
- **Phase-amplitude coupling:** theta-gamma PAC is zero without control and appears under theta routing (Tort MI 0.004 to 0.03). Gated-out visual cortex shows the strongest PAC (0.029) at the opposite theta phase (about -2.9 rad vs about 0 for the control network), which is the phase-based exclusion mechanism.
- **Dynamic FC:** under transient routing, gamma-band coupling between cued visual and control cortex is high during encoding (0.30) and drops in the delay (0.23), while control-motor coupling stays up; under the persistent route it stays high throughout (0.33 to 0.39), including during the distractor. Uncued visual-control coupling is held at 0.22 by both.
- **Resting validation:** simulated vs empirical HCP FC peaks at r=0.43 at G=1.5 (structure-function baseline r=0.26).

## Limits you should know
- The tasks were run at G=3, where resting FC fit is only r=0.20; the best-fitting coupling (G=1.5) is covered only by the sweep (3 seeds per cell).
- Resting dynamic FC is nearly stationary (FCD s.d. about 0.014, metastability 0.02 to 0.05), so the model does not reproduce empirical resting-state switching.
- The single-region equilibrium is unstable (self-sustained gamma), so the linear analyses describe the neighbourhood of an unstable point, not a stable resting state.
- Routing schedules are hand-designed, not learned, and control knobs were chosen by me; the one operating point where the persistent route works is also the point I tuned the model at.
- "Generalization" is readout transfer (across context, to an unseen value range, clean to distracted), not learning of new tasks.
- Decoding values are correlations, not behavioural accuracy; context is cortical parcellation level (100 regions, cortex only, no thalamus or basal ganglia).
