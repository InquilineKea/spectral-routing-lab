# Cognitive Control and Spectral Routing Laboratory — results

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
