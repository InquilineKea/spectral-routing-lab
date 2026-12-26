# Sources and terms for the files in `data/`

This directory mixes four third-party sources with files derived here. The three
Brainnetome atlas files and the Schaefer parcellation volume are in `data/bna/`
and are covered by [`bna/SOURCES.md`](bna/SOURCES.md). The rest are below.

Nothing in `data/` has a checksum, so nothing here proves a file is unmodified
since download.

## MICA-MICs: `data/mics/` and `data/mics_cache.npz`

| Path | Size | What it is |
|---|---|---|
| `mics/` | 51 MB, 300 files | micapipe derivatives for 50 subjects (`sub-HC001` to `sub-HC050`), six files each: structural connectivity, tract edge length, functional connectivity, geodesic distance, microstructural profile covariance and the resting time series, all at the Schaefer-100 parcellation. Copies as distributed. |
| `mics_cache.npz` | 19 MB | **derived here** by `lab.data.mics_cache()` from the 300 files above: symmetrised, reordered, with the two medial-wall rows dropped from the MPC matrices and the time series concatenated. Delete it and it is recomputed. |

**Credit.** The MICA-MICs dataset, Multimodal Imaging and Connectome Analysis
Lab, Montreal Neurological Institute. Please cite Royer et al. (2022), "An Open
MRI Dataset For Multiscale Neuroscience", *Scientific Data* 9:569,
https://doi.org/10.1038/s41597-022-01682-y . Dataset:
https://osf.io/j532r/ and https://portal.conp.ca/dataset?id=projects/mica-mics

**Terms.** The CONP portal entry for this dataset states its licence as **CC0**,
a public-domain dedication, so redistributing these files carries no legal
attribution condition. The portal's terms of use still ask that shared resources
be cited using the preferred citation on the landing page, and ask users not to
attempt to re-identify or re-contact participants. Cite it as above.

Read at the CONP portal entry on 2026-12-26. The OSF project's own licence field
could not be read from here, because `api.osf.io` is blocked by this
environment's network settings and the `osf.io` page renders its licence in
JavaScript. So CC0 is the portal's statement, confirmed at one source and not
two. Check OSF directly if that matters to you.

## Hansen PET receptor maps: `data/receptors/`

| Path | Size | What it is |
|---|---|---|
| `receptors/hansen_receptor_data_scale100.csv` | 48 KB | receptor and transporter densities per Schaefer-100 parcel |
| `receptors/receptor_names_pet.npy` | 4 KB | the column names for that table |

**Not yet credited, and the terms were not checked.** These are PET receptor
density maps of the kind published by Hansen et al. (2022) in *Nature
Neuroscience* and distributed through the `neuromaps` and `hansen_receptors`
repositories, but nothing in this repository records which release the files came
from or under what terms. Establish both before redistributing them.

## HCP group connectome and parcellation tables: `data/*.csv`

| Path | Size | What it is |
|---|---|---|
| `strucMatrix_ctx_schaefer_100.csv`, `strucLabels_ctx_schaefer_100.csv` | 36 KB | group-average structural connectivity and its parcel labels |
| `funcMatrix_ctx_schaefer_100.csv`, `funcLabels_ctx_schaefer_100.csv` | 84 KB | group-average functional connectivity and its parcel labels |
| `schaefer100_centroids.csv` | 4 KB | parcel centroid coordinates |

**Not yet credited, and the terms were not checked.** The file names and the
`7Networks_LH_Vis_1` label convention are those the ENIGMA Toolbox uses for its
HCP group-average connectomes, and the README describes them as ENIGMA/HCP, but
nothing records the toolbox version, the HCP data release, or the terms either
carries. The HCP in particular distributes its data under a data use agreement.
Establish all of that before redistributing them.

## Summary of what is settled

| Source | Terms | Checked at |
|---|---|---|
| Brainnetome atlas | non-commercial, attribution, share-alike | the atlas's own download page |
| Schaefer parcellation | MIT | the CBIG repository |
| MICA-MICs | CC0 | the CONP portal entry only |
| Hansen receptor maps | unknown | not checked |
| HCP / ENIGMA tables | unknown | not checked |

Whatever licence this repository's own code carries, it covers the code and not
any of the files above.
