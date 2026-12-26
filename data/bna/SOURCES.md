# Sources and terms for the files in `data/bna/`

Five files sit in this directory and they do not share one origin. Three are the
Brainnetome atlas, one is the Schaefer parcellation, and one is derived here.

## Brainnetome atlas files

| File | Size | What it is |
|---|---|---|
| `BNA_SC_4D.nii.gz` | 13.6 MB | subregion structural-connectivity maps, 91 x 109 x 91 x 246 at 2 mm |
| `BNA_MPM_thr25_1.25mm.nii.gz` | 171 KB | maximum probability map thresholded at 25%, 145 x 173 x 145 at 1.25 mm |
| `BNA_subregions.xlsx` | 22 KB | the subregion table |

These three carry the file names and the dimensions of the files the Brainnetome
Center distributes, so they are copies as downloaded, not reslices. The
nearest-neighbour resampling of the probability map onto the 2 mm grid happens at
run time in `lab/thalamus.py`, not in the stored file.

**Credit.** The Human Brainnetome Atlas, Brainnetome Center, Institute of
Automation, Chinese Academy of Sciences. Please cite Fan L, Li H, Zhuo J, Zhang
Y, Wang J, Chen L, Yang Z, Chu C, Xie S, Laird AR, Fox PT, Eickhoff SB, Yu C,
Jiang T (2016), "The Human Brainnetome Atlas: A New Brain Atlas Based on
Connectional Architecture", *Cerebral Cortex* 26(8):3508-3526,
https://doi.org/10.1093/cercor/bhw157 . Atlas and terms:
https://atlas.brainnetome.org/download.html

**Terms.** These three files keep the Brainnetome Center's own terms, not this
repository's licence. The legal agreement is printed on that download page, and
it states that the information, images and data are the property of the
Brainnetome Center, and are made available to researchers and similar
institutions "free of charge, subject to proper attribution and an agreement to
share alike, for use for non-commercial purposes". Commercial use needs a
separate licence from the Brainnetome Center; the download page gives the contact
for requesting one. Anyone redistributing these files onward carries the same
attribution and share-alike conditions.

Whatever licence this repository's own code carries, it covers the code and not
these three files.

## The other two files

| File | Size | What it is |
|---|---|---|
| `Schaefer100_MNI_1mm.nii.gz` | 234 KB | the Schaefer 100-parcel cortical parcellation, 7-network variant, 182 x 218 x 182 at 1 mm with labels 0 to 100. Not Brainnetome: it is distributed by the Computational Brain Imaging Group (ThomasYeoLab) at https://github.com/ThomasYeoLab/CBIG , **under the MIT licence**, which that repository states for its contents with no stated exception for the parcellation files. Checked there on 2026-12-26. The file has the dimensions of CBIG's 1 mm FSL-MNI152 volume and has been renamed, so it is a copy as downloaded under a shorter name. Cite Schaefer A, Kong R, Gordon EM, Laumann TO, Zuo X-N, Holmes AJ, Eickhoff SB, Yeo BTT (2018), "Local-Global Parcellation of the Human Cerebral Cortex from Intrinsic Functional Connectivity MRI", *Cerebral Cortex* 28(9):3095-3114, https://doi.org/10.1093/cercor/bhx179 . |
| `thal_profiles.npz` | 7.7 KB | derived in this repository by `lab.thalamus.profiles()` from the three files above. Delete it and it is recomputed. It is a summary of Brainnetome data, so treat it as carrying the same terms. |

## What is still missing

`data/` outside this directory is covered by [`../SOURCES.md`](../SOURCES.md),
which credits MICA-MICs and records that the PET receptor maps and the HCP group
connectome tables are still uncredited with their terms unchecked. There are no
checksums for anything in `data/`, so nothing here proves a file is unmodified
since download.
