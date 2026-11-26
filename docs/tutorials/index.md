# Tutorials

Three executed tutorials follow the paper's order of analysis:

- **NASC-seq2:** denoising representation -> residual velocity -> state transitions.
- **Gastrulation E7.5:** local NB2D representation -> residual velocity -> cluster transitions.
- **Arabidopsis root:** NB2D velocity -> QC-niche and within-lineage MEM transitions.

The notebooks contain the executable source and stored outputs. Sphinx/MyST-NB
renders them into the documentation site; no separate HTML copies are kept in
the repository.

| Tutorial | Data | Notebook |
|---|---|---|
| NASC-seq2 fibroblasts | 8,789 cells x 14,642 genes | {doc}`nasc_seq2` |
| Mouse gastrulation E7.5 | 7,202 cells x 53,801 genes | {doc}`gastrulation_e75` |
| Arabidopsis root tip | 5,475 nuclei x 23,409 genes | {doc}`arabidopsis_root` |

```{toctree}
:maxdepth: 1
:hidden:

nasc_seq2
gastrulation_e75
arabidopsis_root
```

## Run summary

| Tutorial | Run | Key output |
|---|---|---|
| NASC-seq2 | 51 s; prepared object | 3/0/1 selected edges |
| Gastrulation E7.5 | 14.3 min; 200 training steps | known 5/1/0; candidates 3/0/0 |
| Arabidopsis root | 9.5 min; 600 training steps | QC 4/0/1; MEM18 17/0/1 |

The gastrulation tutorial uses 200 training steps (the paper uses 600), so its
edge counts are not the paper's Fig. 4 counts. The root tutorial uses 600 steps
and reproduces the per-cell Fig. 5 QC/MEM headline counts with the v3 labels;
v3 and v6 annotation boundaries differ, so the per-arrow cell-type mapping is
not identical.

## Data

Data are not stored in this repository. The full processed objects total about
6.1 GB; a counts-only export is about 222 MB and a counts + spliced/unspliced
export is about 513 MB.

| Dataset | Source | Tutorial input |
|---|---|---|
| NASC-seq2 | Hendriks et al. (2024), *Nature Cell Biology* | prepared object with counts, spliced/unspliced, `r`, `b` and velocity layers |
| Gastrulation E7.5 | scVelo dataset | raw `spliced` / `unspliced` counts |
| Arabidopsis root | GEO GSE155304 / SRR12340624; Farmer et al. (2021) | processed object with counts, spliced/unspliced and v3 labels |

Measured compressed exports (gzip, with labels and gene names):

| Dataset | counts only | counts + spliced/unspliced |
|---|---:|---:|
| NASC-seq2 | 151 MB | 354 MB |
| Gastrulation E7.5 | 53 MB | 107 MB |
| Arabidopsis root | 18 MB | 52 MB |

Set the `DATA_PATH` / `BURSTKIN_*` variables at the top of each notebook to
point to your local copy. The notebooks use the current 0.2.0 API:
`run_velocity_pipeline` with `model_name="NB2D"`.
