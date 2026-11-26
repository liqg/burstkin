# FAQ

**Which model should I use?**
`NB2D` is the current default for representation, denoising and velocity.
`BP3R` is supported for compatibility with legacy kinetic-layer workflows.
`BP3K`, `BP3D` and `NB2R` are legacy or comparator models.

**Why do you call the parameters “effective”?**
Each cell's features summarize its local neighbourhood, so the fitted
parameters describe an effective, neighbourhood-smoothed process rather than
microscopic rate constants. A single cell–gene count does not identify
molecular `kon`, `koff` and `ksyn`.

**Is `koff` identifiable?**
Not in absolute scale. The NB2D representation does not estimate a molecular
`koff`; the BP3-family effective coordinates are also not absolute molecular
rates. The package therefore reports effective frequency/size coordinates and
does not interpret `koff` causally.

**Why are there 31 features?**
The V3 set adds five scale-free distribution-shape features to the 26 base
neighbourhood features: zero fraction, log1p Fano factor, log1p CV², signed
log1p skewness, and signed log1p excess kurtosis. V1 (26 features) is retained
for legacy checkpoints.

**How do I choose the library-size target?**
NB2D uses the median library size as the depth reference. For count-scale
denoised values, multiply `mu = r * b` by `library_size / target_sum`.

**What is the difference between `strict_null` and `count_shuffle`?**
`strict_null` permutes the effective BP3 parameters across cells and resamples
counts; it requires `layers['kon'|'koff'|'ksyn']` and is a BP3-family null.
`count_shuffle` permutes observed counts across cells and is a depth-specific
diagnostic. Neither is an NB2D-specific null.

**Can I use a custom model/feature extractor?**
Yes, but the fast prediction path may fall back to the gene-parallel path for
unsupported classes. See `burstkin.predict` and the source docstrings.

**How do I cite BurstKin?**
See the repository's citation information; a DOI will be added at publication.
