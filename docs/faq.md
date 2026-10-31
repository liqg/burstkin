# FAQ

**Which model should I use?**
The supported names are `BP3K`, `BP3D`, `BP3R`, `NB2D` and `NB2R`.  `BP3K`
is the default for new training runs and the paper's formal kinetic
parameterisation.  `BP3D`, `BP3R`, `NB2D` and `NB2R` are comparators.

**Why do you call the rates “effective”?**
Each cell's features are summaries of its local neighbourhood, so the fitted
rates describe an effective, neighbourhood-smoothed process rather than
microscopic rate constants.

**Is `koff` identifiable?**
Not in absolute scale.  Simulation shows partial rank recovery of `koff` on an
expression-coupled manifold, but its absolute scale is not identified.  We do
not interpret `koff` causally.  Burst frequency and `p_on` are recovered at
rank level on the manifold and, for `p_on`, only at full sequencing depth.

**Why are there 31 features?**
The final V3 set adds five scale-free distribution-shape features to the 26
base neighbourhood features: zero fraction, log1p Fano factor, log1p CV²,
signed log1p skewness, and signed log1p excess kurtosis.  V1 (26 features) is
retained for legacy checkpoints.

**How do I choose the library-size target?**
`denoised_expression` defaults to the median library size.  Pass `target_sum=`
explicitly if your preprocessing used a different target.

**What is the difference between `strict_null` and `count_shuffle`?**
`strict_null` permutes the fitted BP3 parameters across cells and resamples
counts; it removes all population structure.  `count_shuffle` permutes
observed counts across cells and removes the depth gradient.  The latter is a
diagnostic, not a primary null.

**Can I use a custom model/feature extractor?**
Yes, but the fast prediction path may fall back to the gene-parallel path for
unsupported classes.  See `burstkin.predict` and `burstkin.is_supported`.

**How do I cite BurstKin?**
See the repository's citation information; a DOI will be added at publication.
