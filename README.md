# sckinet — Single-Cell Kinetic Inference Toolbox

Infer transcriptional burst parameters (kon, koff, ksyn) from scRNA-seq data using deep learning.

## Quick start

```python
import sckinet

# Read data
adata = sckinet.read_cellranger_h5("filtered_feature_bc_matrix.h5")

# Preprocess (PCA, KNN, UMAP)
adata = sckinet.preprocess_data(adata)

# Train model
model = sckinet.train(adata, model_name="BP3")

# Predict burst parameters
adata = sckinet.predict(adata, model)

# Results in adata.layers
# adata.layers['BP3_bfreq'] — burst frequency (kon)
# adata.layers['BP3_bsize'] — burst size
# adata.layers['BP3_ksyn']  — synthesis rate
```

## Model

Beta-Poisson 3-parameter model: X ~ Poisson(ksyn × z), z ~ Beta(kon, koff)
