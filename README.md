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
# adata.layers['kon']  — promoter activation rate
# adata.layers['koff'] — promoter inactivation rate
# adata.layers['ksyn'] — synthesis rate

# Convenience definitions (compute from raw parameters):
# burst frequency = (kon * koff) / (kon + koff)
# burst size = ksyn / koff
```

## Model

Beta-Poisson 3-parameter model: X ~ Poisson(ksyn × z), z ~ Beta(kon, koff)
