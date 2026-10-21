library(data.table)
library(ggsankey)
library(Matrix)
library(Seurat)
library(magrittr)
library(ggplot2)
library(reticulate)
# Define Python reading functions
py_run_string("
import anndata
import torch
import scanpy as sc

def read_h5ad(path):
    adata = anndata.read_h5ad(path)
    return adata

def get_keys(x):
    return list(x.keys())

def save_model(model, path):
    torch.save(model.state_dict(), path)
")

adata_to_sdata = function(adata, layers=c()) {
    counts = as(t(data.matrix(adata$layers['counts'])), "dgCMatrix")
    dimnames(counts) = list(as.character(adata$var_names$values), as.character(adata$obs_names$values))
    
    sdata <- CreateSeuratObject(
        counts = counts,
        meta.data = as.data.frame(adata$obs),  # automatically import obs data
        assay = "RNA"
    )
    
    sdata[["RNA"]] <- AddMetaData(object = sdata[["RNA"]], metadata = as.data.frame(adata$var),   col.name = colnames(adata$var))
    
    # Add PCA
    if ("X_pca" %in% py$get_keys(adata$obsm)) {
        pca_emb <- adata$obsm['X_pca']
        rownames(pca_emb) <- colnames(sdata)
        sdata[["pca"]] <- CreateDimReducObject(
            embeddings = pca_emb,
            loadings = adata$varm['PCs'],  # add PCA loadings
            key = "PC_",
            assay = "RNA"
        )
    }
    
    # Add UMAP
    if ("X_umap" %in% py$get_keys(adata$obsm)) {
        umap_emb <- adata$obsm['X_umap']
        rownames(umap_emb) <- colnames(sdata)
        
        sdata[["umap"]] <- CreateDimReducObject(
            embeddings = umap_emb,
            key = "UMAP_",
            assay = "RNA"
        )
    }
    
    # Add neighbors connectivity and distance graphs
    if ("connectivities" %in% py$get_keys(adata$obsp)) {
        connectivities <- as(data.matrix(adata$obsp['connectivities']), "dgCMatrix")
        colnames(connectivities) <- colnames(sdata)
        rownames(connectivities) <- colnames(sdata)
        sdata@graphs$RNA$connectivities = connectivities
    }
    
    if ("distances" %in% py$get_keys(adata$obsp)) {
        distances <- as(data.matrix(adata$obsp['distances']), "dgCMatrix")
        colnames(distances) <- colnames(sdata)
        rownames(distances) <- colnames(sdata)
        sdata@graphs$RNA$distances <- distances
    }
    
    # ----------------------------
    # 5. Process unstructured data (uns)
    # ----------------------------
    # Convert uns to Seurat's misc
    uns_data <- list()
    if ("hvg" %in% names(adata$uns)) {
        uns_data$hvg <- py_to_r(adata$uns$hvg)  # convert Python object
    }
    if ("leiden" %in% names(adata$uns)) {
        uns_data$leiden <- py_to_r(adata$uns$leiden)
    }
    # Add other uns fields...
    sdata@misc$uns <- uns_data
    
    sdata@assays$RNA$data = as(t(data.matrix(adata$X)), "dgCMatrix")
    
    for (x in py$get_keys(adata$layers)) {
      if((grepl("koff|kon|ksyn|scale_counts", x))) {
        sdata = SetAssayData(sdata, layer = x, new.data = t(data.matrix(adata$layers[x])), assay="RNA")
      }
    }
   sdata
}


myFindMarkers <- function(object,
                                ident.1,
                                ident.2 = NULL,
                                group.by = NULL,
                                layer = NULL,
                                assay = NULL,
                                min.pct = 0.1,
                                genes = NULL,
                                min_val = 0) {

  if (!inherits(object, "Seurat"))
    stop("Only Seurat v5 objects supported.")

  assay  <- assay %||% DefaultAssay(object)
  layer  <- layer %||% "data"

  # 1️⃣ Generate cell groups according to group.by -------------------------------
  if (!is.null(group.by)) {
    if (!group.by %in% colnames(object@meta.data))
      stop("group.by column not found in meta.data.")
    groups <- object@meta.data[[group.by]]
    levels <- unique(groups)

    # Support numeric/character ident
    ident.1 <- as.character(ident.1)
    if (!ident.1 %in% levels)
      stop("ident.1 not found in group.by column.")

    cells1 <- colnames(object)[groups == ident.1]

    if (is.null(ident.2)) {
      cells2 <- colnames(object)[groups != ident.1]
    } else {
      ident.2 <- as.character(ident.2)
      if (!ident.2 %in% levels)
        stop("ident.2 not found in group.by column.")
      cells2 <- colnames(object)[groups == ident.2]
    }
  } else {
    # If group.by is not provided, treat ident.1/ident.2 directly as cell-name vectors
    cells1 <- intersect(ident.1, colnames(object))
    cells2 <- if (is.null(ident.2)) setdiff(colnames(object), cells1) else
              intersect(ident.2, colnames(object))
  }

  if (length(cells1) == 0 || length(cells2) == 0)
    stop("One of the cell sets is empty.")

  # 2️⃣ Take the layer and compute the differential ----------------------------
  mat = GetAssayData(object, assay = assay, layer=layer)
  if (inherits(mat, "DelayedArray") || inherits(mat, "HDF5Matrix"))
    mat <- as.matrix(mat)

  frac1 <- Matrix::rowMeans(mat[, cells1] > min_val)
  frac2 <- Matrix::rowMeans(mat[, cells2] > min_val)
  keep  <- which(pmax(frac1, frac2) >= min.pct)
  if (!is.null(genes)) keep = rownames(mat) %in% genes
  if (length(keep) == 0) {
    warning("No genes pass min.pct threshold.")
    return(data.frame())
  }

  mat   <- mat[keep, , drop = FALSE]
  mean1 <- Matrix::rowMeans(mat[, cells1])
  mean2 <- Matrix::rowMeans(mat[, cells2])
  logfc <- log2((mean1 + 1e-9)/(mean2 + 1e-9))

  pvals <- apply(mat, 1, function(z) {
    wilcox.test(z[cells1], z[cells2])$p.value
  })

  res <- data.table(
    gene       = rownames(mat),
    p_val      = pvals,
    p_val_adj  = p.adjust(pvals, "BH"),
    mean1 = mean1,
    mean2 = mean2,  
    avg_log2FC = logfc,
    pct.1      = frac1[keep],
    pct.2      = frac2[keep]
  )

  res[order(res$p_val_adj), ]
}
