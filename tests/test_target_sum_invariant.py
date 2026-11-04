import pandas as pd
import pytest
from anndata import AnnData

import burstkin
from burstkin.models import sckModel


def _minimal_adata():
    return AnnData(
        obs=pd.DataFrame(
            {"library_size": [10.0, 20.0, 30.0]},
            index=["c0", "c1", "c2"],
        ),
        var=pd.DataFrame(index=["g0"]),
    )


def test_train_rejects_nonmedian_target_sum():
    adata = _minimal_adata()
    with pytest.raises(ValueError, match="target_sum is fixed"):
        burstkin.train(adata, target_sum=999.0)
    assert "burstkin_target_sum" not in adata.uns


def test_train_rejects_target_sum_in_loss_kwargs():
    adata = _minimal_adata()
    with pytest.raises(ValueError, match="loss_kwargs"):
        burstkin.train(adata, loss_kwargs={"target_sum": 20.0})


def test_sckmodel_rejects_target_sum_loss_override():
    with pytest.raises(ValueError, match="loss_kwargs"):
        sckModel(name="BP3R", input_dim=31,
                 loss_kwargs={"target_sum": 20.0})
