# Installation

## Requirements

- Python 3.10 or newer
- A working PyTorch installation (CPU or CUDA)
- scanpy / AnnData for data handling
- scvelo is required only for the burst-velocity module

## From PyPI

```bash
pip install burstkin
```

## Development install

From the repository root:

```bash
git clone <repository-url> burstkin
cd burstkin
pip install -e ".[dev]"
```

The development extra installs `pytest` and `nbdime`.  Tests can then be run
with:

```bash
pytest
```

## GPU

Training uses PyTorch.  Set `CUDA_VISIBLE_DEVICES` to choose a GPU, or pass
`device="cpu"` to {func}`burstkin.train` on a CPU-only machine.

## Documentation and tutorials

The documentation is built with Sphinx and MyST:

```bash
pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```

The three executed tutorials are in `docs/tutorials/`; the Sphinx build renders
them with their stored outputs. The Read the Docs configuration is
`.readthedocs.yaml` at the repository root.
