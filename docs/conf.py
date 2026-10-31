# -*- coding: utf-8 -*-
"""Sphinx configuration for the BurstKin documentation.

The API page is written explicitly rather than imported with autodoc, so the
Read the Docs build does not need the heavy scientific stack (torch, scanpy,
numba, scvelo).  If autodoc is enabled later, install the package in
``docs/requirements.txt`` and remove ``autodoc_mock_imports``.
"""

import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

project = "BurstKin"
copyright = "2026, liqg3"
author = "liqg3"
release = "0.1.0"
version = "0.1"

extensions = [
    "myst_nb",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
]

nb_execution_mode = "off"
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 3

html_theme = "sphinx_rtd_theme"
language = "en"
master_doc = "index"
exclude_patterns = ["_build", "**.ipynb_checkpoints", "notebooks/*.ipynb"]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "anndata": ("https://anndata.readthedocs.io/en/latest/", None),
}
