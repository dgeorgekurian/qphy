import sys
from pathlib import Path

sys.path.insert(0, str(Path("../../src").resolve()))

project = "qphy"
author = "Deepu George Kurian"
copyright = "2026, Deepu George Kurian"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx_markdown_builder",
]

napoleon_numpy_docstring = True

markdown_flavor = "github"
markdown_anchor_signatures = True
markdown_http_base = "https://github.com/dgeorgekurian/qphy/wiki/"

exclude_patterns = ["_build", "build"]

# Table of contents
toc_object_entries = True
toc_object_entries_show_parents = "hide"