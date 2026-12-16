"""Draw a treemap of TorchSim's modules for the readme (SVG) and API reference (HTML).

Run with `uv run docs/_static/draw_pkg_treemap.py`
"""

# /// script
# dependencies = ["matterviz[export] @ git+https://github.com/janosh/matterviz#subdirectory=extensions/python"]
# ///

import os

import matterviz as mv


static_dir = os.path.dirname(__file__)
treemap = mv.py_pkg_hierarchy(
    f"{static_dir}/../../torch_sim", label_text="label+value", label_align="top-left"
)
treemap.to_img(f"{static_dir}/torch-sim-pkg-treemap.svg", width=1000)
treemap.to_html(f"{static_dir}/torch-sim-pkg-treemap.html")
