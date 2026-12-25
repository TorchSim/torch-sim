"""Draw a treemap of TorchSim's modules for the readme (SVG) and API reference (HTML).

Run with `uv run docs/_static/draw_pkg_treemap.py`
"""

# /// script
# dependencies = ["matterviz[export] @ git+https://github.com/janosh/matterviz#subdirectory=extensions/python"]
# ///

import os
from typing import Any

import matterviz as mv


# matterviz's palette with sky blue for pink and some colors darker behind white labels
COLORS = (
    *("#4e79a7", "#e8811f", "#e15759", "#62a8a3", "#59a14f"),
    *("#edc949", "#af7aa1", "#56a8d8", "#9c755f", "#a39891"),
)


def count_lines(node: dict[str, Any]) -> int:
    """Number of lines in a module or subpackage."""
    return node.get("value") or sum(map(count_lines, node["children"]))


static_dir = os.path.dirname(__file__)
treemap = mv.pkg_hierarchy(
    f"{static_dir}/../../torch_sim",
    label_text="label+value+percent",
    label_align="top-left",
    label_max_font_size=24,
    parent_label_font_size=17,
    padding_top=24,
    padding=dict.fromkeys("tblr", 8),
    # the title's gray reads on GitHub's light and dark pages
    css="height: 600px; --treemap-label-color: white; color: #7d8590",
)
pkg = treemap.data
treemap.title = f"torch-sim package structure: {count_lines(pkg):,} lines (100%)"
for idx, node in enumerate(sorted(pkg["children"], key=count_lines, reverse=True)):
    node["color"] = COLORS[idx % len(COLORS)]
treemap.to_img(f"{static_dir}/torch-sim-pkg-treemap.svg", width=1000)
treemap.to_html(f"{static_dir}/torch-sim-pkg-treemap.html")
