"""Export key demo.ipynb figures to assets/ for the README."""

from __future__ import annotations

import base64
from pathlib import Path

import nbformat

ASSETS = Path("assets")
TARGETS = [
    {
        "name": "topologies.png",
        "markers": ("draw_networkx", "spring_layout"),
        "description": "three network topologies side-by-side (Section 1)",
    },
    {
        "name": "phase_transition.png",
        "markers": ("final_sizes", "Phase transition"),
        "description": "phase transition / epidemic threshold plot (Section 4)",
    },
    {
        "name": "rollout_analysis.png",
        "markers": ("conservation_violation_per_step", "Mean infected fraction"),
        "description": "three-panel rollout analysis (Section 6.4)",
    },
]


def first_png_output(cell) -> bytes | None:
    for output in cell.get("outputs", []):
        if output.get("output_type") != "display_data":
            continue
        data = output.get("data", {})
        if "image/png" in data:
            return base64.b64decode(data["image/png"])
    return None


def main() -> None:
    nb = nbformat.read("demo.ipynb", as_version=4)
    ASSETS.mkdir(exist_ok=True)

    for target in TARGETS:
        matched_index = None
        for index, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            if all(marker in cell.source for marker in target["markers"]):
                matched_index = index
                break

        if matched_index is None:
            raise SystemExit(f"Could not find cell for {target['name']}")

        png_bytes = first_png_output(nb.cells[matched_index])
        if png_bytes is None:
            raise SystemExit(
                f"Cell {matched_index} matched for {target['name']} "
                f"but has no image/png output"
            )

        out_path = ASSETS / target["name"]
        out_path.write_bytes(png_bytes)
        print(
            f"{target['description']}: cell {matched_index} -> {out_path} "
            f"({len(png_bytes):,} bytes)"
        )


if __name__ == "__main__":
    main()
