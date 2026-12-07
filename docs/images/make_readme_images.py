#!/usr/bin/env python3
"""
Draw the figures shown in README.rst from the code shown in README.rst.

Every ``.. code-block:: python`` in the README that is followed directly by an
``.. image::`` of a file in docs/images is run in a fresh namespace, and the
figure it leaves behind is saved under that image's file name.  The README is
therefore the only copy of the code, and a figure cannot drift from the code
printed above it.  The examples pass ``rng=0``, so rerunning ``make readme``
reproduces the same images.

Run from docs/images, as ``make readme`` does.
"""

import pathlib
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  pylint: disable=wrong-import-position

README = pathlib.Path(__file__).resolve().parents[2] / "README.rst"

# a python code block, then (after blank lines) the image directive that shows its figure
BLOCK = re.compile(
    r"^\.\. code-block:: python\n\n(?P<code>(?:(?:   .*)?\n)+?)\n*"
    r"^\.\. image:: \S*/docs/images/(?P<image>\S+\.png)$",
    re.MULTILINE,
)


def main():
    """Run each illustrated README example and save its figure."""
    text = README.read_text(encoding="utf-8")
    blocks = list(BLOCK.finditer(text))
    if not blocks:
        raise SystemExit("no illustrated code blocks found in README.rst")

    for match in blocks:
        code = "\n".join(line[3:] for line in match["code"].splitlines())
        plt.close("all")
        # the examples end with plt.show(); here that means "save this figure"
        plt.show = lambda *args, **kwargs: None
        exec(compile(code, match["image"], "exec"), {"__name__": "__readme__"})  # pylint: disable=exec-used
        plt.gcf().savefig(match["image"], dpi=150, bbox_inches="tight")
        print("wrote", match["image"])


if __name__ == "__main__":
    main()
