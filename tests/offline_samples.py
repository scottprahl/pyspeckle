"""Read the images used in the notebooks from this checkout.

The notebooks download their images from GitHub, so that a reader can run one
on its own.  Every one of those files is also in ``docs/images``, so the tests
replace the function that the notebooks download with.  This does not depend on
the network, and tests the images in this checkout instead of the published
ones.  ``conftest.py`` calls ``install()`` in the kernel of every notebook.
"""

import functools
import urllib.parse
import urllib.request
from pathlib import Path

SAMPLES = Path(__file__).resolve().parent.parent / "docs" / "images"
PREFIX = "https://github.com/scottprahl/pyspeckle/raw/main/docs/images/"


def local_copy(url):
    """Return the path of the image at a URL, or None if the URL is somewhere else."""
    text = str(getattr(url, "full_url", url))
    if not text.startswith(PREFIX):
        return None
    path = SAMPLES / urllib.parse.unquote(text[len(PREFIX) :])
    if not path.is_file():
        raise FileNotFoundError(f"{path.name} is used in a notebook but is not in docs/images")
    return path


def install():
    """Serve images from this checkout until python exits."""
    original = urllib.request.urlopen

    @functools.wraps(original)
    def urlopen(url, *args, **kwargs):
        path = local_copy(url)
        return original(url, *args, **kwargs) if path is None else path.open("rb")

    urllib.request.urlopen = urlopen  # used by imageio
