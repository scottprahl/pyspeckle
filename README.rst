.. |test-badge| image:: https://github.com/scottprahl/pyspeckle/actions/workflows/test.yaml/badge.svg
   :target: https://github.com/scottprahl/pyspeckle/actions/workflows/test.yaml
   :alt: Testing

.. |coverage-badge| image:: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/scottprahl/pyspeckle/badges/coverage.json
   :target: https://github.com/scottprahl/pyspeckle/actions/workflows/test.yaml
   :alt: Coverage

.. |pypi-badge| image:: https://img.shields.io/pypi/v/pyspeckle?color=4c1
   :target: https://pypi.org/project/pyspeckle/
   :alt: PyPI

.. |pyversions-badge| image:: https://img.shields.io/pypi/pyversions/pyspeckle?color=4c1
   :target: https://pypi.org/project/pyspeckle/
   :alt: Python versions

.. |conda-badge| image:: https://img.shields.io/conda/vn/conda-forge/pyspeckle?label=conda&color=4c1
   :target: https://github.com/conda-forge/pyspeckle-feedstock
   :alt: Conda

.. |downloads-badge| image:: https://img.shields.io/pypi/dm/pyspeckle?color=4c1
   :target: https://pypi.org/project/pyspeckle/
   :alt: Downloads

.. |license-badge| image:: https://img.shields.io/github/license/scottprahl/pyspeckle?color=4c1
   :target: https://github.com/scottprahl/pyspeckle/blob/main/LICENSE.txt
   :alt: License

.. |readthedocs-badge| image:: https://readthedocs.org/projects/pyspeckle2/badge
   :target: https://pyspeckle2.readthedocs.io
   :alt: Docs

.. |doi-badge| image:: https://img.shields.io/badge/DOI-10.5281%2Fzenodo.8311677-4c1
   :target: https://doi.org/10.5281/zenodo.8311677
   :alt: DOI

.. |lite-badge| image:: https://img.shields.io/badge/try-JupyterLite-4c1.svg
   :target: https://scottprahl.github.io/pyspeckle/
   :alt: Try JupyterLite


pyspeckle
=========

=================  =====================================================================
**Testing**        |test-badge| |coverage-badge|
**Package**        |pypi-badge| |conda-badge| |pyversions-badge| |downloads-badge|
**Documentation**  |readthedocs-badge| |doi-badge| |license-badge|
**Explore**        |lite-badge|
=================  =====================================================================

Speckle is the random interference pattern formed whenever a coherent wave is
the sum of many contributions with random phases.  Its statistics are fixed
by that construction: a circular Gaussian field, exponential irradiance, and a
speckle size set by the aperture through which the field is observed.  The
same statistics therefore govern laser, SAR, ultrasound, and OCT imaging.  In
some of these, speckle is noise that limits resolution; in others, such as
speckle metrology and laser speckle contrast imaging, its motion and
decorrelation are the measurement.

**pyspeckle** simulates speckle with known statistics, so you can develop and
test the algorithms that remove it or rely on it, and it measures the same
statistics in real images.  It builds speckle the way nature does, as random
phases across an aperture carried by a Fourier transform and recorded as
irradiance, following the algorithms of Duncan and Kirkpatrick (2008).  One
function makes one-, two-, or three-dimensional patterns, the results are
tested against published theory, and every generator is reproducible from a
seed.

It provides

- **static speckle**: polarized or unpolarized, objective or subjective,
  from an elliptical, rectangular, or annular aperture or any pupil you supply
- **dynamic speckle**: patterns that translate, that decorrelate to a chosen
  sequence of correlation coefficients, or that boil
- **speckle from a deforming target**: translation, strain, rotation, tilt, or
  any displacement field, in or out of focus, as Yamaguchi (1981) derived
- **OCT B-scans** whose contrast and brightness fall with depth
- **correlated Gaussian fields and phase screens** for rough surfaces
- **analysis**: local contrast, autocorrelation, and plots of first- and
  second-order statistics


Installation
------------

``pip``::

   pip install pyspeckle

``conda``::

   conda install -c conda-forge pyspeckle

Or try it in the browser with nothing to install:
https://scottprahl.github.io/pyspeckle/


Quick start
-----------

A speckle pattern needs two numbers: its shape, given as for ``np.ones``, and
the number of pixels across the smallest speckle.  ``statistics_plot`` shows
the pattern, its histogram on linear and log axes, and its power spectrum.  The
contrast, the standard deviation over the mean, is 1 for fully developed
speckle.

.. code-block:: python

   import matplotlib.pyplot as plt
   import pyspeckle

   # a 201 x 201 image with 2 pixels across the smallest speckle
   speckle = pyspeckle.create_exponential((201, 201), 2, rng=0)
   pyspeckle.statistics_plot(speckle)
   plt.show()

.. image:: https://raw.githubusercontent.com/scottprahl/pyspeckle/main/docs/images/twoD_speckle.png
   :alt: a simulated 2D speckle image with its histogram, power spectrum, and contrast

Give an integer instead of a pair and the same function makes a trace; give
three integers and it makes a volume.

.. code-block:: python

   import matplotlib.pyplot as plt
   import pyspeckle

   # 2000 samples with 4 samples across the smallest speckle
   speckle = pyspeckle.create_exponential(2000, 4, rng=0)
   pyspeckle.statistics_plot(speckle)
   plt.show()

.. image:: https://raw.githubusercontent.com/scottprahl/pyspeckle/main/docs/images/oneD_speckle.png
   :alt: a synthetic 1D speckle trace with its histogram, power spectrum, and contrast

`How pyspeckle fits together
<https://pyspeckle2.readthedocs.io/en/latest/architecture.html>`__ explains,
with diagrams, how every generator makes speckle, how the modules relate, and
the conventions they share.


Examples
--------

Each example below is complete: run it and you get the figure under it.  The
generators return irradiance scaled to a maximum of one (the OCT B-scan
excepted) and take ``rng``, a seed or ``numpy.random.Generator``, for
reproducible output.

Synthetic aperture radar (SAR)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A single-look SAR image of a distributed target is fully developed speckle,
with contrast 1.  Averaging *L* independent looks trades resolution for a
contrast of 1/√L:

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np
   import pyspeckle

   rng = np.random.default_rng(0)
   looks = [pyspeckle.create_exponential((256, 256), 2, rng=rng) for _ in range(4)]
   single, multi = looks[0], np.mean(looks, axis=0)

   fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
   for ax, image, name in zip(axes, (single, multi), ("single look", "four looks")):
       ax.imshow(image, cmap="gray", vmax=3 * image.mean())
       ax.set_title(f"{name}, contrast {image.std() / image.mean():.2f}")
       ax.axis("off")
   plt.show()

.. image:: https://raw.githubusercontent.com/scottprahl/pyspeckle/main/docs/images/sar.png
   :alt: a single-look and a four-look simulated SAR image

Optical coherence tomography (OCT)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In a B-scan the rows are depth.  Multiply scattered light lowers the speckle
contrast from 1 at the surface toward 1/√2, while the mean signal decays as
exp(-μ\ :sub:`eff` z):

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np
   import pyspeckle

   # aorta by default: mua = 2/cm, musp = 30/cm, 1/300 cm per row
   image, depth, contrast = pyspeckle.create_oct_speckle((256, 256), 4, rng=0)
   measured = image.std(axis=1) / image.mean(axis=1)

   fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
   ax1.imshow(10 * np.log10(image), cmap="gray", vmin=-60, aspect="auto", extent=(0, 256, 10 * depth[-1], 0))
   ax1.set_title("B-scan, 60 dB dynamic range")
   ax1.set_xlabel("lateral position (pixels)")
   ax1.set_ylabel("depth (mm)")
   ax2.plot(10 * depth, measured, ".", label="measured in each row")
   ax2.plot(10 * depth, contrast, "r", label="expected")
   ax2.set_xlabel("depth (mm)")
   ax2.set_ylabel("speckle contrast")
   ax2.legend()
   plt.show()

.. image:: https://raw.githubusercontent.com/scottprahl/pyspeckle/main/docs/images/oct.png
   :alt: a simulated OCT B-scan and its speckle contrast falling with depth

Medical ultrasound
~~~~~~~~~~~~~~~~~~

B-mode images display the envelope (amplitude) of the echo, which for fully
developed speckle is Rayleigh distributed, with a mean-to-standard-deviation
ratio of 1.91.  The resolution cell is finer in depth than laterally, so the
speckle is elongated across the image:

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np
   import pyspeckle

   # rows are depth; alpha = 3 makes speckle three times longer laterally
   envelope = np.sqrt(pyspeckle.create_exponential((256, 256), 4, alpha=3, rng=0))
   bmode = 20 * np.log10(envelope / envelope.max())  # log-compressed display, dB

   fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
   ax1.imshow(bmode, cmap="gray", vmin=-40)
   ax1.set_title("B-mode image, 40 dB dynamic range")
   ax1.axis("off")

   # the Rayleigh distribution, for an envelope scaled to unit mean
   a = np.linspace(0, 3.5, 100)
   ax2.hist((envelope / envelope.mean()).ravel(), bins=60, density=True, color="gray")
   ax2.plot(a, np.pi / 2 * a * np.exp(-np.pi / 4 * a**2), "r", label="Rayleigh")
   ax2.set_title(f"envelope mean / std = {envelope.mean() / envelope.std():.2f}")
   ax2.set_xlabel("envelope / mean")
   ax2.legend()
   plt.show()

.. image:: https://raw.githubusercontent.com/scottprahl/pyspeckle/main/docs/images/ultrasound.png
   :alt: a simulated B-mode ultrasound image and its Rayleigh envelope histogram

Speckle metrology (ESPI, speckle photography, digital image correlation)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These methods measure deformation from how the speckle of an imaged surface
moves, and they fail when it decorrelates.  ``create_deformed_speckle`` moves
the surface itself and images it again for each frame, so both effects come
out as Yamaguchi derived them.  Here the target rotates by 2 mrad per frame,
and the speckle near the edge moves farther, and decorrelates sooner, than the
speckle at the centre:

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np
   import pyspeckle

   cube = pyspeckle.create_deformed_speckle((256, 256), 4, frames=9, rotation=0.002, rng=0)

   def correlation(a, b):
       return np.corrcoef(a.ravel(), b.ravel())[0, 1]

   # two 64 x 64 regions, (row, column) of the top left corner
   regions = {"centre": (96, 96), "edge": (0, 96)}
   frames = range(cube.shape[-1])

   fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
   ax1.imshow(cube[..., 0] ** 0.5, cmap="gray")
   ax1.set_title("frame 0 and the two regions compared")
   ax1.axis("off")
   for name, (y, x) in regions.items():
       ax1.add_patch(plt.Rectangle((x, y), 64, 64, fill=False, color="C0" if name == "centre" else "C1", lw=2))
       patch = cube[y : y + 64, x : x + 64]
       ax2.plot(frames, [correlation(patch[..., 0], patch[..., k]) for k in frames], "o-", label=name)
   ax2.set_xlabel("frame (2 mrad each)")
   ax2.set_ylabel("correlation with frame 0")
   ax2.legend()
   plt.show()

.. image:: https://raw.githubusercontent.com/scottprahl/pyspeckle/main/docs/images/metrology.png
   :alt: speckle from a rotating target and its correlation at the centre and edge

Strain, translation, tilt, defocus, point-source illumination, magnification,
non-telecentric imaging, and any displacement field you supply are keyword
arguments too; the docstring lists them all.  For example:

.. code-block:: python

   import numpy as np
   import pyspeckle

   # in-plane and out-of-plane translation lit by a point source 2000 pixels
   # above the target, imaged 500 pixels out of focus
   cube = pyspeckle.create_deformed_speckle(
       (256, 256), 4, frames=2, translation=(0, 2), axial=5, source=(0, 0, 2000), defocus=-500, rng=0
   )

   # a local bulge that also pushes out of plane, lit from 17 degrees off the normal
   def bulge(k, y, x):
       w = k * 2 * np.exp(-(x**2 + y**2) / 50**2)
       return 0 * w, w, 10 * w  # displacement along y, x, and toward the lens

   cube = pyspeckle.create_deformed_speckle((256, 256), 4, frames=2, displacement=bulge, illumination=0.3, rng=0)

Laser speckle contrast imaging (LSCI)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Moving scatterers such as blood cells make speckle boil.  A camera exposure
averages the changing pattern, and the shorter the decorrelation time compared
with the exposure, the lower the contrast.  LSCI displays the local contrast,
computed over small windows, as a map of flow:

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np
   import pyspeckle

   # 129 frames take the pattern from fully correlated to fully decorrelated
   cube, correlation, theory = pyspeckle.create_boiling_speckle((128, 128), 4, rng=0)

   fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
   for ax, n in zip(axes, (1, 32, 128)):
       exposure = cube[..., :n].mean(axis=-1)
       local, overall = pyspeckle.local_contrast(exposure, np.ones((7, 7)))
       ax.imshow(exposure, cmap="gray")
       ax.set_title(f"{n}-frame exposure, contrast {overall:.2f}")
       ax.axis("off")
   plt.show()

.. image:: https://raw.githubusercontent.com/scottprahl/pyspeckle/main/docs/images/lsci.png
   :alt: boiling speckle averaged over longer exposures, with falling contrast

Moving and changing speckle
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Speckle can move without changing, as when a target slides past rigidly, or
change without moving, as when scatterers jostle in tissue.
``create_translating_speckle`` gives the first, by any fraction of a pixel per
frame; ``create_decorrelating_speckle`` gives the second, to any sequence of
correlation coefficients.  Both put the frame on the last axis, so
``sequence[:, :, k]`` is frame ``k``:

.. code-block:: python

   import matplotlib.pyplot as plt
   import pyspeckle

   # move the same pattern 0.5 pixel to the right per frame
   moving = pyspeckle.create_translating_speckle((128, 128), 4, shift=0.5, frames=17, rng=0)

   # change the pattern in place, to a chosen correlation with frame 0
   wanted = [1, 0.9, 0.75, 0.5, 0.25, 0.1, 0]
   changing, measured = pyspeckle.create_decorrelating_speckle((256, 256), 4, correlation=wanted, rng=0)

   fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 4.5))
   ax1.imshow(moving[64, :64, :].T, cmap="gray", aspect="auto")
   ax1.set_title("translating: one row of every frame")
   ax1.set_xlabel("x (pixels)")
   ax1.set_ylabel("frame")
   ax2.imshow(changing[..., 3], cmap="gray")
   ax2.set_title("decorrelating: frame 3")
   ax2.axis("off")
   ax3.plot(wanted, measured, "o")
   ax3.plot([0, 1], [0, 1], ":k")
   ax3.set_xlabel("requested correlation")
   ax3.set_ylabel("measured correlation")
   plt.show()

.. image:: https://raw.githubusercontent.com/scottprahl/pyspeckle/main/docs/images/dynamic.png
   :alt: translating speckle drawn as a space-time image, and decorrelating speckle with its measured correlation

``create_deformed_speckle``, in the metrology example above, adds strain,
rotation, tilt, and defocus to the motion.


Learning more
-------------

- `How pyspeckle fits together
  <https://pyspeckle2.readthedocs.io/en/latest/architecture.html>`__: the
  recipe every generator shares, how the modules relate, and the conventions
- the tutorial notebooks, in order: `Basics
  <https://github.com/scottprahl/pyspeckle/blob/main/docs/0-Basics.ipynb>`_,
  `1D <https://github.com/scottprahl/pyspeckle/blob/main/docs/1D-Speckle.ipynb>`_,
  `2D <https://github.com/scottprahl/pyspeckle/blob/main/docs/2D-Speckle.ipynb>`_, and
  `3D <https://github.com/scottprahl/pyspeckle/blob/main/docs/3D-Speckle.ipynb>`_,
  which also run in the browser at https://scottprahl.github.io/pyspeckle/
- the full documentation and API reference at https://pyspeckle2.readthedocs.io


Citation
--------

If you use ``pyspeckle`` in academic, instructional, or applied technical work,
please cite the software and the original algorithms paper below.

The software DOI shown here is Zenodo's **all-versions DOI**; it resolves to
the latest archived release. To cite the exact code you used, follow that DOI,
select your release in Zenodo's **Versions** list, and use its version-specific
DOI in your citation and BibTeX entry.

Software
~~~~~~~~

Prahl, S. (2026). *pyspeckle: Tools for objective and subjective laser speckle analysis*
(Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.8311677

Original algorithms
~~~~~~~~~~~~~~~~~~~

Duncan, D. D., & Kirkpatrick, S. J. (2008). Algorithms for simulation of
speckle (laser and otherwise). In V. V. Tuchin & L. V. Wang (Eds.),
*Complex Dynamics and Fluctuations in Biomedical Photonics V*, Proceedings of
SPIE **6855**, 685505. https://doi.org/10.1117/12.760518

Speckle from a deforming target
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Yamaguchi, I. (1981). Speckle displacement and decorrelation in the
diffraction and image fields for small object deformation. *Optica Acta*,
**28**\ (10), 1359–1376. https://doi.org/10.1080/713820454


BibTeX
~~~~~~

.. code-block:: bibtex

   @software{pyspeckle_prahl_2026,
     author    = {Scott Prahl},
     title     = {pyspeckle: Tools for objective and subjective laser speckle analysis},
     year      = {2026},
     version   = {1.0.0},
     doi       = {10.5281/zenodo.8311677},
     url       = {https://github.com/scottprahl/pyspeckle},
     publisher = {Zenodo}
   }

   @inproceedings{duncan_kirkpatrick_2008,
     author    = {Donald D. Duncan and Sean J. Kirkpatrick},
     title     = {Algorithms for simulation of speckle (laser and otherwise)},
     booktitle = {Complex Dynamics and Fluctuations in Biomedical Photonics V},
     editor    = {Valery V. Tuchin and Lihong V. Wang},
     volume    = {6855},
     pages     = {685505},
     year      = {2008},
     publisher = {SPIE},
     doi       = {10.1117/12.760518}
   }

   @article{yamaguchi_1981,
     author    = {Ichirou Yamaguchi},
     title     = {Speckle displacement and decorrelation in the diffraction and
                  image fields for small object deformation},
     journal   = {Optica Acta},
     volume    = {28},
     number    = {10},
     pages     = {1359--1376},
     year      = {1981},
     doi       = {10.1080/713820454}
   }

License
-------

``pyspeckle`` is released under the MIT License. Contributions are welcome.
