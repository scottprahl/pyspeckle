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

**pyspeckle** is a Python library for generating and analyzing laser speckle fields.
It provides reproducible numerical implementations of physically motivated speckle models used in
optical metrology, coherent imaging, and biomedical photonics.

The methods implemented in this package are derived from Duncan and
Kirkpatrick's *Algorithms for simulation of speckle (laser and otherwise)*
(2008), cited below.
The package provides:

- **fully developed speckle** in one, two, or three dimensions, polarized
  (exponential irradiance, contrast 1) or unpolarized (gamma-2, contrast 1/√2)
- **objective and subjective speckle**, which share one construction: the
  aperture is the illuminated spot for objective speckle and the imaging pupil
  for subjective speckle.  Ellipses, rectangles, and annuli are built in, and
  any other pupil can be supplied as an array
- **dynamic speckle**: rigid translation by any fraction of a pixel per frame,
  uniform strain of an imaged target, decorrelation in place to a chosen sequence of correlation coefficients
  (the Gaussian copula of Duncan & Kirkpatrick), and the boiling seen in the
  focal plane as the target moves
- **OCT B-scans** whose contrast and mean irradiance fall with depth
- **correlated Gaussian fields and phase screens** for rough surfaces and
  partially developed speckle
- **analysis**: local contrast, autocorrelation, and plots of first- and
  second-order statistics

Scientific Context
------------------

Coherent imaging systems—including SAR, OCT, ultrasound, ESPI, and laser speckle contrast
imaging—produce granular interference patterns defined by the random phase relationships of scattered waves.

Representative Outputs
----------------------

1D speckle
~~~~~~~~~~

.. image:: https://raw.githubusercontent.com/scottprahl/pyspeckle/main/docs/images/oneD_example.png
   :alt: synthetic 1D speckle intensity profile

2D speckle
~~~~~~~~~~

.. image:: https://raw.githubusercontent.com/scottprahl/pyspeckle/main/docs/images/twoD_speckle.png
   :alt: simulated 2D speckle field

Documentation
-------------

Full documentation and algorithm demonstrations are available at:

https://pyspeckle2.readthedocs.io

Try in JupyterLite (no install required):

https://scottprahl.github.io/pyspeckle/


Installation
------------

``pip``::

   pip install pyspeckle

``conda``::

   conda install -c conda-forge pyspeckle


Quick start
-----------

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np
   import pyspeckle

   # a 256 x 256 pattern with four pixels across the smallest speckle
   speckle = pyspeckle.create_exponential((256, 256), 4, rng=0)

   # contrast over 7 x 7 windows, and of the whole pattern (close to 1)
   local, overall = pyspeckle.local_contrast(speckle, np.ones((7, 7)))

   pyspeckle.statistics_plot(speckle)
   plt.show()


Dynamic speckle
---------------

These generators return a sequence with frames on the last axis, so
``sequence[:, :, k]`` is frame ``k``. A scalar shift or strain acts along the
horizontal (x) direction.

.. code-block:: python

   import pyspeckle

   shape = (64, 64)

   # Move the same pattern half a pixel to the right per frame.
   translated = pyspeckle.create_translating_speckle(
       shape, 4, shift=0.5, frames=5, rng=0
   )

   # Choose each frame's intensity correlation with the reference frame.
   wanted = [1, 0.75, 0.5, 0.25, 0]
   decorrelated, measured = pyspeckle.create_decorrelating_speckle(
       shape, 4, correlation=wanted, rng=0
   )

   # Add 1% horizontal strain per frame to an imaged target.
   strained = pyspeckle.create_deformed_speckle(
       shape, 4, frames=5, strain=0.01, rng=0
   )

The `2D speckle notebook <https://github.com/scottprahl/pyspeckle/blob/main/docs/2D-Speckle.ipynb>`_
plots each sequence and explains how translation, decorrelation, and deformation
change the pattern.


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

License
-------

``pyspeckle`` is released under the MIT License. Contributions are welcome.
