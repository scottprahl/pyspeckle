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

The methods implemented in this package are derived from Duncan & Kirkpatrick  
(*Algorithms for simulation of speckle (laser and otherwise)*, Proc. SPIE 6855, 2008).
These algorithms unify a variety of simulation approaches across:

- **objective speckle** (non-imaged fields),
- **subjective speckle** (imaged fields),
- **static speckle**, and
- **dynamic speckle** including translation, strain, boiling, and decorrelation.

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


Citation
--------

If you use ``pyspeckle`` in academic, instructional, or applied technical work, please cite:

Prahl, S. (2026). *pyspeckle: Tools for objective and subjective laser speckle analysis*
(Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.8311677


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

License
-------

``pyspeckle`` is released under the MIT License. Contributions are welcome.
