Changelog
=========

1.1.1 (2026-12-23)
------------------
* restore the missing title in ``CITATION.cff``
* write the changelog as valid GitHub Markdown, so that it can be pasted into a release, with dates as YYYY-MM-DD
* move the Makefile targets shared with other packages to ``common.mk``
* add ``make citation`` and remove the citation workflow, so that a tagged release contains its own citation
* add ``make black``, ``html-check``, ``lite-check``, ``dist-check``, and ``wheel-test-X.Y``, and run the checks in ``make rcheck`` in parallel
* publish to PyPI only from a tag, after testing the built wheel
* rename ``tests/test_verification.py`` to ``tests/test_physverify.py``
* require 100% branch coverage, and run the lint and coverage jobs with Python 3.15
* replace the notebook test with a simpler MIT-licensed one, and test the notebooks in parallel
* ``make release-check`` also checks that the version is newer than every release
* test on Linux for each push, and on Linux, macOS, and Windows before a release, with the same workflow files as other packages
* read the image used in the notebooks from ``docs/images`` in ``make note-test``, so that a slow connection to GitHub cannot fail the tests

1.1.0 (2026-12-13)
------------------
* ``create_exponential``, ``create_from_aperture``, and ``create_unpolarized`` did not deliver the requested ``polarization`` when it was below one.  Each of the two patterns was divided by its own maximum before mixing, so their means differed; asking for 0.5 gave anything from about 0.25 to 0.7.  They are now mixed first and normalized once.  Seeded results with ``polarization < 1`` change, and their maximum is now exactly one; ``polarization=1`` is unchanged
* the error in Duncan & Kirkpatrick's eq. (12) is 0.015, not 0.012
* new ``tests/test_verification.py`` checks the numerics against references derived outside the package: exact results, conservation, convergence order, and ensemble statistics.  It runs only locally and is skipped on CI
* add ``physverify`` to the ``dev`` extra and a ``make physverify`` target that runs these tests; ``make rcheck`` calls it
* ``make rcheck`` tests before the slow documentation builds, builds the package once rather than twice, and always uses the Python version of ``make venv``
* ``make release-check`` also requires the newest CHANGELOG section to be dated and to match the package version

1.0.0 (2026-11-29)
------------------
1.0 rebuilds the API around one set of functions that take a numpy-style shape, so the same call makes 1D, 2D, or 3D speckle.  Every public name from 0.6.1 except ``autocorrelation``, ``statistics_plot``, and ``slice_plot`` has changed, and there are no backward-compatible aliases.

What's new in 1.0:

* **One API for every dimension.**  ``create_exponential`` and ``create_unpolarized`` take a numpy-style shape and make 1D, 2D, or 3D speckle, with any aspect ratio and any ``pix_per_speckle``
* **Speckle that changes over time.**  Boiling, translating, and arbitrarily decorrelating sequences, from Duncan & Kirkpatrick and SimSpeckle
* **Speckle from a deforming target.**  ``create_deformed_speckle`` follows Yamaguchi (1981) for translation, strain, rotation, tilt, or any displacement field, under collimated or point-source light, in or out of focus, at any magnification
* **More physical models.**  Speckle from any pupil (``create_from_aperture``) and OCT B-scans whose contrast falls with depth (``create_oct_speckle``)
* **Correlated noise in any dimension.**  ``create_correlated`` and ``create_phase_screen`` replace the old 1D-only routines
* **Reproducible.**  Every generator takes ``rng``, and the notebooks and README figures rebuild identically
* **Checked against the literature.**  Results are tested against the published theory, and the few places the package departs from a paper are documented below

Migrating from 0.6.1:

* ``create_Exponential(M, pps)`` is now ``create_exponential((M, M), pps)``
* ``create_Exponential_3D(M, pps)`` is now ``create_exponential((M, M, M), pps)``
* ``create_Rayleigh(M, pps)`` is now ``create_unpolarized((M, M), pps)``
* ``create_Rayleigh_3D(M, pps)`` is now ``create_unpolarized((M, M, M), pps)``
* ``shape="ellipse"`` (aperture keyword) is now ``aperture="ellipse"``
* ``create_exp_1D(M, mean, stdev, cl)`` is now ``create_correlated(M, mean, stdev, cl, "exponential")``
* ``create_gaussian_1D(M, mean, stdev, cl)`` is now ``create_correlated(M, mean, stdev, cl)``
* ``local_contrast_2D(x, kernel)`` is now ``local_contrast(x, kernel)``
* ``local_contrast_2D_plot(x, kernel)`` is now ``local_contrast_plot(x, kernel)``
* ``pyspeckle.pyspeckle`` is now ``pyspeckle.core``, ``pyspeckle.noise``, ``pyspeckle.plots``

Other changes that alter results:

* 3D arrays are indexed ``[y, x, z]``, extending the 2D image convention, so ``alpha`` stretches axis 1 in both 2D and 3D; it used to stretch axis 0 in 3D. ``slice_plot`` takes its volume in the same order
* ``local_contrast`` returns only the valid region of the correlation, so its result is smaller than the pattern, and uses the unbiased variance of the SimSpeckle original.  The 0.6.1 normalization was wrong
* ``statistics_plot`` and ``local_contrast_plot`` histograms are now probability densities that integrate to one; they were labelled PDF but showed raw counts
* ``cl`` is the lag where the autocorrelation reaches 1/e for both correlation shapes.  ``create_gaussian_1D`` documented exp(-0.5(x/cl)^2) but produced exp(-(x/cl)^2), which is what ``create_correlated`` produces now
* arguments that do not apply are rejected rather than ignored: ``alpha`` and ``aperture`` need 2D or 3D, and ``beta`` needs 3D
* ``local_contrast`` rejects kernels that are not zeros and ones, since the unbiased variance has no meaning for weighted windows
* ``box_muller`` draws ``1 - u`` so it never takes ``log(0)``; for a given seed its values, and those of ``zvalues`` and ``tvalues``, differ from 0.6.1

New:

* ``create_exponential`` and ``create_unpolarized`` work in 1D, 2D, and 3D, and accept non-square shapes such as ``(100, 200)`` and non-integer ``pix_per_speckle``
* ``create_from_aperture``, from SimSpeckle ``modulated_speckle.m``: speckle from any pupil.  Two separated openings give speckle crossed by Young's fringes
* ``create_boiling_speckle``, from SimSpeckle ``focal_plane_boil.m``: a decorrelating sequence returned with its theoretical correlation
* ``create_translating_speckle``, from SimSpeckle ``speckle_gen_2.m``: a sequence translating by any fraction of a pixel per frame, moved by a phase ramp on the aperture rather than by resampling
* ``create_decorrelating_speckle``, the Gaussian copula of Duncan & Kirkpatrick section 2.3: frames with any chosen sequence of correlations to a reference. It inverts the exact phase-to-speckle correlation rather than the paper's eq. (12), which is off by up to 0.015
* ``create_deformed_speckle``: image-plane speckle from a deforming target, following Yamaguchi, Optica Acta 28, 1359 (1981).  The target may be translated, strained (including shear), rotated, tilted, or moved by any displacement field; lit by collimated light or a point source; and imaged in or out of focus, telecentrically or not, at any magnification.  The surface cells are moved and the image formed again by an exact non-uniform DFT, so the speckle moves and decorrelates as his eqs. (44)-(46) predict. SimSpeckle's ``corr_coeff.m`` is not followed: its strain is a constant shift applied by interpolating the irradiance.  With a finite ``pupil_distance``, axial motion changes the magnification by ``1 + a_z/L0``, not the doubled term in Yamaguchi's eq. (40); an exact angular-spectrum simulation confirms the single factor
* ``create_oct_speckle``, from SimSpeckle ``OCT_speckle3.m``: a B-scan whose contrast falls from 1 to 1/sqrt(2) with depth while the mean irradiance decays as exp(-mu_eff z).  The original's contrast dips to 1/sqrt(3) and climbs back, because it blends three patterns; this blends two and falls monotonically
* ``create_correlated`` makes correlated Gaussian fields in 1D, 2D, or 3D, and ``create_phase_screen`` is its zero-mean case for partially developed speckle
* ``local_contrast`` and ``autocorrelation`` work in any dimension
* ``statistics_plot`` and ``local_contrast_plot`` accept 1D traces as well as images
* ``box_muller``, ``zvalues``, and ``tvalues`` are exported and documented
* every random generator takes ``rng``: an integer seed, a ``np.random.Generator``, or a ``RandomState``.  The default, ``None``, still draws from numpy's global state, so ``np.random.seed`` works as before
* the three plot functions return the figure they drew into, and ``local_contrast_plot`` gains the ``initialize`` flag the others have

Fixes:

* ``create_Rayleigh_3D`` silently ignored ``beta``
* ``zvalues`` and ``tvalues`` returned NaN for ``|r| > 1``; they now raise
* ``local_contrast`` returns NaN for a zero-mean window without a RuntimeWarning
* the ``alpha`` and ``beta`` docstrings described the anisotropy backwards
* ``local_contrast`` came out zero everywhere for integer images, because squaring a uint8 array wrapped around
* ``slice_plot`` axis labels did not match the slices drawn, and it now rejects anything that is not a volume
* validate ``pix_per_speckle``, ``polarization``, and the array size in every generator, and reject unknown aperture names regardless of case
* replace ``matplotlib.cm.get_cmap``, removed in matplotlib 3.11, and ``Colormap.set_bad``, pending deprecation

Documentation:

* notebooks reorganized: a new 0-Basics notebook for correlated sequences, a 1D notebook on fully and partially developed speckle, and 2D sections on apertures, boiling, arbitrary pupils, OCT, and deformed speckle, including displacement fields compared with Yamaguchi's eq. (45)
* README gains a short example for each field under Scientific Context: SAR, OCT, medical ultrasound, speckle metrology, and laser speckle contrast imaging
* every generated-speckle plot overlays the theoretical PDF: exponential when polarized, gamma-2 when not
* the notebooks no longer call correlated Gaussian noise "speckle", which is exponentially distributed
* the notebooks seed numpy, so rebuilding them reproduces identical figures
* docstrings corrected throughout, citing the Duncan & Kirkpatrick equations for the copula functions
* README badges restyled to match miepython, with coverage and Python versions
* README lists what the package actually does and gains a quick-start example
* document the 'square' aperture alias and why ``create_oct_speckle`` is not rescaled to a maximum of one

Packaging and testing:

* require Python >=3.11 (it was >=3.9) and support through Python 3.15
* declare the MIT license in ``pyproject.toml`` and ``CITATION.cff``; 0.6.1 shipped to PyPI labelled BSD-3-Clause
* fix the Documentation URL (pyspeckle.readthedocs.io is a 404; the docs are at pyspeckle2.readthedocs.io) and the Changelog URL
* CI tests Linux, macOS, and Windows on Python 3.11 and 3.15, runs ``make lint``, publishes a coverage badge, and installs everything through uv
* the test suite reaches 100% coverage and seeds numpy before every test
* ``make test`` and ``make rcheck`` now fail when a test fails
* the Makefile runs through ``uv run`` and gains ``lint``, ``coverage``, and ``update-notebooks`` targets

0.6.1 (2026-01-05)
------------------
* ``__init__.py`` is only source of version
* ``pyproject.toml`` is only source of package requirements
* move pngs to docs/images
* create ``make_readme_images.py``
* fix importing of ``speckle.png``
* update ``.readthedocs.yaml``
* update ``docs/conf.py``
* move ``jupyter_lite_config.json`` to pyspeckle folder
* update github actions
* use a single source for versioning
* only test ipynb files in first level of docs/
* fix zenodo
* fix badges
* release to pypi upon publishing

0.6.0 (2025-11-16)
------------------
* jupyterlite support
* modernize packaging
* modernize github actions
* use ``pyproject.toml`` only
* improve docstrings
* use ruff for linting
* add ``requirements-dev.txt``
* use venv for reproducibility

0.5.1 (2023-09-02)
------------------
* attempt to fix images on pypi.org

0.5.0 (2023-09-02)
------------------
* drop 'v' from version tags
* add testing
* add conda support
* add github automated testing
* improve ``CITATION.cff``
* create zenodo DOI
* add github automated version updates

v0.4.1 (2021-08-07)
-------------------
* add ``slice_plot()`` for 3D speckle
* create pure python packaging
* include wheel file
* package as python3 only

v0.4.0 (2021-07-16)
-------------------
* 3D speckle generation
* flake8 testing
* add pypi badge
* automate notebook testing

v0.3.2 (2021-03-25)
-------------------
* add badges for colab and binder
* sphinx-book-theme for docs
* cite SPIE paper
* improve ``README.rst``

v0.3.1 (2020-05-19)
-------------------
* improve api generation using automodapi

v0.3.0 (2020-05-18)
-------------------
* use sphinx for documentation
* implement ``create_gaussian_1D()``
* improve documentation

v0.2.0 (2019-04-29)
-------------------
* rename functions and doc files

v0.1.0 (2018-05-03)
-------------------
* initial checkin
