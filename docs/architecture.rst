How pyspeckle fits together
===========================

This page is a map of the library for someone using it for the first time:
the one idea every speckle generator shares, the handful of arguments that
control it, and where each function sits relative to the others.  The
tutorial notebooks then show each piece at work, and the API page lists every
argument.

First steps
-----------

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np
   import pyspeckle

   # make: 1D, 2D, and 3D speckle come from the same function
   trace = pyspeckle.create_exponential(2000, 4, rng=0)
   image = pyspeckle.create_exponential((256, 256), 4, rng=0)
   volume = pyspeckle.create_exponential((64, 64, 64), 4, rng=0)

   # measure: contrast over 7 x 7 windows, and of the whole image
   local, overall = pyspeckle.local_contrast(image, np.ones((7, 7)))
   print(overall)  # close to 1 for fully developed speckle

   # look: the pattern, its histogram, and its spectrum
   pyspeckle.statistics_plot(image)
   pyspeckle.slice_plot(volume, 32, 32, 32)
   plt.show()

Then work through the notebooks in order: **Basics**, **1D Speckle**,
**2D Speckle**, and **3D Speckle**.  All of them run in the browser, with
nothing to install, at https://scottprahl.github.io/pyspeckle/.

How speckle is made
-------------------

Speckle forms when coherent light from many randomly placed scatterers
interferes.  Every speckle generator in pyspeckle simulates that the same
way, following Duncan & Kirkpatrick (2008):

.. mermaid::

   flowchart LR
       A["shape, pix_per_speckle,<br/>alpha, beta, aperture"] --> M["aperture mask<br/>(ellipse, rectangle, annulus,<br/>or your own array)"]
       R["random phase<br/>uniform on 0 to 2&pi;"] --> F
       M --> F["field =<br/>mask &times; exp(i&phi;)"]
       F --> T["Fourier transform"]
       T --> I["irradiance = |field|&sup2;"]
       I --> N["crop to shape and<br/>scale to a maximum of 1"]

1. **The aperture.**  A mask marks where light is: the illuminated spot for
   objective speckle, or the imaging pupil for subjective speckle.  Its size
   relative to the array sets the size of the speckle, which is how
   ``pix_per_speckle`` works.  ``alpha`` and ``beta`` stretch it along one
   axis, and ``aperture`` picks its shape.
2. **The random phase.**  Each point in the aperture gets an independent
   phase, uniform on 0 to 2π, standing in for the random heights of a rough
   surface.
3. **Propagation.**  A Fourier transform carries the field to the far field,
   or to the image plane behind a lens.
4. **Detection.**  A detector records irradiance, the magnitude squared.  The
   result has exponential statistics and a contrast (standard deviation over
   mean) of exactly 1 for fully developed polarized speckle.

``polarization`` less than 1 repeats this twice and adds the two
irradiances.  At 0 that is unpolarized speckle, with gamma statistics and
contrast 1/√2, which is what ``create_unpolarized`` gives.

The dynamic generators vary one step of this recipe from frame to frame:

==================================  ==================================================
generator                           what changes between frames
==================================  ==================================================
``create_translating_speckle``      a linear phase ramp on the field, so the pattern
                                    moves rigidly by any fraction of a pixel
``create_decorrelating_speckle``    the random phases, blended from two fixed sets so
                                    each frame has a chosen correlation with the first
``create_boiling_speckle``          the pupil slides across a fixed phase screen, so
                                    the pattern changes continuously and boils
``create_deformed_speckle``         the surface itself moves, strains, rotates, or
                                    tilts, and is lit and imaged again
==================================  ==================================================

``create_oct_speckle`` blends two independent patterns in a proportion that
changes with depth, taking the contrast from 1 at the surface to 1/√2, and
attenuates the result.

How the library is organized
----------------------------

Three modules hold everything, and every public function is reached from the
top level as ``pyspeckle.name(...)``.  Solid arrows point from a function to
the ones it calls; dotted arrows show what usually feeds what.

.. mermaid::

   flowchart TB
       subgraph core ["pyspeckle.core"]
           direction TB
           single["<b>single patterns</b><br/>create_exponential<br/>create_unpolarized<br/>create_from_aperture"]
           oct["<b>OCT</b><br/>create_oct_speckle"]
           seq["<b>sequences</b><br/>create_translating_speckle<br/>create_decorrelating_speckle<br/>create_boiling_speckle<br/>create_deformed_speckle"]
           ana["<b>analysis</b><br/>local_contrast<br/>autocorrelation"]
           cop["<b>copula</b><br/>tvalues &rarr; zvalues &rarr; box_muller"]
           oct --> single
       end
       subgraph noise ["pyspeckle.noise"]
           direction TB
           cor["<b>correlated fields</b><br/>create_phase_screen &rarr; create_correlated"]
       end
       subgraph plots ["pyspeckle.plots"]
           direction TB
           pl["<b>figures</b><br/>statistics_plot<br/>local_contrast_plot<br/>slice_plot"]
       end
       pl --> ana
       single -.-> pl
       seq -.-> pl
       single -.-> ana

**Generators** (``core``) make speckle and return numpy arrays:

- ``create_exponential`` and ``create_unpolarized`` for a single pattern,
  and ``create_from_aperture`` when the pupil is not one of the named shapes
- ``create_translating_speckle``, ``create_decorrelating_speckle``,
  ``create_boiling_speckle``, and ``create_deformed_speckle`` for sequences
- ``create_oct_speckle`` for an OCT B-scan

**Analysis** (``core``) works on any array, generated or measured:
``local_contrast`` and ``autocorrelation``.  ``box_muller``, ``zvalues``,
and ``tvalues`` are Duncan & Kirkpatrick's Gaussian copula as standalone
correlated random numbers; ``create_decorrelating_speckle`` applies the same
idea to whole phase screens.

**Correlated noise** (``noise``) makes normally distributed fields whose
autocorrelation falls to 1/e at the lag ``cl``.  They are not speckle, but
``create_phase_screen`` supplies the rough-surface phase needed for partially
developed speckle.

**Plots** (``plots``) take the dimensionality from their argument:
``statistics_plot`` and ``local_contrast_plot`` for a trace or an image, and
``slice_plot`` for a volume.  Each takes ``initialize=False`` to draw into a
figure you have already made.

Conventions
-----------

These hold across the library, so learning them once covers every function.

- **Shapes are numpy shapes.**  ``1024`` is a trace, ``(256, 256)`` an image,
  ``(64, 64, 64)`` a volume, just as in ``np.ones``.
- **Axes follow images.**  Axis 0 is y (rows), axis 1 is x (columns), axis 2
  is z.  A scalar shift or strain acts along x.
- **Sequences put the frame last.**  ``cube[:, :, k]`` is frame ``k`` of a 2D
  sequence, so ``slice_plot`` can display the whole cube.
- **Speckle is scaled to a maximum of one**, except the OCT B-scan, whose
  attenuation with depth is the point.
- **Speckle size is in pixels.**  ``pix_per_speckle`` counts pixels across the
  smallest speckle; 2 is the Nyquist limit, and 4 is a comfortable default.
- **Arguments that do not apply raise.**  ``alpha`` and ``aperture`` need at
  least two dimensions, and ``beta`` needs three; passing them where they mean
  nothing is an error rather than being ignored.
- **Randomness is reproducible.**  Every generator takes ``rng``: a seed, a
  ``numpy.random.Generator``, or ``None`` for numpy's global state.
