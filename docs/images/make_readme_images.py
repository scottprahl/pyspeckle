#!/usr/bin/env python3
"""
Draw the two figures shown in README.rst.

Each block below is copied word for word into the README under the figure it
draws, so change both together.  `rng=0` fixes the random phases, which makes
`make readme` reproduce the same images.
"""

import matplotlib.pyplot as plt
import pyspeckle

# 1D speckle: 2000 samples with 4 samples across the smallest speckle
speckle = pyspeckle.create_exponential(2000, 4, rng=0)
pyspeckle.statistics_plot(speckle)
plt.savefig("oneD_speckle.png", dpi=300)
plt.show()

# 2D speckle: a 201 x 201 image with 2 pixels across the smallest speckle
speckle = pyspeckle.create_exponential((201, 201), 2, rng=0)
pyspeckle.statistics_plot(speckle)
plt.savefig("twoD_speckle.png", dpi=300)
plt.show()
