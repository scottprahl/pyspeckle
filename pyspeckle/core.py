"""
Speckle generation and the machinery shared across dimensions.

`create_exponential` and `create_unpolarized` build speckle in one, two, or
three dimensions from a numpy-style shape, so they live here rather than in a
dimension-specific module.  This module also holds the autocorrelation used
throughout and the Gaussian copula utilities from Duncan & Kirkpatrick.
"""

import functools
import operator

import numpy as np
import scipy.signal
import scipy.special
import scipy.stats

__all__ = (
    "create_exponential",
    "local_contrast",
    "create_unpolarized",
    "create_from_aperture",
    "create_boiling_speckle",
    "create_translating_speckle",
    "create_decorrelating_speckle",
    "create_strained_speckle",
    "create_oct_speckle",
    "autocorrelation",
    "box_muller",
    "zvalues",
    "tvalues",
)


def _create_mask(M, x_radius, y_radius, shape="ellipse"):
    """
    Create a MxM boolean mask for a particular beam shape.

    The resulting shape is in the top left corner of the the returned array.

    The points inside the mask will be set to True.  Three shapes
    are supported: 'ellipse', 'rectangle', or 'annulus'.  'square' is
    accepted as another name for 'rectangle'; the sides still follow
    `x_radius` and `y_radius`, so it is only square when they are equal.

    For example `._create_mask(10,3,4,'ellipse').astype(int)` yields

    [[0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
    [0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]

    When shape is 'annulus' then the outer circle radius is the max(x_radius, y_radius)
    and then inner radius is the other.

    Args:
        M:        dimension of desired image
        x_radius: half the horizontal width of the ellipse (in pixels)
        y_radius: half the vertical width of the ellipse (in pixels)
        shape:    'ellipse', 'rectangle' (or 'square'), or 'annulus'

    Returns:
        M x M boolean array
    """
    if M < 2 * max(x_radius, y_radius):
        raise ValueError("Array size M must be at least twice the radius.")

    Y, X = np.ogrid[:M, :M]

    lshape = shape.lower()

    if lshape in ("rectangle", "square"):
        mask1 = X < 2 * x_radius
        mask2 = Y < 2 * y_radius
        mask = np.logical_and(mask2, mask1)

    elif lshape == "annulus":
        rmax = max(x_radius, y_radius)
        rmin = min(x_radius, y_radius)
        dist1 = np.sqrt((X - rmax) ** 2 + (Y - rmax) ** 2) / rmax
        mask1 = dist1 <= 1
        dist2 = np.sqrt((X - rmax) ** 2 + (Y - rmax) ** 2) / rmin
        mask2 = dist2 > 1
        mask = np.logical_and(mask2, mask1)

    elif lshape == "ellipse":
        dist = np.sqrt((X - x_radius) ** 2 / x_radius**2 + (Y - y_radius) ** 2 / y_radius**2)
        mask = dist <= 1

    else:
        raise ValueError("shape must be 'ellipse', 'rectangle', 'square', or 'annulus'")

    return mask


def _create_mask_3D(M, x_radius, y_radius, z_radius, shape="ellipsoid"):
    """
    Create 3D boolean mask for designated shape.

    The points inside the mask will be set to True.  Three shapes
    are supported: 'cube', 'shell', or 'ellipsoid'.

    The axes follow `_create_mask` and extend it: axis 0 is y, axis 1 is x,
    and axis 2 is z, so every constant-z slice is laid out like a 2D mask.

    Args:
        M:        dimension of desired image
        x_radius: half the width of the ellipsoid along x (in pixels)
        y_radius: half the width of the ellipsoid along y (in pixels)
        z_radius: half the width of the ellipsoid along z (in pixels)
        shape:    'cube', 'shell', or 'ellipsoid' describing the laser shape

    Returns:
        M x M x M boolean array
    """
    if M < 2 * max(x_radius, y_radius, z_radius):
        raise ValueError("Array size M must be at least twice the radius.")

    # y, x, z order so that a constant-z slice matches the 2D mask
    Y, X, Z = np.ogrid[:M, :M, :M]

    lshape = shape.lower()

    if lshape == "cube":
        dist = np.floor(X / x_radius / 2) + np.floor(Y / y_radius / 2) + np.floor(Z / z_radius / 2)
        mask = dist < 1
    elif lshape == "shell":
        rmax = max(x_radius, y_radius, z_radius)
        rmin = min(x_radius, y_radius, z_radius)
        dist1 = np.sqrt((X - rmax) ** 2 + (Y - rmax) ** 2 + (Z - rmax) ** 2) / rmax
        mask1 = dist1 < 1
        dist2 = np.sqrt((X - rmax) ** 2 + (Y - rmax) ** 2 + (Z - rmax) ** 2) / rmin
        mask2 = dist2 > 1
        mask = np.logical_and(mask2, mask1)
    elif lshape == "ellipsoid":
        dist = np.sqrt(
            (X - x_radius) ** 2 / x_radius**2 + (Y - y_radius) ** 2 / y_radius**2 + (Z - z_radius) ** 2 / z_radius**2
        )
        mask = dist <= 1
    else:
        raise ValueError("shape must be 'cube', 'shell', or 'ellipsoid'")

    return mask


def _get_rng(rng):
    """
    Turn the `rng` argument every random generator takes into a source.

    `None` returns the `np.random` module itself, so the global state that
    `np.random.seed` sets still controls the result.  A legacy `RandomState`,
    or the module returned by an earlier call, is passed through.  Anything
    else goes through `np.random.default_rng`, which accepts an integer seed,
    a `SeedSequence`, or an existing `Generator` (returned unchanged).

    Callers that draw more than once must resolve `rng` here first and pass
    the result on; resolving an integer seed twice would repeat the draws.

    Args:
        rng: None, an integer seed, or a numpy Generator

    Returns:
        an object with `random` and `normal` methods
    """
    if rng is None or rng is np.random:
        return np.random
    if isinstance(rng, np.random.RandomState):
        return rng
    return np.random.default_rng(rng)


def _require_finite(name, value):
    """Reject non-finite numeric input before it reaches an FFT or allocation."""
    try:
        finite = np.all(np.isfinite(value))
    except TypeError as exc:
        raise ValueError(f"{name} must contain finite numbers.") from exc
    if not finite:
        raise ValueError(f"{name} must contain finite numbers.")


def _validate_speckle(pix_per_speckle, polarization):
    """
    Check the two arguments every speckle generator shares.

    Args:
        pix_per_speckle: number of pixels per smallest speckle
        polarization:    degree of polarization

    Returns:
        nothing
    """
    _require_finite("polarization", polarization)
    _require_finite("pix_per_speckle", pix_per_speckle)
    if polarization < 0 or polarization > 1:
        raise ValueError("bad polarization. It must be 0 <= polarization <= 1.")

    if pix_per_speckle < 1:
        raise ValueError("pix_per_speckle must be at least 1.")


def _speckle_from_mask(mask, dims, polarization=1, rng=None):
    """
    Build a speckle pattern from an aperture mask of any dimensionality.

    This backs `create_exponential`.  The aperture is filled with uniformly
    distributed phase, transformed, and the magnitude squared; only the mask
    differs between dimensions.

    `polarization < 1` mixes two independent patterns built from the same
    aperture, which at zero gives unpolarized speckle.

    Args:
        mask:         boolean aperture, the same length along every axis
        dims:         tuple giving the shape of the pattern to extract
        polarization: degree of polarization
        rng:          None for numpy's global state, or a seed, Generator, or RandomState

    Returns:
        array with the requested shape
    """
    rng = _get_rng(rng)
    if polarization < 1:
        y1 = _speckle_from_mask(mask, dims, polarization=1, rng=rng)
        y2 = _speckle_from_mask(mask, dims, polarization=1, rng=rng)
        return 0.5 * (1 + polarization) * y1 + 0.5 * (1 - polarization) * y2

    # phases uniformly distributed from 0 to 2*pi
    phase = 2 * np.pi * rng.random(mask.shape)
    x = np.exp(1j * phase) * mask

    # take the FFT and square it
    x = np.fft.fftshift(np.fft.fftn(x))
    x = abs(x) ** 2

    # extract the requested corner and normalize
    y = x[tuple(slice(None, n) for n in dims)]
    ymax = np.max(y) or 1
    return y / ymax


def _aperture_mask(dims, pix_per_speckle, alpha, beta, aperture):
    """
    Build the aperture `create_exponential` and its relatives illuminate.

    The mask is square, `pix_per_speckle` times wider than the aperture it
    holds, and the requested shape is later cropped out of its transform.
    Arguments that do not apply to the dimensionality of `dims` raise.

    Args:
        dims:            tuple giving the shape of the pattern
        pix_per_speckle: number of pixels per smallest speckle
        alpha:           ratio of x to y speckle size, or None (2D and 3D)
        beta:            ratio of x to z speckle size, or None (3D only)
        aperture:        name of the aperture shape, or None (2D and 3D)

    Returns:
        boolean mask, the same length along every axis
    """
    ndim = len(dims)

    if ndim == 1 and (alpha is not None or beta is not None or aperture is not None):
        raise ValueError("alpha, beta, and aperture do not apply in one dimension.")

    if ndim == 2 and beta is not None:
        raise ValueError("beta does not apply in two dimensions; use alpha.")

    if alpha is None:
        alpha = 1
    if beta is None:
        beta = 1
    _require_finite("alpha", alpha)
    _require_finite("beta", beta)

    # the aperture is square; the requested shape is cropped out of the result
    M = max(dims)
    radii = [int(M / 2), int(alpha * M / 2), int(beta * M / 2)][:ndim]

    if min(radii) < 1:
        raise ValueError("shape, alpha, and beta must give radii of at least one pixel.")

    # For odd M, int(M/2) rounds the aperture width down to M-1.  Keep the
    # transform large enough for the requested crop even at one pixel/speckle.
    L = max(M, int(np.ceil(pix_per_speckle * 2 * max(radii))))

    if ndim == 1:
        # in one dimension every aperture is just a segment
        mask = np.zeros(L, dtype=bool)
        mask[: 2 * radii[0]] = True
    elif ndim == 2:
        mask = _create_mask(L, *radii, shape=aperture or "ellipse")
    else:
        mask = _create_mask_3D(L, *radii, shape=aperture or "ellipsoid")

    return mask


def _normalize_shape(shape):
    """
    Normalize a numpy-style shape into a tuple and check it.

    Args:
        shape: integer, or a tuple of 1, 2, or 3 integers

    Returns:
        tuple of dimensions
    """
    try:
        values = (shape,) if np.isscalar(shape) else tuple(shape)
    except TypeError as exc:
        raise ValueError("shape must be an integer or a sequence of integers.") from exc

    if len(values) not in (1, 2, 3):
        raise ValueError("shape must describe 1, 2, or 3 dimensions.")

    try:
        if any(isinstance(value, (bool, np.bool_)) for value in values):
            raise TypeError("boolean dimensions are not valid")
        dims = tuple(operator.index(value) for value in values)
    except TypeError as exc:
        raise ValueError("every shape dimension must be an integer.") from exc

    if min(dims) < 2:
        raise ValueError("every dimension must be at least 2 pixels.")

    return dims


def create_exponential(shape, pix_per_speckle, alpha=None, beta=None, aperture=None, polarization=1, rng=None):
    """
    Generate a fully-developed speckle irradiance pattern.

    `shape` follows the numpy convention used by `np.ones`: an integer gives a
    one-dimensional pattern, and a tuple gives two or three dimensions::

        create_exponential(1024, 8)             # 1024 samples
        create_exponential((201, 201), 2)       # 201 x 201 image
        create_exponential((32, 32, 32), 2)     # 32 x 32 x 32 volume

    The irradiance is exponentially distributed with unit speckle contrast.
    The resolution is set by `pix_per_speckle`, which refers to the smallest
    speckle: 2 is the Nyquist limit and 4 puts four pixels across it.

    Arguments that do not apply to the requested dimensionality are rejected
    rather than quietly ignored:

    * one dimension takes none of `alpha`, `beta`, or `aperture`, because a
      one-dimensional aperture is always a segment
    * two dimensions take `alpha` and `aperture`, one of 'ellipse',
      'rectangle', or 'annulus', but not `beta`.  'square' is another name
      for 'rectangle', and is square only when `alpha` is one
    * three dimensions take `alpha`, `beta`, and `aperture`, one of
      'ellipsoid', 'cube', or 'shell'

    The axes follow the image convention: axis 0 is y (rows), axis 1 is x
    (columns), and axis 2 is z, so each `pattern[:, :, k]` is laid out like a
    2D pattern.  `alpha` is the ratio of x speckle size to y, and `beta` the
    ratio of x to z, so values above one stretch the speckle along x, which is
    horizontal when shown with `imshow`.  `polarization=0` sums
    two independent patterns to give unpolarized speckle with contrast
    1/sqrt(2).

    The random phases come from numpy's global state unless `rng` is given,
    so `np.random.seed` makes a run repeatable; passing an integer seed or a
    `np.random.Generator` does the same without touching global state.

    see Duncan & Kirkpatrick, "Algorithms for simulation of speckle," in SPIE
    Vol. 6855 (2008)

    Args:
        shape:           integer or tuple giving the shape of the pattern
        pix_per_speckle: number of pixels per smallest speckle
        alpha:           ratio of x to y speckle size (2D and 3D)
        beta:            ratio of x to z speckle size (3D only)
        aperture:        shape of the illuminated aperture (2D and 3D)
        polarization:    degree of polarization
        rng:             None for numpy's global state, or a seed, Generator, or RandomState

    Returns:
        array with the requested shape
    """
    dims = _normalize_shape(shape)
    _validate_speckle(pix_per_speckle, polarization)
    mask = _aperture_mask(dims, pix_per_speckle, alpha, beta, aperture)
    return _speckle_from_mask(mask, dims, polarization, rng=_get_rng(rng))


def create_from_aperture(aperture, shape, polarization=1, rng=None):
    """
    Generate speckle from an arbitrary illuminated aperture.

    `create_exponential` builds the aperture itself from a handful of named
    shapes.  This takes the aperture directly, so the pupil can be anything:
    several separated openings, an obstruction, a measured pupil function.
    The array is filled with uniform random phase, transformed, and the
    magnitude squared, exactly as `create_exponential` does.

    Speckle size is set by how large the illuminated region is relative to the
    array it sits in, not by where it sits, since position only adds a phase
    ramp that the magnitude squared discards.  A smaller opening in the same
    array gives coarser speckle.

    A pupil with two separated openings gives speckle crossed by interference
    fringes, the speckle counterpart of Young's two-slit experiment.  The
    fringe period is the array width divided by the separation, so pushing the
    openings apart packs the fringes closer together.

    Args:
        aperture:     array describing the illuminated pupil, square, 1 to 3D
        shape:        integer or tuple giving the shape of the pattern wanted
        polarization: degree of polarization
        rng:          None for numpy's global state, or a seed, Generator, or RandomState

    Returns:
        array with the requested shape
    """
    aperture = np.asarray(aperture)
    dims = _normalize_shape(shape)

    _require_finite("polarization", polarization)
    if polarization < 0 or polarization > 1:
        raise ValueError("bad polarization. It must be 0 <= polarization <= 1.")

    if aperture.ndim != len(dims):
        raise ValueError("aperture must have the same number of dimensions as the requested shape.")

    if len(set(aperture.shape)) != 1:
        raise ValueError("aperture must be the same length along every axis.")

    if any(n > a for n, a in zip(dims, aperture.shape)):
        raise ValueError("the requested shape must fit inside the aperture array.")

    _require_finite("aperture", aperture)
    if not np.any(aperture):
        raise ValueError("aperture is empty; nothing is illuminated.")

    return _speckle_from_mask(aperture, dims, polarization, rng=_get_rng(rng))


def create_boiling_speckle(shape, pix_per_speckle, frames=None, rng=None):
    """
    Generate a sequence of speckle patterns that decorrelate as they boil.

    A single fixed random-phase screen is illuminated through a circular
    pupil, and the pupil is translated one column per frame.  The speckle
    pattern changes continuously, and once the pupil has moved its own
    diameter the pattern is completely decorrelated from where it started.
    This is the back focal plane geometry of Duncan & Kirkpatrick, and it is
    how object-plane motion appears when observed behind a lens.

    The correlation between the first frame and each later one is returned
    along with the closed-form prediction, which for focal-plane speckle is
    the square of the autocorrelation of a circular disc::

        ACF(a) = (2/pi) * (arccos(a) - a * sqrt(1 - a**2))
        theory = ACF ** 2

    where `a` is the pupil displacement as a fraction of its diameter.

    The pupil edge is deliberately softened with a small Gaussian kernel.  A
    hard edge makes the sequence alias in time, because the pupil then gains
    and loses whole scatterers in single steps.

    `shape` must be square and two dimensional.  The returned cube has the
    frame as its last axis, so `cube[:, :, k]` is one pattern and `slice_plot`
    can display the volume directly.

    Args:
        shape:           tuple giving the shape of each frame, e.g. (128, 128)
        pix_per_speckle: number of pixels per smallest speckle, at least 2
        frames:          number of frames, defaulting to a full decorrelation
        rng:             None for numpy's global state, or a seed, Generator, or RandomState

    Returns:
        cube, correlation with the first frame, and the theoretical correlation
    """
    dims = _normalize_shape(shape)

    if len(dims) != 2 or dims[0] != dims[1]:
        raise ValueError("shape must be square and two dimensional, for example (128, 128).")

    # the pupil slides a full diameter, so the phase screen must be twice as
    # wide as the pupil
    _require_finite("pix_per_speckle", pix_per_speckle)
    if pix_per_speckle < 2:
        raise ValueError("pix_per_speckle must be at least 2 so the pupil can slide a full diameter.")

    M = dims[0]
    if frames is None:
        frames = M + 1
    _require_finite("frames", frames)
    if int(frames) != frames or frames < 1 or frames > M + 1:
        raise ValueError("frames must be between 1 and one more than the width of the pattern.")
    frames = int(frames)

    L = int(pix_per_speckle * M)

    # circular pupil, then soften the edge to avoid temporal aliasing
    u = np.linspace(-1, 1, M)
    X, Y = np.meshgrid(u, u, indexing="ij")
    pupil = (np.hypot(X, Y) <= 1).astype(float)
    smooth = np.array([[1, 4, 1], [4, 12, 4], [1, 4, 1]]) / 32
    pupil = scipy.signal.convolve2d(pupil, smooth, mode="same")

    # one fixed screen; the pupil moves across it
    phase = np.exp(2j * np.pi * _get_rng(rng).random((L, L)))

    cube = np.empty((M, M, frames))
    for n in range(frames):
        window = np.zeros((L, L), dtype=complex)
        window[:M, n : n + M] = phase[:M, n : n + M] * pupil
        cube[:, :, n] = (abs(np.fft.fft2(window)) ** 2)[:M, :M]

    cube /= np.max(cube) or 1

    first = cube[:, :, 0].ravel()
    correlation = np.array([np.corrcoef(first, cube[:, :, n].ravel())[0, 1] for n in range(frames)])

    lag = np.arange(frames) / M
    acf = (2 / np.pi) * (np.arccos(lag) - lag * np.sqrt(1 - lag**2))
    return cube, correlation, acf**2


def create_translating_speckle(
    shape, pix_per_speckle, shift, frames, alpha=None, beta=None, aperture=None, polarization=1, rng=None
):
    """
    Generate a sequence of speckle patterns that translate rigidly.

    This is coordinated in-plane motion of the target, section 2.2 of Duncan &
    Kirkpatrick.  One random-phase aperture is built and, before each
    transform, multiplied by a linear phase ramp.  By the Fourier shift
    theorem the ramp moves the pattern without changing it, so every frame is
    the first one displaced by `k * shift` pixels.  The shift may be any
    fraction of a pixel, and the motion is smooth rather than a resampling.

    `shift` is the displacement per frame in pixels.  A single number moves
    the pattern along x, which is axis 0 for a trace and axis 1, horizontal
    in `imshow`, for an image or volume.  A tuple gives one displacement per
    axis, in the order of `shape`.  Positive values move the pattern toward
    larger indices.

    The frames are crops of a periodic field `pix_per_speckle` times wider
    than the aperture, so new speckle enters at the trailing edge, and the
    motion wraps only after the pattern has moved that whole width.

    The remaining arguments behave as they do in `create_exponential`.

    Args:
        shape:           integer or tuple giving the shape of each frame
        pix_per_speckle: number of pixels per smallest speckle
        shift:           displacement per frame [pixels], a number or a tuple
        frames:          number of frames
        alpha:           ratio of x to y speckle size (2D and 3D)
        beta:            ratio of x to z speckle size (3D only)
        aperture:        shape of the illuminated aperture (2D and 3D)
        polarization:    degree of polarization
        rng:             None for numpy's global state, or a seed, Generator, or RandomState

    Returns:
        array of shape `shape + (frames,)`, the frame on the last axis
    """
    dims = _normalize_shape(shape)
    ndim = len(dims)
    _validate_speckle(pix_per_speckle, polarization)

    _require_finite("frames", frames)
    if int(frames) != frames or frames < 1:
        raise ValueError("frames must be a positive integer.")
    frames = int(frames)

    if np.ndim(shift) == 0:
        step = np.zeros(ndim)
        step[0 if ndim == 1 else 1] = shift
    else:
        step = np.asarray(shift, dtype=float)
        if step.shape != (ndim,):
            raise ValueError("shift must be a number or have one entry per dimension of shape.")
    _require_finite("shift", step)

    mask = _aperture_mask(dims, pix_per_speckle, alpha, beta, aperture)
    rng = _get_rng(rng)

    # one fixed field per polarization state; the ramp is all that changes
    count = 1 if polarization == 1 else 2
    fields = [np.exp(2j * np.pi * rng.random(mask.shape)) * mask for _ in range(count)]
    weights = [1] if count == 1 else [0.5 * (1 + polarization), 0.5 * (1 - polarization)]

    # phase ramp for one frame: a shift of s pixels is exp(2 pi i s n / L)
    L = mask.shape[0]
    grids = np.ogrid[tuple(slice(0, L) for _ in dims)]
    ramp_phase = sum(s * g for s, g in zip(step, grids)) / L

    crop = tuple(slice(None, n) for n in dims)
    cube = np.empty(dims + (frames,))
    for k in range(frames):
        ramp = np.exp(2j * np.pi * k * ramp_phase)
        frame = 0
        for weight, field in zip(weights, fields):
            x = np.fft.fftshift(np.fft.fftn(field * ramp))
            frame = frame + weight * abs(x[crop]) ** 2
        cube[..., k] = frame

    cube /= np.max(cube) or 1
    return cube


@functools.lru_cache(maxsize=1)
def _copula_table():
    """
    Tabulate the speckle correlation produced by each phase correlation.

    Phases built from standard normals `Z1`, `Z2` with correlation `r` are
    `2*pi*Phi(Z)`, and the speckle they make has intensity correlation
    `|E[exp(2*pi*i*(Phi(Z1) - Phi(Z2)))]|**2`.  Duncan & Kirkpatrick
    approximate this as `exp(-(2*pi)**2 * (1 - r) / 6)`, their eq. (12),
    which is off by up to 0.012.  The expectation is computed here instead,
    by Gauss-Hermite quadrature, which has converged by 40 nodes.

    Returns:
        phase correlations from 0 to 1, and the speckle correlation of each
    """
    x, w = np.polynomial.hermite.hermgauss(60)
    u = np.sqrt(2) * x[:, np.newaxis]
    v = np.sqrt(2) * x[np.newaxis, :]
    weight = w[:, np.newaxis] * w[np.newaxis, :] / np.pi

    r = np.linspace(0, 1, 2001)
    rho = np.empty_like(r)
    for i, ri in enumerate(r):
        diff = scipy.special.ndtr(u) - scipy.special.ndtr(ri * u + np.sqrt(1 - ri**2) * v)
        rho[i] = abs(np.sum(weight * np.exp(2j * np.pi * diff))) ** 2
    rho[0], rho[-1] = 0, 1  # exact at both ends
    return r, rho


def create_decorrelating_speckle(shape, pix_per_speckle, correlation, alpha=None, beta=None, aperture=None, rng=None):
    """
    Generate speckle patterns with chosen correlations to a reference.

    This is uncoordinated motion, such as scatterers jostling in tissue,
    section 2.3 of Duncan & Kirkpatrick.  The speckle changes without moving.
    The method is their Gaussian copula: two fixed arrays of standard normals,
    `Y1` and `Y2`, are combined as `Z = r*Y1 + sqrt(1 - r**2)*Y2`, mapped
    through the normal CDF to uniform phases, and turned into speckle.  The
    reference pattern is the one made from `Y1` alone.

    `correlation` lists the intensity correlation coefficient each frame
    should have with the reference, each between 0 and 1.  The sequence
    need not be monotonic, and because every frame comes from the same two
    arrays, nearby values give patterns that differ only slightly.  Start it
    with 1 to make the reference itself the first frame.

    The phase correlation `r` needed for each frame is found from the exact
    relation rather than the paper's approximation, eq. (12), so the
    measured correlations match the requested ones to within sampling noise.

    The remaining arguments behave as they do in `create_exponential`.

    Args:
        shape:           integer or tuple giving the shape of each frame
        pix_per_speckle: number of pixels per smallest speckle
        correlation:     sequence of correlations with the reference, 0 to 1
        alpha:           ratio of x to y speckle size (2D and 3D)
        beta:            ratio of x to z speckle size (3D only)
        aperture:        shape of the illuminated aperture (2D and 3D)
        rng:             None for numpy's global state, or a seed, Generator, or RandomState

    Returns:
        cube of shape `shape + (len(correlation),)`, and the measured
        correlation of each frame with the reference
    """
    dims = _normalize_shape(shape)
    _validate_speckle(pix_per_speckle, 1)

    rho = np.atleast_1d(np.asarray(correlation, dtype=float))
    if rho.ndim != 1 or rho.size == 0:
        raise ValueError("correlation must be a non-empty sequence of numbers.")
    _require_finite("correlation", rho)
    if np.any(rho < 0) or np.any(rho > 1):
        raise ValueError("every correlation must be between 0 and 1.")

    mask = _aperture_mask(dims, pix_per_speckle, alpha, beta, aperture)
    rng = _get_rng(rng)
    y1 = rng.normal(size=mask.shape)
    y2 = rng.normal(size=mask.shape)

    crop = tuple(slice(None, n) for n in dims)

    def pattern(z):
        """Speckle from phases 2*pi*Phi(z) filling the aperture."""
        field = np.exp(2j * np.pi * scipy.special.ndtr(z)) * mask
        return abs(np.fft.fftshift(np.fft.fftn(field))[crop]) ** 2

    table_r, table_rho = _copula_table()
    r = np.interp(rho, table_rho, table_r)

    reference = pattern(y1).ravel()
    cube = np.empty(dims + (rho.size,))
    measured = np.empty(rho.size)
    for k, rk in enumerate(r):
        cube[..., k] = pattern(rk * y1 + np.sqrt(1 - rk**2) * y2)
        measured[k] = np.corrcoef(reference, cube[..., k].ravel())[0, 1]

    cube /= np.max(cube) or 1
    return cube, measured


def create_strained_speckle(shape, pix_per_speckle, strain, frames, defocus=0, illumination=0, na=0.1, rng=None):
    """
    Generate a sequence of image-plane speckle patterns from a straining target.

    The target is a grid of surface cells, one per pixel, imaged at unit
    magnification through a telecentric system with a circular pupil.  This
    is subjective speckle, the geometry of section 3.1 of Duncan & Kirkpatrick
    and of section 4.2 of Yamaguchi, "Speckle displacement and decorrelation
    in the diffraction and image fields for small object deformation," Optica
    Acta 28, 1359-1376 (1981).  In frame `k` every cell moves from `xi` to
    `c + (1 + k*strain) * (xi - c)`, a uniform normal strain about the centre
    `c` of the frame, and the image is formed again from the moved cells.

    Each cell holds many unresolved scatterers, so its complex reflectance is
    circular Gaussian, and it moves as a unit.  Cells of unit amplitude and
    random phase would not do: the point-spread function spans only about
    `pix_per_speckle` of them along each axis, too few for the field to
    become Gaussian, and the speckle would be partially developed, with
    contrast 0.91 for a trace at four pixels per speckle.

    Nothing is interpolated.  Because the strain is uniform and has no shear,
    the transform of the displaced cells separates by axis and is evaluated
    exactly as a non-uniform discrete Fourier transform, restricted to the
    frequencies the pupil passes.  The cells are lit by a collimated beam
    whose phase is evaluated where each cell has moved to, and a defocused
    image is formed by putting the paraxial defocus phase
    `exp(i*pi*wavelength*defocus*|f|**2)` on the pupil.  This reproduces the
    terms of Yamaguchi's eqs. (44)-(46) for uniform normal strain:

    * In focus the speckle follows the local surface displacement
      `k*strain*(x - c)`, his `A = -a_T/M`.
    * Defocus adds a uniform displacement `defocus*k*strain*illumination`
      along each axis, his `(ΔL/M) * ε * l_s`.  The sign of `defocus` is
      that of the pupil phase above.  With normal illumination, the default,
      defocus moves nothing.
    * The speckle decorrelates because the pupil and the object spectrum
      it samples move relative to each other.  The strain stretches the
      spectrum, so in focus with normal illumination the field correlation
      at the tracked position is `(1 + k*strain)**(-1/2)` per strained axis,
      and the intensity correlation about `1 - k*|strain|`.  Oblique
      illumination also shifts the spectrum across the pupil by
      `k*strain*illumination`, compared with the pupil radius `na`, and
      defocus adds a quadratic phase difference across the pupil.  This is
      Yamaguchi's statement that image-field decorrelation is set by the
      speckle displacement on the pupil compared with the aperture.

    SimSpeckle's `corr_coeff.m` is not used here.  Its deformation field is a
    constant, so it applies a uniform shift rather than a strain, and it
    shifts by interpolating the irradiance, which does not move the surface
    and so cannot produce strain-induced decorrelation.

    `strain` is the strain added per frame.  A single number stretches along
    x, which is axis 0 for a trace and axis 1, horizontal in `imshow`, for an
    image.  A tuple gives one strain per axis in the order of `shape`, so
    `(-nu * e, e)` includes a Poisson contraction.  Negative values compress.
    `illumination` follows the same rule: it is the sine of the angle of
    incidence along x, or one direction cosine of the source per axis, and
    together they must stay below 1.  The target is padded so that cells
    moving or blurring into view are drawn from the same random surface
    rather than wrapping around.

    The wavelength, in pixels, follows from `2 * pix_per_speckle * na`, so
    `na` matters only when `defocus` or `illumination` is non-zero; the depth
    of focus is then `wavelength / na**2 = 2 * pix_per_speckle / na` pixels.
    Defocus is paraxial, so keep `na` modest.

    Args:
        shape:           integer or 2-tuple giving the shape of each frame
        pix_per_speckle: number of pixels per smallest in-focus speckle, at least 2
        strain:          strain added per frame, a number or one per axis
        frames:          number of frames; the first is unstrained
        defocus:         distance of the observed plane from focus, in object space [pixels]
        illumination:    direction sine of the collimated illumination, a number or one per axis
        na:              numerical aperture of the imaging system, between 0 and 1
        rng:             None for numpy's global state, or a seed, Generator, or RandomState

    Returns:
        array of shape `shape + (frames,)`, the frame on the last axis
    """
    dims = _normalize_shape(shape)
    ndim = len(dims)

    if ndim == 3:
        raise ValueError("strained speckle is an image-plane pattern; shape must have one or two dimensions.")

    _require_finite("pix_per_speckle", pix_per_speckle)
    if pix_per_speckle < 2:
        raise ValueError("pix_per_speckle must be at least 2 for image-plane speckle.")

    _require_finite("frames", frames)
    if int(frames) != frames or frames < 1:
        raise ValueError("frames must be a positive integer.")
    frames = int(frames)

    def per_axis(name, value):
        """Spread a scalar along x, or check that a sequence has one entry per axis."""
        if np.ndim(value) == 0:
            out = np.zeros(ndim)
            out[0 if ndim == 1 else 1] = value
        else:
            out = np.asarray(value, dtype=float)
            if out.shape != (ndim,):
                raise ValueError(f"{name} must be a number or have one entry per dimension of shape.")
        _require_finite(name, out)
        return out

    step = per_axis("strain", strain)
    tilt = per_axis("illumination", illumination)
    _require_finite("defocus", defocus)
    _require_finite("na", na)
    if not 0 < na < 1:
        raise ValueError("na must be between 0 and 1.")
    if np.sum(tilt**2) >= 1:
        raise ValueError("illumination must have direction sines whose squares sum to less than 1.")

    total = np.max(np.abs(step)) * (frames - 1)
    if total >= 0.5:
        raise ValueError("the strain accumulated over all frames must stay below 0.5.")

    wavelength = 2 * pix_per_speckle * na

    # pad so that every cell that can reach the frame, within a few speckles
    # of its edge, comes from the surface rather than a wrapped copy; defocus
    # widens the point-spread function to na*|defocus| on each side and
    # moves the speckle by up to |defocus|*total*|illumination|
    margin = 4 * pix_per_speckle + abs(defocus) * (na + total * np.max(np.abs(tilt)))
    pads = [int(np.ceil((total * n / 2 + margin) / (1 - total))) for n in dims]
    sizes = [n + 2 * pad for n, pad in zip(dims, pads)]

    # the pupil passes spatial frequencies out to na/wavelength, a radius
    # that puts pix_per_speckle pixels across the smallest in-focus speckle
    freqs = []
    for size in sizes:
        radius = size / (2 * pix_per_speckle)
        freqs.append(np.arange(-int(radius), int(radius) + 1) / size)
    grids = np.meshgrid(*freqs, indexing="ij")
    rho2 = sum(g**2 for g in grids)
    pupil = (rho2 * (2 * pix_per_speckle) ** 2 <= 1) * np.exp(1j * np.pi * wavelength * defocus * rho2)

    rng = _get_rng(rng)
    # circular Gaussian reflectance; its scale is irrelevant after normalizing
    surface = rng.normal(size=sizes) + 1j * rng.normal(size=sizes)

    # image pixels that are kept, and the inverse transform onto them
    inverse = [np.exp(2j * np.pi * np.outer(np.arange(pad, pad + n), f)) for n, pad, f in zip(dims, pads, freqs)]

    cube = np.empty(dims + (frames,))
    for k in range(frames):
        forward = []
        for size, f, e, s in zip(sizes, freqs, step, tilt):
            centre = (size - 1) / 2
            moved = centre + (1 + k * e) * (np.arange(size) - centre)
            # the illumination phase exp(-2 pi i s x / wavelength) at the moved
            # cell offsets the frequency at which the spectrum is sampled
            forward.append(np.exp(-2j * np.pi * np.outer(f + s / wavelength, moved)))

        if ndim == 1:
            spectrum = forward[0] @ surface
            field = inverse[0] @ (pupil * spectrum)
        else:
            spectrum = forward[0] @ surface @ forward[1].T
            field = inverse[0] @ (pupil * spectrum) @ inverse[1].T
        cube[..., k] = abs(field) ** 2

    cube /= np.max(cube) or 1
    return cube


def create_oct_speckle(shape, pix_per_speckle, mua=2, musp=30, dz=1 / 300, rng=None):
    """
    Generate an OCT B-scan whose speckle statistics change with depth.

    Rows are depth and columns are lateral position.  Two things happen as the
    beam goes deeper.  The speckle contrast falls, because light reaching depth
    has been scattered many times and arrives as more than one independent
    contribution, and the mean irradiance falls, because the tissue absorbs and
    scatters the light away.

    The contrast change is a sweep of the degree of polarization.  At the
    surface the light is a single fully developed pattern, `polarization = 1`
    and `K = 1`.  At the bottom two independent patterns add in irradiance,
    `polarization = 0` and `K = 1/sqrt(2)`, which is what `create_unpolarized`
    produces.  In between, the contrast of the returned image is::

        K = sqrt((1 + polarization**2) / 2)

    which is the third value returned.  The mean irradiance decays as
    `exp(-mu_eff * z)`, with the diffusion approximation for the effective
    attenuation coefficient::

        mu_eff = sqrt(3 * mua * (mua + musp))

    The defaults describe aorta and put one scattering event in each row.

    Unlike the other generators, the image is not rescaled to a maximum of
    one.  Each pattern starts that way, but blending and attenuation change
    it, so the brightest pixel is generally not exactly one, and the bottom
    rows are dimmer by `exp(-mu_eff * depth[-1])`.  Rescaling would not
    change that ratio, but leaving the values alone keeps the surface rows
    on the same scale as `create_exponential`.

    This is a translation of SimSpeckle's `OCT_speckle3.m`, with one change.
    That script blends the surface pattern against an already-unpolarized
    pattern, so three independent patterns contribute at intermediate depth
    with weights `1-a`, `a/2`, and `a/2`.  Its contrast therefore falls past
    `1/sqrt(2)` to a minimum of `1/sqrt(3)` at two thirds depth and then climbs
    back, which is not what its own comments describe.  Blending two patterns
    instead falls monotonically to `1/sqrt(2)` and reaches exactly the
    unpolarized pattern at the bottom.

    Args:
        shape:           tuple giving the depth and width of the image
        pix_per_speckle: number of pixels per smallest speckle
        mua:             absorption coefficient [1/cm]
        musp:            reduced scattering coefficient [1/cm]
        dz:              depth of one row [cm]
        rng:             None for numpy's global state, or a seed, Generator, or RandomState

    Returns:
        image, depth of each row, and the expected contrast of each row
    """
    dims = _normalize_shape(shape)
    _validate_speckle(pix_per_speckle, 1)

    if len(dims) != 2:
        raise ValueError("an OCT image is depth by width, so shape must have two dimensions.")

    _require_finite("mua", mua)
    _require_finite("musp", musp)
    _require_finite("dz", dz)
    if mua < 0 or musp < 0:
        raise ValueError("mua and musp must not be negative.")

    if dz <= 0:
        raise ValueError("dz must be positive.")

    rows = dims[0]
    # resolved once, so an integer seed does not give two identical patterns
    rng = _get_rng(rng)
    surface = create_exponential(dims, pix_per_speckle, rng=rng)
    deep = create_exponential(dims, pix_per_speckle, rng=rng)
    deep = deep * (np.mean(surface) / np.mean(deep))  # equal means, as the original does

    # depth sweeps the degree of polarization from one at the surface to zero
    polarization = 1 - np.arange(rows) / (rows - 1)
    p = polarization[:, np.newaxis]
    image = 0.5 * (1 + p) * surface + 0.5 * (1 - p) * deep

    depth = np.arange(rows) * dz
    mu_eff = np.sqrt(3 * mua * (mua + musp))
    image *= np.exp(-mu_eff * depth)[:, np.newaxis]

    contrast = np.sqrt((1 + polarization**2) / 2)
    return image, depth, contrast


def create_unpolarized(shape, pix_per_speckle, alpha=None, beta=None, aperture=None, rng=None):
    """
    Generate an unpolarized speckle irradiance pattern.

    The pattern is the incoherent sum of two independent fully-developed
    speckle patterns, one per polarization state.  Its irradiance therefore
    follows a gamma distribution with shape 2, and the speckle contrast is
    1/sqrt(2) rather than the unity contrast of the polarized case.

    This is the zero-polarization limit that Duncan & Kirkpatrick call
    Rayleigh, and it is exactly `create_exponential(..., polarization=0)`.
    `shape` and the remaining arguments behave as they do there.

    Args:
        shape:           integer or tuple giving the shape of the pattern
        pix_per_speckle: number of pixels per smallest speckle
        alpha:           ratio of x to y speckle size (2D and 3D)
        beta:            ratio of x to z speckle size (3D only)
        aperture:        shape of the illuminated aperture (2D and 3D)
        rng:             None for numpy's global state, or a seed, Generator, or RandomState

    Returns:
        array with the requested shape
    """
    return create_exponential(
        shape, pix_per_speckle, alpha=alpha, beta=beta, aperture=aperture, polarization=0, rng=rng
    )


def _sqrt_matrix(x):
    """
    Generate the square root of x but scaled as integers from 0-255.

    Args:
        x: numpy array to be scaled
    Returns:
        scaled array of integers
    """
    mx = np.max(x) or 1
    y = 255 * np.sqrt(x / mx)
    return y.astype(int)


def local_contrast(x, kernel):
    """
    Calculate local speckle contrast over a sliding window.

    The kernel must have the same number of dimensions as the speckle
    pattern, so the same function serves one, two, and three dimensions.

    Only valid positions of the correlation are returned, so no value is
    contaminated by zero padding at the edges.  An M-long pattern with an
    N-long kernel yields M-N+1 values, and likewise per axis in 2D and 3D.

    The kernel marks the window with ones and everything else with zeros,
    such as `np.ones((5, 5))` or a boolean disc.  Weighted kernels are
    rejected, because the unbiased variance divides by one less than the
    number of samples, which has no meaning for fractional weights.

    A window whose mean is zero has no defined contrast and gives NaN, as
    does the overall contrast of an all-zero pattern.

    Args:
        x: speckle pattern
        kernel: zeros and ones marking the window over which contrast is found

    Returns:
        local_contrast_image, total_contrast
    """
    if np.ndim(x) != np.ndim(kernel):
        raise ValueError("kernel must have the same number of dimensions as the speckle pattern.")

    kernel = np.asarray(kernel)
    if not np.all((kernel == 0) | (kernel == 1)):
        raise ValueError("kernel must contain only zeros and ones.")

    # normalization total for kernel
    Nk = np.sum(kernel)

    if Nk < 2:
        raise ValueError("kernel must cover at least two samples.")

    # float, because squaring an integer image silently wraps: a uint8 255**2
    # comes back as 1 and the variance then clips to zero everywhere
    x = np.asarray(x, dtype=float)

    # a zero mean has no contrast; return NaN quietly rather than warn
    with np.errstate(divide="ignore", invalid="ignore"):
        K = np.std(x) / np.mean(x)

    # local mean and the summed square over the kernel
    mu_x = scipy.signal.correlate(x, kernel, mode="valid") / Nk
    sum_sq = scipy.signal.correlate(x**2, kernel, mode="valid")

    # the unbiased sample variance, as in the SimSpeckle original; dividing by
    # Nk instead would bias the contrast low by sqrt(Nk/(Nk-1)), which is 12%
    # for a five-sample window.  Clipped because rounding can push it below zero
    var_x = np.maximum((sum_sq - Nk * mu_x**2) / (Nk - 1), 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        C = np.sqrt(var_x) / mu_x
    return C, K


def autocorrelation(x):
    """
    Find the autocorrelation of an array of any dimension.

    This is a little different from the standard autocorrelation because
    (1) the mean is subtracted before correlation
    (2) the autocorrelation is normalized to maximum value
    (3) only non-negative lags are returned

    The last point is what keeps the result the same shape as the input.  The
    full correlation is symmetric about zero lag, so in one dimension the
    right hand side carries everything; in two or three the same is true of
    the quadrant or octant reaching out from the origin, and `result[0]`,
    `result[0, 0]`, or `result[0, 0, 0]` is the zero-lag peak.

    Args:
        x: array of any dimension

    Returns:
        autocorrelation array of the same shape
    """
    xx = np.asarray(x, dtype=float)
    xx = xx - np.mean(xx)
    result = scipy.signal.correlate(xx, xx, mode="full")

    mx = np.max(result) or 1
    # zero lag sits at the middle of each axis, exactly where correlate puts it
    middle = tuple(slice(n - 1, None) for n in xx.shape)
    return result[middle] / mx


def box_muller(mu, sigma, N=1, rng=None):
    """
    Generate random pairs of normally distributed numbers.

    Box and Muller generates pairs of independent, standard,
    normally distributed (zero expectation, unit variance) random numbers,
    given a source of uniformly distributed random numbers.

    This is `Y1` and `Y2` in the Gaussian copula construction.

    see Duncan & Kirkpatrick, "Algorithms for simulation of speckle," in SPIE
    Vol. 6855 (2008), eq. (5a)

    Args:
        mu: average value
        sigma: standard deviation of normal distribution
        N: number of pairs to generate
        rng: None for numpy's global state, or a seed, Generator, or RandomState

    Returns:
        pairs of random numbers
    """
    _require_finite("mu", mu)
    _require_finite("sigma", sigma)
    _require_finite("N", N)
    if int(N) != N or N < 1:
        raise ValueError("N must be a positive integer.")
    N = int(N)
    rng = _get_rng(rng)
    # 1 - u lies in (0, 1], so the logarithm never sees zero
    x1 = 1 - rng.random(N)
    x2 = rng.random(N)
    tmp = sigma * np.sqrt(-2 * np.log(x1))
    y1 = mu + tmp * np.cos(2 * np.pi * x2)
    y2 = mu + tmp * np.sin(2 * np.pi * x2)
    return y1, y2


def zvalues(r, N=1, rng=None):
    """
    Generate correlated pairs of standard normal deviates.

    Each returned array is normally distributed with zero mean and unit
    variance, and the two arrays have correlation coefficient `r`.

    This is `Z1` and `Z2` in the Gaussian copula construction, obtained by
    scaling and rotating the independent pair from `box_muller`.

    see Duncan & Kirkpatrick, "Algorithms for simulation of speckle," in SPIE
    Vol. 6855 (2008), eq. (7)

    Args:
        r: correlation coefficient of the pair, -1 <= r <= 1
        N: number of pairs to generate
        rng: None for numpy's global state, or a seed, Generator, or RandomState

    Returns:
        pairs of correlated standard normal deviates
    """
    _require_finite("r", r)
    if not -1 <= r <= 1:
        raise ValueError("correlation coefficient r must satisfy -1 <= r <= 1.")

    y1, y2 = box_muller(0, 1, N, rng=rng)
    z1 = (np.sqrt(1 + r) * y1 - np.sqrt(1 - r) * y2) / np.sqrt(2)
    z2 = (np.sqrt(1 + r) * y1 + np.sqrt(1 - r) * y2) / np.sqrt(2)
    return z1, z2


def tvalues(r, N=1, rng=None):
    """
    Generate correlated pairs of uniformly distributed numbers.

    Correlated standard normal deviates are mapped through the normal CDF,
    so each returned array is uniform on [0, 1] while the pair remains
    dependent.  This is `T1` and `T2`, the percentile transformation that
    completes the Gaussian copula construction.

    The `T` is the paper's variable name and has nothing to do with the
    Student t-distribution.  Note also that `r` sets the correlation of the
    underlying normal pair; the correlation of the returned uniforms is
    (6/pi)*arcsin(r/2), which is 0.483 when r=0.5.

    see Duncan & Kirkpatrick, "Algorithms for simulation of speckle," in SPIE
    Vol. 6855 (2008), eq. (8)

    Args:
        r: correlation coefficient of the underlying normal pair, -1 <= r <= 1
        N: number of pairs to generate
        rng: None for numpy's global state, or a seed, Generator, or RandomState

    Returns:
        pairs of correlated numbers uniform on [0, 1]
    """
    z1, z2 = zvalues(r, N=N, rng=rng)
    t1 = scipy.stats.norm.cdf(z1)
    t2 = scipy.stats.norm.cdf(z2)
    return t1, t2
