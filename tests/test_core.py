"""Tests for pyspeckle.core: speckle generation, contrast, and the copula chain."""

import warnings

import numpy as np
import pytest
import scipy.stats
import pyspeckle


def test_autocorrelation_length():
    """Test length of autocorrelation."""
    arr = np.array([1, 2, 3, 4, 5])
    assert len(pyspeckle.autocorrelation(arr)) == len(arr)


def test_autocorrelation_value():
    """Test max value of autocorrelation."""
    arr = np.array([1, 2, 3, 4, 5])
    autocorr = pyspeckle.autocorrelation(arr)
    assert autocorr[0] == 1  # It's normalized to have a max of 1


def test_autocorrelation_value2():
    """Test autocorrelation with zeros."""
    arr = np.array([0, 0, 0])
    autocorr = pyspeckle.autocorrelation(arr)
    assert autocorr[0] == 0  # It's normalized to have a max of 1


@pytest.mark.parametrize("shape", [(5,), (9, 7), (5, 6, 7)])
def test_autocorrelation_keeps_its_shape(shape):
    """Returning only non-negative lags makes the result match the input."""
    autocorr = pyspeckle.autocorrelation(np.random.rand(*shape))
    assert autocorr.shape == shape
    assert autocorr[(0,) * len(shape)] == pytest.approx(1)


def test_autocorrelation_2D_matches_direct_sum():
    """The transform agrees with summing overlapping samples by hand."""
    x = np.random.rand(9, 7)
    centered = x - x.mean()
    M, N = x.shape
    direct = np.zeros((M, N))
    for i in range(M):
        for j in range(N):
            direct[i, j] = np.sum(centered[i:, j:] * centered[: M - i, : N - j])
    assert pyspeckle.autocorrelation(x) == pytest.approx(direct / direct.max())


def test_autocorrelation_2D_is_isotropic():
    """An isotropic field correlates the same in every direction."""
    # the 6-8-10 triple keeps the compared lags exactly equidistant
    field = pyspeckle.create_correlated((512, 512), 0, 1, 12, "gaussian")
    autocorr = pyspeckle.autocorrelation(field)
    lags = [autocorr[6, 8], autocorr[8, 6], autocorr[10, 0], autocorr[0, 10]]
    assert max(lags) - min(lags) < 0.05


def test_create_exponential_shape_and_range():
    """Output is length M, normalized to a maximum of one."""
    result = pyspeckle.create_exponential(64, 2)
    assert result.shape == (64,)
    assert 0 <= np.min(result)
    assert np.max(result) <= 1.0


def test_exponential_2D_shape_of_output():
    """Test shape of create_exponential."""
    result = pyspeckle.create_exponential((10, 10), 2)
    assert result.shape == (10, 10)


def test_create_exponential_shape():
    """Test shape of create_exponential with params."""
    speckle = pyspeckle.create_exponential((50, 50), 2, alpha=1, aperture="ellipse", polarization=1)
    assert speckle.shape == (50, 50)


def test_exponential_2D_maximum_value():
    """Test max value of create_exponential."""
    result = pyspeckle.create_exponential((10, 10), 2)
    assert np.max(result) <= 1.0


def test_create_exponential_fractional_pix_per_speckle():
    """Non-integer pixels per speckle used to raise TypeError from np.random.rand."""
    result = pyspeckle.create_exponential((64, 64), 2.5)
    assert result.shape == (64, 64)
    assert np.max(result) <= 1.0


@pytest.mark.parametrize("shape", [5, (5, 5), (7, 9), (5, 5, 5)])
@pytest.mark.parametrize("pix_per_speckle", [1, 1.1])
def test_small_odd_speckle_shapes_are_not_truncated(shape, pix_per_speckle):
    """The transform must be large enough to return every requested sample."""
    expected = (shape,) if isinstance(shape, int) else shape
    assert pyspeckle.create_exponential(shape, pix_per_speckle, rng=0).shape == expected


def test_other_generators_keep_odd_shape_at_minimum_sampling():
    """All generators using the aperture helper preserve the requested frame shape."""
    assert pyspeckle.create_unpolarized(5, 1, rng=0).shape == (5,)
    assert pyspeckle.create_translating_speckle(5, 1, 1, 2, rng=0).shape == (5, 2)
    cube, _ = pyspeckle.create_decorrelating_speckle(5, 1, [1, 0], rng=0)
    assert cube.shape == (5, 2)


def test_create_exponential_speckle_size():
    """Speckle size grows in proportion to pix_per_speckle."""

    def half_width(line):
        """Lag at which the autocorrelation first falls below one half."""
        return np.argmax(pyspeckle.autocorrelation(line) < 0.5)

    narrow = half_width(pyspeckle.create_exponential(4096, 2))
    wide = half_width(pyspeckle.create_exponential(4096, 8))
    assert wide > 2 * narrow


def test_exponential_2D_non_circular_shapes():
    """Verify that other shapes work with create_exponential."""
    apertures = ["ellipse", "rectangle", "annulus", "ELLIPSE", "Rectangle", "ANNULus"]
    for aperture in apertures:
        result = pyspeckle.create_exponential((10, 10), 2, aperture=aperture)
        assert result.shape == (10, 10)
        assert np.max(result) <= 1.0


@pytest.mark.parametrize(
    "generator,expected",
    [
        (pyspeckle.create_exponential, 1.0),  # exponential irradiance
        (pyspeckle.create_unpolarized, 1 / np.sqrt(2)),  # gamma-2 irradiance
    ],
)
def test_speckle_contrast_1D(generator, expected):
    """Speckle contrast is unity when polarized and 1/sqrt(2) when not."""
    speckle = generator(16384, 2)
    contrast = np.std(speckle) / np.mean(speckle)
    assert abs(contrast - expected) < 0.05


@pytest.mark.parametrize(
    "generator,expected",
    [
        (pyspeckle.create_exponential, 1.0),  # exponential irradiance
        (pyspeckle.create_unpolarized, 1 / np.sqrt(2)),  # gamma-2 irradiance
    ],
)
def test_speckle_contrast_2D(generator, expected):
    """Speckle contrast is unity when polarized and 1/sqrt(2) when not."""
    speckle = generator(256, 2)
    contrast = np.std(speckle) / np.mean(speckle)
    assert abs(contrast - expected) < 0.05


@pytest.mark.parametrize(
    "generator,expected",
    [
        (pyspeckle.create_exponential, 1.0),  # exponential irradiance
        (pyspeckle.create_unpolarized, 1 / np.sqrt(2)),  # gamma-2 irradiance
    ],
)
def test_speckle_contrast_3D(generator, expected):
    """Speckle contrast is unity when polarized and 1/sqrt(2) when not."""
    speckle = generator((32, 32, 32), 2)
    contrast = np.std(speckle) / np.mean(speckle)
    assert abs(contrast - expected) < 0.05


def test_speckle_contrast_2D_independent_of_resolution():
    """Contrast is a first-order statistic, so pix_per_speckle must not change it."""
    for pix_per_speckle in (2, 4, 8):
        speckle = pyspeckle.create_exponential((256, 256), pix_per_speckle)
        assert abs(np.std(speckle) / np.mean(speckle) - 1) < 0.1


def test_create_exponential_polarization_sweep():
    """Contrast falls monotonically from 1 to 1/sqrt(2) as polarization goes to zero."""
    contrasts = []
    for polarization in (1.0, 0.75, 0.5, 0.25, 0.0):
        speckle = pyspeckle.create_exponential(16384, 2, polarization=polarization)
        contrasts.append(np.std(speckle) / np.mean(speckle))
    assert abs(contrasts[0] - 1) < 0.05
    assert abs(contrasts[-1] - 1 / np.sqrt(2)) < 0.05
    assert np.all(np.diff(contrasts) < 0.01)  # non-increasing


def test_create_exponential_invalid_pol1():
    """Test invalid polarization."""
    with pytest.raises(ValueError):
        pyspeckle.create_exponential((10, 10), 2, polarization=-1)


def test_create_exponential_invalid_pol2():
    """Test2 invalid polarization."""
    with pytest.raises(ValueError):
        pyspeckle.create_exponential((10, 10), 2, polarization=2)


def test_exponential_2D_polarization_values():
    """Test valid polarizations."""
    for polarization in [0, 0.5, 1]:
        result = pyspeckle.create_exponential((10, 10), 2, polarization=polarization)
        assert result.shape == (10, 10)
        assert np.max(result) <= 1.0


@pytest.mark.parametrize("shape", [256, (48, 64), (16, 16, 16)])
@pytest.mark.parametrize("polarization", [0, 0.5])
def test_partial_polarization_mixes_before_normalizing(shape, polarization):
    """
    One still frame of translating speckle is the same pattern.

    Scaling each polarization by its own maximum before mixing gives them
    unequal means, and so a degree of polarization other than the one asked for.
    """
    still = pyspeckle.create_translating_speckle(shape, 2, 0, 1, polarization=polarization, rng=0)
    pattern = pyspeckle.create_exponential(shape, 2, polarization=polarization, rng=0)
    assert np.allclose(pattern, still[..., 0], atol=1e-12)


def test_create_unpolarized_matches_zero_polarization():
    """The wrapper is exactly create_exponential(..., polarization=0)."""
    np.random.seed(3)
    wrapper = pyspeckle.create_unpolarized(256, 2)
    np.random.seed(3)
    explicit = pyspeckle.create_exponential(256, 2, polarization=0)
    assert np.array_equal(wrapper, explicit)


def test_create_unpolarized_irradiance_is_gamma2():
    """Unpolarized irradiance follows a gamma distribution with shape 2."""
    speckle = pyspeckle.create_unpolarized(16384, 2)
    speckle = speckle / np.mean(speckle)
    # decimate to near-independent samples; neighbours within a speckle correlate
    assert scipy.stats.kstest(speckle[::16], "gamma", args=(2, 0, 0.5)).pvalue > 0.01


def test_create_unpolarized_uses_beta():
    """Verify beta reaches the mask; the unpolarized recursion used to drop it."""
    M = 24
    speckle = pyspeckle.create_unpolarized((M, M, M), 2, beta=3)
    assert speckle.shape == (M, M, M)

    def half_width(line):
        """Lag at which the autocorrelation first falls below one half."""
        return np.argmax(pyspeckle.autocorrelation(line.astype(float)) < 0.5)

    # axis 1 is x and axis 2 is z
    x_width = np.mean([half_width(speckle[i, :, k]) for i in range(0, M, 4) for k in range(0, M, 4)])
    z_width = np.mean([half_width(speckle[i, j, :]) for i in range(0, M, 4) for j in range(0, M, 4)])

    # beta>1 stretches the speckle along x; dropping beta leaves it isotropic
    assert x_width / z_width > 1.4


def test_alpha_stretches_the_same_axis_in_2D_and_3D():
    """alpha>1 widens the speckle along x, which is axis 1 in both 2D and 3D."""

    def half_width(line):
        """Lag at which the autocorrelation first falls below one half."""
        return np.argmax(pyspeckle.autocorrelation(line.astype(float)) < 0.5)

    image = pyspeckle.create_exponential((128, 128), 4, alpha=3)
    across = np.mean([half_width(image[i, :]) for i in range(0, 128, 8)])
    down = np.mean([half_width(image[:, j]) for j in range(0, 128, 8)])
    assert across / down > 1.5

    M = 32
    volume = pyspeckle.create_exponential((M, M, M), 4, alpha=3)
    across = np.mean([half_width(volume[i, :, k]) for i in range(0, M, 4) for k in range(0, M, 4)])
    down = np.mean([half_width(volume[:, j, k]) for j in range(0, M, 4) for k in range(0, M, 4)])
    assert across / down > 1.5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"polarization": -1},
        {"polarization": 2},
        {"pix_per_speckle": 0.5},
        {"pix_per_speckle": np.nan},
        {"polarization": np.nan},
        {"shape": 1},
        {"shape": 8.5},
        {"shape": (8.5,)},
        {"shape": None},  # neither a number nor a sequence
        {"shape": True},  # a bool is an int, but not a size
        {"pix_per_speckle": "two"},  # not a number at all
        {"alpha": 2},  # anisotropy is meaningless along a line
        {"beta": 2},
        {"aperture": "ellipse"},  # a 1D aperture is always a segment
    ],
)
def test_create_exponential_1D_invalid_args(kwargs):
    """Bad arguments, and arguments that do not apply in 1D, raise ValueError."""
    args = {"shape": 64, "pix_per_speckle": 2}
    args.update(kwargs)
    with pytest.raises(ValueError):
        pyspeckle.create_exponential(**args)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pix_per_speckle": 0.5},  # undersampled
        {"shape": (1, 1)},  # radius rounds down to zero
        {"alpha": 0.001},  # y radius rounds down to zero
        {"alpha": np.nan},
        {"beta": 2},  # there is no third axis in 2D
        {"aperture": "banana"},
    ],
)
def test_create_exponential_2D_invalid_args(kwargs):
    """Bad arguments, and arguments that do not apply in 2D, raise ValueError."""
    args = {"shape": (64, 64), "pix_per_speckle": 2}
    args.update(kwargs)
    with pytest.raises(ValueError):
        pyspeckle.create_exponential(**args)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"polarization": -5},
        {"polarization": 2},
        {"aperture": "banana"},
        {"beta": np.inf},
        {"pix_per_speckle": 0.5},
        {"shape": (1, 1, 1)},
        {"shape": (8, 8, 8, 8)},  # four dimensions are not supported
    ],
)
def test_create_exponential_3D_invalid_args(kwargs):
    """Bad arguments raise ValueError rather than failing inside numpy."""
    args = {"shape": (8, 8, 8), "pix_per_speckle": 2}
    args.update(kwargs)
    with pytest.raises(ValueError):
        pyspeckle.create_exponential(**args)


def test_local_contrast_1D_matches_global():
    """Local contrast over a long window should approach the global contrast."""
    speckle = pyspeckle.create_exponential(8192, 2)
    n = 51
    C, K = pyspeckle.local_contrast(speckle, np.ones(n))

    # only valid positions of the correlation are returned
    assert C.shape == (speckle.size - n + 1,)

    assert abs(K - 1) < 0.2
    assert abs(np.mean(C) - 1) < 0.2


def test_local_contrast_2D_matches_global():
    """Local contrast over a large kernel should approach the global contrast."""
    speckle = pyspeckle.create_exponential((256, 256), 2)
    n = 15
    C, K = pyspeckle.local_contrast(speckle, np.ones((n, n)))

    # only valid pixels of the convolution are returned
    assert C.shape == (speckle.shape[0] - n + 1, speckle.shape[1] - n + 1)

    # fully developed speckle has unity contrast, and a 15x15 window recovers
    # most of it; a missing kernel normalization drops this by a factor of n
    assert abs(K - 1) < 0.2
    assert abs(np.mean(C) - 1) < 0.2


def test_local_contrast_3D_matches_global():
    """Local contrast over a large volume should approach the global contrast."""
    M, n = 32, 9
    speckle = pyspeckle.create_exponential((M, M, M), 2)
    C, K = pyspeckle.local_contrast(speckle, np.ones((n, n, n)))

    # only valid positions of the correlation are returned
    assert C.shape == (M - n + 1,) * 3

    assert abs(K - 1) < 0.2
    assert abs(np.mean(C) - 1) < 0.2


def test_local_contrast_2D_integer_image():
    """An 8-bit image must not overflow when squared; it used to give all zeros."""
    speckle = pyspeckle.create_exponential((128, 128), 4)
    as_uint8 = (255 * speckle).astype(np.uint8)

    C, K = pyspeckle.local_contrast(as_uint8, np.ones((10, 10)))
    assert np.all(np.isfinite(C))
    assert C.max() > 0.1  # was exactly 0 everywhere while uint8 wrapped
    assert abs(K - 1) < 0.2

    # the same data as float must give the same answer
    C_float, _ = pyspeckle.local_contrast(as_uint8.astype(float), np.ones((10, 10)))
    assert np.allclose(C, C_float)


def test_local_contrast_1D_rejects_wrong_kernel_rank():
    """A 2D kernel cannot be used on a 1D pattern."""
    speckle = pyspeckle.create_exponential(256, 2)
    with pytest.raises(ValueError):
        pyspeckle.local_contrast(speckle, np.ones((3, 3)))


def test_local_contrast_3D_rejects_wrong_kernel_rank():
    """A 2D kernel cannot be used on a 3D pattern."""
    speckle = pyspeckle.create_exponential((16, 16, 16), 2)
    with pytest.raises(ValueError):
        pyspeckle.local_contrast(speckle, np.ones((3, 3)))


def test_ellipse_mask():
    """Basic functionality for ellipse mask."""
    mask = pyspeckle.core._create_mask(10, 3, 4)  # pylint: disable=protected-access
    assert mask.shape == (10, 10)
    assert mask[5, 5]
    assert mask[0, 6] == 0
    assert mask[9, 9] == 0


def test_rectangle_mask():
    """Basic functionality for rect mask."""
    mask = pyspeckle.core._create_mask(10, 3, 4, shape="rectangle")  # pylint: disable=protected-access
    assert mask.shape == (10, 10)
    assert mask[0, 0]
    assert mask[7, 5]
    assert mask[6, 8] == 0
    assert mask[7, 6] == 0


def test_annulus_mask():
    """Basic functionality for annular mask."""
    mask = pyspeckle.core._create_mask(10, 3, 4, shape="annulus")  # pylint: disable=protected-access
    assert mask.shape == (10, 10)
    assert mask[0, 0] == 0
    assert mask[4, 4] == 0
    assert mask[0, 4]
    assert mask[4, 0]
    assert mask[4, 8]
    assert mask[8, 4]


def test_mask_2D_too_small():
    """The mask array must be at least twice the largest radius."""
    with pytest.raises(ValueError):
        pyspeckle.core._create_mask(6, 5, 4)  # pylint: disable=protected-access


def test_mask_2D_unknown_shape():
    """An unrecognized aperture shape is rejected."""
    with pytest.raises(ValueError):
        pyspeckle.core._create_mask(10, 3, 4, shape="banana")  # pylint: disable=protected-access


def test_mask_3D_cube():
    """The cube aperture fills the corner block of side 2*radius."""
    mask = pyspeckle.core._create_mask_3D(16, 4, 4, 4, shape="cube")  # pylint: disable=protected-access
    assert mask.shape == (16, 16, 16)
    assert mask.sum() == 8**3
    assert mask[0, 0, 0]
    assert mask[7, 7, 7]
    assert not mask[8, 0, 0]


def test_mask_3D_shell():
    """The shell aperture is hollow, keeping points between the two radii."""
    mask = pyspeckle.core._create_mask_3D(16, 2, 4, 4, shape="shell")  # pylint: disable=protected-access
    assert mask.shape == (16, 16, 16)
    assert not mask[4, 4, 4]  # centre is hollow
    assert mask[4, 4, 7]  # inside the outer radius
    assert not mask[0, 0, 0]  # outside the outer radius


def test_mask_3D_case_insensitive():
    """The 3D mask should fold case like the 2D one."""
    upper = pyspeckle.core._create_mask_3D(16, 4, 4, 4, shape="Ellipsoid")  # pylint: disable=protected-access
    lower = pyspeckle.core._create_mask_3D(16, 4, 4, 4, shape="ellipsoid")  # pylint: disable=protected-access
    assert np.array_equal(upper, lower)


def test_mask_3D_unknown_shape():
    """Unknown 3D shapes used to fall through silently to an ellipsoid."""
    with pytest.raises(ValueError):
        pyspeckle.core._create_mask_3D(16, 4, 4, 4, shape="banana")  # pylint: disable=protected-access


def test_mask_3D_too_small():
    """The 3D mask array must be at least twice the largest radius."""
    with pytest.raises(ValueError):
        pyspeckle.core._create_mask_3D(8, 6, 4, 4)  # pylint: disable=protected-access


def test_sqrt_matrix_scales_to_255():
    """The largest value maps to 255 and the square root compresses the range."""
    scaled = pyspeckle.core._sqrt_matrix(np.array([0.0, 0.25, 1.0]))  # pylint: disable=protected-access
    assert scaled.dtype.kind == "i"
    assert list(scaled) == [0, 127, 255]  # 255*sqrt(0.25) = 127.5 truncated


def test_sqrt_matrix_is_scale_invariant():
    """Only the ratio to the maximum matters, not the absolute values."""
    small = pyspeckle.core._sqrt_matrix(np.array([0.0, 0.25, 1.0]))  # pylint: disable=protected-access
    large = pyspeckle.core._sqrt_matrix(np.array([0.0, 25.0, 100.0]))  # pylint: disable=protected-access
    assert np.array_equal(small, large)


def test_sqrt_matrix_all_zeros():
    """An all-zero pattern must not divide by zero."""
    scaled = pyspeckle.core._sqrt_matrix(np.zeros(4))  # pylint: disable=protected-access
    assert np.all(scaled == 0)


def test_sqrt_matrix_preserves_shape():
    """Two-dimensional input keeps its shape."""
    scaled = pyspeckle.core._sqrt_matrix(np.array([[0.0, 1.0], [4.0, 9.0]]))  # pylint: disable=protected-access
    assert scaled.shape == (2, 2)
    assert scaled[1, 1] == 255


def test_box_muller_moments():
    """Both returned arrays are normal with the requested mean and stdev."""
    y1, y2 = pyspeckle.box_muller(3, 2, N=100000)
    assert len(y1) == len(y2) == 100000
    for y in (y1, y2):
        assert abs(np.mean(y) - 3) < 0.05
        assert abs(np.std(y) - 2) < 0.05


@pytest.mark.parametrize("N", [0, -1, 2.5])
def test_box_muller_invalid_N(N):
    """The number of pairs must be a positive integer."""
    with pytest.raises(ValueError):
        pyspeckle.box_muller(0, 1, N=N)


def test_box_muller_pair_is_independent():
    """The Box-Muller pair is uncorrelated."""
    y1, y2 = pyspeckle.box_muller(0, 1, N=100000)
    assert abs(np.corrcoef(y1, y2)[0, 1]) < 0.02


def test_zvalues_correlation_is_r():
    """Verify that r is the correlation coefficient of a standard normal pair."""
    for r in (0.0, 0.5, 0.9):
        z1, z2 = pyspeckle.zvalues(r, N=200000)
        assert abs(np.corrcoef(z1, z2)[0, 1] - r) < 0.02
        assert abs(np.std(z1) - 1) < 0.02
        assert abs(np.mean(z1)) < 0.02


def test_tvalues_are_uniform():
    """The percentile transform gives uniform marginals, not Student t."""
    t1, t2 = pyspeckle.tvalues(0.5, N=100000)
    assert t1.min() >= 0 and t1.max() <= 1
    assert scipy.stats.kstest(t1, "uniform").pvalue > 0.01
    # correlation of the uniforms is (6/pi)*arcsin(r/2), not r itself
    expected = (6 / np.pi) * np.arcsin(0.5 / 2)
    assert abs(np.corrcoef(t1, t2)[0, 1] - expected) < 0.02


def test_create_boiling_speckle_shapes():
    """The cube carries the frame on its last axis, with matching curves."""
    M = 64
    cube, correlation, theory = pyspeckle.create_boiling_speckle((M, M), 2)
    assert cube.shape == (M, M, M + 1)
    assert correlation.shape == (M + 1,)
    assert theory.shape == (M + 1,)
    assert np.max(cube) == 1.0


def test_create_boiling_speckle_frames_are_fully_developed():
    """Each frame is ordinary speckle, so its contrast is one."""
    cube, _, _ = pyspeckle.create_boiling_speckle((96, 96), 2)
    for k in (0, cube.shape[2] // 2, cube.shape[2] - 1):
        frame = cube[:, :, k]
        assert abs(np.std(frame) / np.mean(frame) - 1) < 0.15


def test_create_boiling_speckle_decorrelates():
    """Correlation starts at one, falls, and vanishes after a full diameter."""
    _, correlation, _ = pyspeckle.create_boiling_speckle((96, 96), 2)
    assert abs(correlation[0] - 1) < 1e-9
    assert abs(correlation[-1]) < 0.15
    # monotone apart from noise once the pattern is nearly decorrelated
    assert np.all(np.diff(correlation) < 0.05)


def test_create_boiling_speckle_matches_theory():
    """The measured correlation follows the squared ACF of a circular disc."""
    _, correlation, theory = pyspeckle.create_boiling_speckle((128, 128), 2)
    assert np.max(np.abs(correlation - theory)) < 0.12


def test_create_boiling_speckle_frames_argument():
    """Asking for fewer frames returns a shorter sequence."""
    cube, correlation, theory = pyspeckle.create_boiling_speckle((64, 64), 2, frames=10)
    assert cube.shape == (64, 64, 10)
    assert len(correlation) == len(theory) == 10


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shape": 64},  # one dimension
        {"shape": (64, 64, 64)},  # three
        {"shape": (64, 32)},  # not square
        {"pix_per_speckle": 1},  # pupil cannot slide a full diameter
        {"pix_per_speckle": np.nan},
        {"frames": 0},
        {"frames": 999},
        {"frames": np.nan},
    ],
)
def test_create_boiling_speckle_invalid_args(kwargs):
    """Bad arguments raise ValueError rather than failing inside numpy."""
    args = {"shape": (64, 64), "pix_per_speckle": 2}
    args.update(kwargs)
    with pytest.raises(ValueError):
        pyspeckle.create_boiling_speckle(**args)


def test_create_oct_speckle_shapes():
    """The image is depth by width, with one depth and contrast per row."""
    image, depth, contrast = pyspeckle.create_oct_speckle((64, 128), 2)
    assert image.shape == (64, 128)
    assert depth.shape == contrast.shape == (64,)


def test_create_oct_speckle_contrast_theory_endpoints():
    """Contrast falls monotonically from fully developed to unpolarized."""
    _, _, contrast = pyspeckle.create_oct_speckle((64, 128), 2)
    assert contrast[0] == pytest.approx(1)
    assert contrast[-1] == pytest.approx(1 / np.sqrt(2))
    assert np.all(np.diff(contrast) < 0)


def test_create_oct_speckle_contrast_follows_theory():
    """Measured contrast tracks sqrt((1 + polarization**2) / 2) at every depth."""
    rows, cols, trials = 64, 512, 8
    measured = np.zeros(rows)
    for _ in range(trials):
        image, _, contrast = pyspeckle.create_oct_speckle((rows, cols), 2, mua=0)
        measured += image.std(axis=1) / image.mean(axis=1)
    measured /= trials
    # the estimator sits a little low with only cols/2 independent speckles, so
    # the tolerance is loose.  It still discriminates: the three-pattern blend of
    # the SimSpeckle original dips to 1/sqrt(3) and misses theory by 0.19 here.
    assert np.max(np.abs(measured - contrast)) < 0.10


def test_create_oct_speckle_attenuation():
    """The mean irradiance decays with the diffusion attenuation coefficient."""
    mua, musp = 2, 30
    image, depth, _ = pyspeckle.create_oct_speckle((256, 256), 2, mua=mua, musp=musp)
    slope = np.polyfit(depth, np.log(image.mean(axis=1)), 1)[0]
    assert -slope == pytest.approx(np.sqrt(3 * mua * (mua + musp)), rel=0.02)


def test_create_oct_speckle_without_absorption_does_not_decay():
    """With mua of zero there is nothing to attenuate the beam."""
    image, _, _ = pyspeckle.create_oct_speckle((64, 256), 2, mua=0)
    rows = np.log(image.mean(axis=1))
    # the same tissue with absorption loses a factor of e^11.8 over these rows
    total_decay = abs(np.polyfit(np.arange(len(rows)), rows, 1)[0]) * len(rows)
    assert total_decay < 0.5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shape": 64},  # one dimension
        {"shape": (64, 64, 64)},  # three
        {"pix_per_speckle": 0},
        {"mua": -1},
        {"musp": -1},
        {"mua": np.nan},
        {"musp": np.inf},
        {"dz": 0},
        {"dz": -1},
        {"dz": np.nan},
    ],
)
def test_create_oct_speckle_invalid_args(kwargs):
    """Bad arguments raise ValueError rather than failing inside numpy."""
    args = {"shape": (64, 64), "pix_per_speckle": 2}
    args.update(kwargs)
    with pytest.raises(ValueError):
        pyspeckle.create_oct_speckle(**args)


def _two_circles(N, separation, radius):
    """Build the pair of circular openings used by SimSpeckle's modulated_speckle."""
    y, x = np.ogrid[:N, :N]
    center = N // 2
    inside = ((x - center) ** 2 + (y - center) ** 2) <= radius**2
    offset = ((x - center - separation) ** 2 + (y - center) ** 2) <= radius**2
    return inside | offset


def test_create_from_aperture_shapes():
    """A user-supplied pupil works in one, two, and three dimensions."""
    assert pyspeckle.create_from_aperture(np.ones(512), 128).shape == (128,)
    assert pyspeckle.create_from_aperture(np.ones((256, 256)), (64, 64)).shape == (64, 64)
    assert pyspeckle.create_from_aperture(np.ones((64, 64, 64)), (16, 16, 16)).shape == (16, 16, 16)


def test_create_from_aperture_is_fully_developed():
    """A single opening gives ordinary speckle with unit contrast."""
    aperture = _two_circles(512, 0, 32)  # separation of zero leaves one circle
    speckle = pyspeckle.create_from_aperture(aperture, (256, 256))
    assert abs(speckle.std() / speckle.mean() - 1) < 0.1


def test_create_from_aperture_matches_create_exponential():
    """The same circular pupil reproduces create_exponential's speckle size."""
    M, pix_per_speckle = 256, 4
    N = M * pix_per_speckle
    aperture = _two_circles(N, 0, N / (2 * pix_per_speckle))
    mine = pyspeckle.create_from_aperture(aperture, (M, M))
    theirs = pyspeckle.create_exponential((M, M), pix_per_speckle)

    def speckle_width(x):
        """Row-averaged autocorrelation, measured at half its maximum."""
        acf = np.mean([pyspeckle.autocorrelation(row) for row in x], axis=0)
        return np.sum(acf > 0.5 * acf.max())

    assert abs(speckle_width(mine) - speckle_width(theirs)) <= 2


@pytest.mark.parametrize("separation", [1 / 8, 1 / 4])
def test_create_from_aperture_fringe_period(separation):
    """Two openings modulate the speckle with period = array width / separation."""
    M, N = 128, 512
    pixels = N * separation
    aperture = _two_circles(N, pixels, 0.03 * N)
    power = np.zeros((M, M))
    for _ in range(40):
        speckle = pyspeckle.create_from_aperture(aperture, (M, M))
        power += np.abs(np.fft.fft2(speckle - speckle.mean())) ** 2
    # skip the low frequencies, where the speckle envelope itself lives
    lobe = power.mean(axis=0)[: M // 2]
    peak = np.argmax(lobe[8:]) + 8
    assert M / peak == pytest.approx(N / pixels, abs=0.5)


def test_create_from_aperture_polarization():
    """An unpolarized pupil halves the contrast, as everywhere else."""
    aperture = _two_circles(512, 0, 32)
    speckle = pyspeckle.create_from_aperture(aperture, (256, 256), polarization=0)
    assert abs(speckle.std() / speckle.mean() - 1 / np.sqrt(2)) < 0.1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"aperture": np.ones(256)},  # one dimension, but a 2D shape wanted
        {"aperture": np.ones((256, 128))},  # not square
        {"aperture": np.zeros((256, 256))},  # nothing illuminated
        {"shape": (512, 512)},  # bigger than the aperture array
        {"polarization": -0.5},
        {"polarization": 1.5},
        {"polarization": np.nan},
        {"aperture": np.full((256, 256), np.nan)},
    ],
)
def test_create_from_aperture_invalid_args(kwargs):
    """Bad arguments raise ValueError rather than failing inside numpy."""
    args = {"aperture": np.ones((256, 256)), "shape": (64, 64)}
    args.update(kwargs)
    with pytest.raises(ValueError):
        pyspeckle.create_from_aperture(**args)


def test_local_contrast_rejects_a_single_sample_kernel():
    """The unbiased variance divides by Nk-1, so one sample has no spread."""
    speckle = pyspeckle.create_exponential(256, 2)
    with pytest.raises(ValueError):
        pyspeckle.local_contrast(speckle, np.ones(1))


@pytest.mark.parametrize(
    "make",
    [
        lambda rng: pyspeckle.create_exponential((32, 32), 2, rng=rng),
        lambda rng: pyspeckle.create_unpolarized(256, 2, rng=rng),
        lambda rng: pyspeckle.create_from_aperture(np.ones((16, 16)), (16, 16), polarization=0.5, rng=rng),
        lambda rng: pyspeckle.create_boiling_speckle((16, 16), 2, frames=3, rng=rng)[0],
        lambda rng: pyspeckle.create_translating_speckle((16, 16), 2, 0.5, 3, rng=rng),
        lambda rng: pyspeckle.create_decorrelating_speckle((16, 16), 2, [1, 0.5], rng=rng)[0],
        lambda rng: pyspeckle.create_deformed_speckle((16, 16), 2, 2, strain=0.01, rng=rng),
        lambda rng: pyspeckle.create_oct_speckle((16, 16), 2, rng=rng)[0],
        lambda rng: np.concatenate(pyspeckle.box_muller(0, 1, 10, rng=rng)),
        lambda rng: np.concatenate(pyspeckle.zvalues(0.5, 10, rng=rng)),
        lambda rng: np.concatenate(pyspeckle.tvalues(0.5, 10, rng=rng)),
    ],
)
def test_rng_seed_repeats_and_leaves_global_state_alone(make):
    """An integer rng reproduces a result without consuming numpy's global stream."""
    before = np.random.get_state()[1].copy()
    first = make(7)
    assert np.array_equal(first, make(7))
    assert np.array_equal(first, make(np.random.default_rng(7)))
    assert not np.array_equal(first, make(8))
    assert np.array_equal(before, np.random.get_state()[1])


def test_rng_accepts_a_legacy_random_state():
    """A RandomState is used as is, so two with the same seed agree."""
    first = pyspeckle.create_exponential(64, 2, rng=np.random.RandomState(4))
    assert np.array_equal(first, pyspeckle.create_exponential(64, 2, rng=np.random.RandomState(4)))


def test_rng_none_follows_np_random_seed():
    """Without rng, np.random.seed still controls the result."""
    np.random.seed(3)
    first = pyspeckle.create_exponential(64, 2)
    np.random.seed(3)
    assert np.array_equal(first, pyspeckle.create_exponential(64, 2))


def test_integer_rng_gives_independent_polarization_patterns():
    """The two patterns mixed for unpolarized speckle must differ even with a seed."""
    speckle = pyspeckle.create_unpolarized(4096, 2, rng=1)
    assert np.std(speckle) / np.mean(speckle) < 0.85


def test_oct_surface_and_deep_patterns_differ_with_a_seed():
    """An integer rng must not make the surface and deep patterns identical."""
    image, _, contrast = pyspeckle.create_oct_speckle((64, 256), 2, rng=1)
    bottom = image[-1]
    assert abs(np.std(bottom) / np.mean(bottom) - contrast[-1]) < 0.15


def test_box_muller_never_takes_log_of_zero(monkeypatch):
    """A uniform draw of exactly zero must not produce an infinite deviate."""

    class Zeros:  # pylint: disable=too-few-public-methods
        """A random source that always returns zero."""

        def random(self, n):
            """Return n zeros."""
            return np.zeros(n)

    monkeypatch.setattr(pyspeckle.core, "_get_rng", lambda rng: Zeros())
    y1, y2 = pyspeckle.box_muller(0, 1, 4)
    assert np.all(np.isfinite(y1)) and np.all(np.isfinite(y2))


@pytest.mark.parametrize("r", [-1.5, 1.01])
def test_zvalues_and_tvalues_reject_r_outside_unit_interval(r):
    """|r| > 1 used to return NaN silently."""
    with pytest.raises(ValueError):
        pyspeckle.zvalues(r, 4)
    with pytest.raises(ValueError):
        pyspeckle.tvalues(r, 4)


def test_local_contrast_rejects_weighted_kernel():
    """The unbiased correction only makes sense for a 0/1 window."""
    with pytest.raises(ValueError):
        pyspeckle.local_contrast(np.ones((8, 8)), np.full((3, 3), 0.5))


def test_local_contrast_of_a_disc_matches_direct_windows():
    """A window that is not solid still gives the sample deviation over the mean of its pixels."""
    x = pyspeckle.create_exponential((12, 15), 2)
    disc = np.hypot(*np.ogrid[-2:3, -2:3]) <= 2
    found, _ = pyspeckle.local_contrast(x, disc)
    windows = [[x[i : i + 5, j : j + 5][disc] for j in range(11)] for i in range(8)]
    assert np.allclose(found, [[w.std(ddof=1) / w.mean() for w in row] for row in windows])


def test_local_contrast_accepts_boolean_kernel():
    """A boolean disc is a valid window."""
    speckle = pyspeckle.create_exponential((64, 64), 2)
    C, _ = pyspeckle.local_contrast(speckle, np.ones((5, 5), dtype=bool))
    assert C.shape == (60, 60)


@pytest.mark.parametrize("shape, window", [((50,), (5,)), ((40, 30), (10, 3)), ((20, 18, 16), (3, 4, 5))])
def test_local_contrast_of_solid_window_needs_no_fft(shape, window, monkeypatch):
    """A window of ones is summed directly, because the FFT has failed in Safari."""
    x = np.random.randint(1, 256, size=shape).astype(float)
    windows = np.lib.stride_tricks.sliding_window_view(x, window)
    axes = tuple(range(len(shape), 2 * len(shape)))
    expected = windows.std(axis=axes, ddof=1) / windows.mean(axis=axes)

    def fail(*_args, **_kwargs):
        raise AssertionError("correlate should not be called")

    monkeypatch.setattr("scipy.signal.correlate", fail)
    C, _ = pyspeckle.local_contrast(x, np.ones(window))
    np.testing.assert_allclose(C, expected)


def test_local_contrast_of_zero_region_is_nan_without_warning():
    """A zero-mean window has no contrast; it gives NaN and no RuntimeWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        C, K = pyspeckle.local_contrast(np.zeros((10, 10)), np.ones((3, 3)))
    assert np.all(np.isnan(C))
    assert np.isnan(K)


def test_create_translating_speckle_shape_and_scale():
    """Frames sit on a new last axis and the cube is scaled to a maximum of one."""
    cube = pyspeckle.create_translating_speckle((32, 48), 2, 1, 5)
    assert cube.shape == (32, 48, 5)
    assert np.max(cube) == pytest.approx(1)


def test_create_translating_speckle_moves_along_x_by_whole_pixels():
    """A scalar shift moves the image along axis 1, exactly, by k * shift."""
    cube = pyspeckle.create_translating_speckle((64, 64), 4, 2, 4)
    for k in range(1, 4):
        assert np.allclose(cube[:, 2 * k :, k], cube[:, : -2 * k, 0])


def test_create_translating_speckle_tuple_shift_moves_each_axis():
    """A tuple shift gives one displacement per axis, in the order of shape."""
    cube = pyspeckle.create_translating_speckle((48, 48), 2, (3, -1), 2)
    assert np.allclose(cube[3:, :-1, 1], cube[:-3, 1:, 0])


def test_create_translating_speckle_subpixel_steps_add_up():
    """Two half-pixel steps equal one whole pixel, in 1D and with polarization mixing."""
    trace = pyspeckle.create_translating_speckle(512, 4, 0.5, 3, polarization=0)
    assert np.allclose(trace[1:, 2], trace[:-1, 0])


def test_create_translating_speckle_subpixel_frame_is_between_neighbours():
    """A half-pixel frame is not a copy of either whole-pixel neighbour."""
    trace = pyspeckle.create_translating_speckle(512, 4, 0.5, 3)
    assert not np.allclose(trace[:, 1], trace[:, 0])
    assert not np.allclose(trace[1:, 1], trace[:-1, 0])


@pytest.mark.parametrize("polarization, expected", [(1, 1), (0, 1 / np.sqrt(2))])
def test_create_translating_speckle_frames_keep_their_contrast(polarization, expected):
    """Translation does not change the statistics of any frame."""
    cube = pyspeckle.create_translating_speckle((128, 128), 2, 3.3, 3, polarization=polarization)
    for k in range(3):
        frame = cube[:, :, k]
        assert abs(np.std(frame) / np.mean(frame) - expected) < 0.1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frames": 0},
        {"frames": 2.5},
        {"shift": (1, 2, 3)},  # three entries for a 2D shape
        {"shift": np.nan},
        {"frames": np.nan},
        {"beta": 2},  # beta needs a volume
        {"polarization": 1.5},
    ],
)
def test_create_translating_speckle_invalid_args(kwargs):
    """Bad frame counts, mismatched shifts, and inapplicable arguments raise."""
    args = {"shape": (32, 32), "pix_per_speckle": 2, "shift": 1, "frames": 3}
    args.update(kwargs)
    with pytest.raises(ValueError):
        pyspeckle.create_translating_speckle(**args)


def test_copula_table_is_exact_at_the_ends_and_near_eq12():
    """The exact relation is monotonic and close to the paper's approximation."""
    r, rho = pyspeckle.core._copula_table()  # pylint: disable=protected-access
    assert rho[0] == 0 and rho[-1] == 1
    assert np.all(np.diff(rho) > 0)
    eq12 = np.exp(-((2 * np.pi) ** 2) * (1 - r) / 6)
    assert np.max(np.abs(rho - eq12)) < 0.02


def test_create_decorrelating_speckle_shapes_and_reference():
    """Starting the sequence at 1 makes the first frame the reference."""
    cube, measured = pyspeckle.create_decorrelating_speckle((32, 40), 2, [1, 0.5, 0])
    assert cube.shape == (32, 40, 3)
    assert measured.shape == (3,)
    assert measured[0] == pytest.approx(1)
    assert np.max(cube) == pytest.approx(1)


def test_create_decorrelating_speckle_matches_requested_correlation():
    """Averaged over a few realizations the measured correlation is what was asked for."""
    wanted = np.array([0.9, 0.7, 0.5, 0.3, 0.1])
    measured = np.mean(
        [pyspeckle.create_decorrelating_speckle((128, 128), 2, wanted, rng=seed)[1] for seed in range(6)], axis=0
    )
    assert np.max(np.abs(measured - wanted)) < 0.05


def test_create_decorrelating_speckle_need_not_be_monotonic():
    """Correlation can fall and rise again; the frames follow it."""
    _, measured = pyspeckle.create_decorrelating_speckle((128, 128), 2, [0.2, 0.95, 0.2])
    assert measured[1] > measured[0] + 0.4
    assert measured[1] > measured[2] + 0.4


def test_create_decorrelating_speckle_frames_are_fully_developed():
    """The copula phases are still uniform, so each frame has unit contrast."""
    cube, _ = pyspeckle.create_decorrelating_speckle((128, 128), 2, [1, 0.5, 0])
    for k in range(3):
        frame = cube[:, :, k]
        assert abs(np.std(frame) / np.mean(frame) - 1) < 0.1


@pytest.mark.parametrize("correlation", [[1.2], [-0.1], [np.nan], [], [[1, 0.5]]])
def test_create_decorrelating_speckle_invalid_correlation(correlation):
    """Correlations must be a non-empty 1D sequence of values in [0, 1]."""
    with pytest.raises(ValueError):
        pyspeckle.create_decorrelating_speckle((32, 32), 2, correlation)


def _shift_between(a, b, x0, half=64, search=40):
    """Integer lag that best aligns b with a around x0 in one dimension."""
    ref = a[x0 - half : x0 + half]
    scores = [np.corrcoef(ref, b[x0 - half + d : x0 + half + d])[0, 1] for d in range(-search, search + 1)]
    return int(np.argmax(scores)) - search, max(scores)


def _shift_2d(a, b, y0, x0, half=20, search=10):
    """Sub-pixel (dy, dx) that best aligns a block of b with the block of a centred at (y0, x0)."""
    ref = a[y0 - half : y0 + half, x0 - half : x0 + half].ravel()
    lags = range(-search, search + 1)
    r = np.array(
        [
            [
                np.corrcoef(ref, b[y0 - half + dy : y0 + half + dy, x0 - half + dx : x0 + half + dx].ravel())[0, 1]
                for dx in lags
            ]
            for dy in lags
        ]
    )
    i, j = divmod(int(np.argmax(r)), r.shape[1])

    def vertex(v):
        return 0.5 * (v[0] - v[2]) / (v[0] - 2 * v[1] + v[2]) if len(v) == 3 else 0

    return np.array([i - search + vertex(r[i - 1 : i + 2, j]), j - search + vertex(r[i, j - 1 : j + 2])])


def _yamaguchi_shift(r, defocus, displacement, toward):
    """Eq. (45) without inversion: u = a + defocus * grad[(l_s + z) . a], in (y, x) order."""

    def m_dot_a(p):
        ay, ax, az = displacement(p)
        ly, lx, lz = toward(p)
        return ly * ay + lx * ax + (lz + 1) * az

    grad = [(m_dot_a(r + h) - m_dot_a(r - h)) / 2 for h in (np.array([1.0, 0]), np.array([0, 1.0]))]
    return np.array(displacement(r)[:2]) + defocus * np.array(grad)


def test_create_deformed_speckle_shape_scale_and_reference():
    """Frames sit on a new last axis, the cube peaks at one, and no deformation changes nothing."""
    cube = pyspeckle.create_deformed_speckle((48, 64), 2, 3, strain=0.01)
    assert cube.shape == (48, 64, 3)
    assert np.max(cube) == pytest.approx(1)
    still = pyspeckle.create_deformed_speckle(256, 2, 3, defocus=500, illumination=0.3)
    assert np.allclose(still[:, 0], still[:, 2])


@pytest.mark.parametrize("strain", [0.01, -0.01])
def test_create_deformed_speckle_follows_the_surface(strain):
    """Speckle at x moves by k * strain * (x - c), toward or away from the centre."""
    n, k = 2048, 3
    trace = pyspeckle.create_deformed_speckle(n, 4, k + 1, strain=strain)
    centre = (n - 1) / 2
    for x0 in (300, n - 300):
        expected = k * strain * (x0 - centre)
        found, peak = _shift_between(trace[:, 0], trace[:, k], x0)
        # one realization scatters by about 0.6 pixels around the prediction
        assert abs(found - expected) <= 2
        assert peak > 0.6  # the window itself stretches by 3%, so not 1


def test_create_deformed_speckle_scalar_strain_stretches_x_only():
    """In 2D a scalar strain moves columns far from the centre and leaves rows alone."""
    n = 256
    cube = pyspeckle.create_deformed_speckle((n, n), 4, 3, strain=0.02)
    centre = (n - 1) / 2
    x0 = 200
    rows = slice(100, 156)
    first = cube[rows, :, 0].mean(axis=0)
    last = cube[rows, :, 2].mean(axis=0)
    found, _ = _shift_between(first, last, x0, half=30, search=10)
    assert abs(found - 2 * 0.02 * (x0 - centre)) <= 1
    down, _ = _shift_between(cube[:, 128, 0], cube[:, 128, 2], 180, half=30, search=10)
    assert down == 0  # column x = 128 sits near the centre and y is unstrained


def test_create_deformed_speckle_decorrelates_with_strain():
    """Neighbouring cells move apart, so even the stationary centre slowly decorrelates."""
    n = 256
    cube = pyspeckle.create_deformed_speckle((n, n), 4, 4, strain=0.05)
    # the central columns barely move and y is unstrained, so this is decorrelation
    middle = cube[:, n // 2 - 1 : n // 2 + 1, :]
    corr = [np.corrcoef(middle[..., 0].ravel(), middle[..., k].ravel())[0, 1] for k in range(4)]
    assert corr[0] == pytest.approx(1)
    assert corr[1] > corr[2] > corr[3]
    assert 0.5 < corr[3] < 0.99


@pytest.mark.parametrize("defocus", [2000, -2000])
def test_create_deformed_speckle_defocus_with_oblique_light_moves_speckle(defocus):
    """Yamaguchi eq. (46): defocus adds defocus * strain * illumination to the motion."""
    n, k, strain, tilt = 4096, 2, 0.005, 0.5
    trace = pyspeckle.create_deformed_speckle(n, 4, k + 1, strain=strain, defocus=defocus, illumination=tilt)
    centre = (n - 1) / 2
    x0 = 2048
    expected = k * strain * (x0 - centre) + defocus * k * strain * tilt  # about +-10 pixels
    found, _ = _shift_between(trace[:, 0], trace[:, k], x0, half=96, search=30)
    assert abs(found - expected) <= 3


def test_create_deformed_speckle_defocus_with_normal_light_does_not_move_speckle():
    """With normal illumination the defocus term of eq. (46) vanishes, but decorrelation grows."""
    n, k, strain = 4096, 2, 0.005
    sharp = pyspeckle.create_deformed_speckle(n, 4, k + 1, strain=strain)
    blurred = pyspeckle.create_deformed_speckle(n, 4, k + 1, strain=strain, defocus=2000)
    x0 = 2048
    found, peak_blurred = _shift_between(blurred[:, 0], blurred[:, k], x0, half=96, search=30)
    assert abs(found) <= 2
    _, peak_sharp = _shift_between(sharp[:, 0], sharp[:, k], x0, half=96, search=30)
    assert peak_blurred < peak_sharp


def test_create_deformed_speckle_general_path_matches_separable_path():
    """A zero displacement function forces the direct 2D sum, which must agree with the per-axis one."""
    kwargs = {
        "strain": (0.004, 0.01),
        "translation": (1.3, -0.7),
        "axial": 2,
        "defocus": 300,
        "illumination": (0.2, 0.3),
        "pupil_distance": 5000,
    }
    fast = pyspeckle.create_deformed_speckle((48, 64), 4, 3, rng=3, **kwargs)
    slow = pyspeckle.create_deformed_speckle(
        (48, 64), 4, 3, rng=3, displacement=lambda k, y, x: (0 * y, 0 * x), **kwargs
    )
    assert np.allclose(fast, slow, atol=1e-10)


CENTRE = (128 - 1) / 2
POINTS = [(36, 36), (36, 92), (92, 36), (92, 92)]


def _collimated(sy, sx):
    return lambda p: (sy, sx, np.sqrt(1 - sy**2 - sx**2))


def _point(source):
    def toward(p):
        v = np.array([source[0] - p[0], source[1] - p[1], source[2]])
        return v / np.linalg.norm(v)

    return toward


@pytest.mark.parametrize(
    "kwargs, displacement, toward",
    [
        (
            {"tilt": (0.0015, -0.001), "defocus": 2000},
            lambda p: (0, 0, 0.0015 * p[0] - 0.001 * p[1]),
            _collimated(0, 0),
        ),
        (
            {"rotation": 0.01, "illumination": (0.5, 0.5), "defocus": -800},
            lambda p: (
                np.sin(0.01) * p[1] + (np.cos(0.01) - 1) * p[0],
                (np.cos(0.01) - 1) * p[1] - np.sin(0.01) * p[0],
                0,
            ),
            _collimated(0.5, 0.5),
        ),
        (
            {"strain": [[0, 0.01], [0.01, 0]], "illumination": (0, 0.5), "defocus": 600},
            lambda p: (0.01 * p[1], 0.01 * p[0], 0),
            _collimated(0, 0.5),
        ),
        (
            {"translation": (2.0, 3.0), "axial": 1.0, "source": (-1500, 1000, 3000), "defocus": 1500},
            lambda p: (2.0, 3.0, 1.0),
            _point((-1500, 1000, 3000)),
        ),
        (
            {
                "translation": (2.0, 3.0),
                "axial": 1.0,
                "source": (-1500, 1000, 3000),
                "exact_source": True,
                "defocus": 1500,
            },
            lambda p: (2.0, 3.0, 1.0),
            _point((-1500, 1000, 3000)),
        ),
    ],
    ids=["tilt", "rotation", "shear", "point-source", "exact-source"],
)
def test_create_deformed_speckle_moves_as_yamaguchi_eq_45(kwargs, displacement, toward):
    """Measured speckle motion matches u = a + defocus * grad[(l_s + z) . a] across the frame."""
    cube = pyspeckle.create_deformed_speckle((128, 128), 4, 2, rng=1, **kwargs)
    for y0, x0 in POINTS:
        r = np.array([y0 - CENTRE, x0 - CENTRE])
        expected = _yamaguchi_shift(r, kwargs["defocus"], displacement, toward)
        assert np.abs(expected).max() > 0.5  # every case moves something
        found = _shift_2d(cube[..., 0], cube[..., 1], y0, x0)
        assert np.all(np.abs(found - expected) < 0.5)


def test_create_deformed_speckle_displacement_may_include_out_of_plane_motion():
    """A displacement function that returns the a_z of a tilt reproduces `tilt` itself."""
    sy, sx = 0.002, -0.003
    args = {"shape": (32, 32), "pix_per_speckle": 4, "frames": 3, "defocus": 300, "rng": 0}
    tilted = pyspeckle.create_deformed_speckle(tilt=(sy, sx), **args)
    moved = pyspeckle.create_deformed_speckle(
        displacement=lambda k, y, x: (0 * y, 0 * x, k * (sy * y + sx * x)), **args
    )
    assert not np.allclose(tilted[..., 0], tilted[..., 2], atol=1e-3)
    assert np.allclose(tilted, moved, atol=1e-10)


def test_phasor_rows_of_a_single_frequency():
    """One frequency has no spacing to step by, and still gives its row of phasors."""
    x = np.array([0.0, 1.0, 2.5])
    rows = pyspeckle.core._phasor_rows(np.array([0.2]), x)  # pylint: disable=protected-access
    assert np.allclose(rows, [np.exp(-2j * np.pi * 0.2 * x)])


def test_create_deformed_speckle_follows_an_arbitrary_displacement_field():
    """In focus the speckle follows any smooth in-plane field, here a shear wave along y."""
    n = 128

    def wave(k, y, x):
        return 0 * y, 3 * k * np.sin(2 * np.pi * y / n) + 0 * x

    cube = pyspeckle.create_deformed_speckle((n, n), 4, 2, displacement=wave, rng=2)
    centre = (n - 1) / 2
    for y0 in (32, 64, 96):
        found = _shift_2d(cube[..., 0], cube[..., 1], y0, 64, half=12)
        assert found == pytest.approx([0, 3 * np.sin(2 * np.pi * (y0 - centre) / n)], abs=0.5)


@pytest.mark.parametrize("magnification", [2, -2, 0.5])
def test_create_deformed_speckle_magnification_scales_and_inverts(magnification):
    """A translation of t object pixels moves the image by magnification * t pixels."""
    cube = pyspeckle.create_deformed_speckle((128, 128), 4, 2, translation=(2, 4), magnification=magnification, rng=4)
    found = _shift_2d(cube[..., 0], cube[..., 1], 64, 64)
    assert found == pytest.approx([2 * magnification, 4 * magnification], abs=0.3)


def test_create_deformed_speckle_axial_motion_magnifies_without_telecentricity():
    """With the pupil a distance L0 away, moving the target a_z toward it moves speckle by a_z r / L0.

    Yamaguchi's eq. (40) has 2 a_z r / L0.  Expanding the path to the pupil
    exactly, the only term coupling a_z to position is the change of
    magnification 1 + a_z / L0, which is also what the chief ray gives.
    """
    n, distance, axial = 256, 1000, 8.0
    centre = (n - 1) / 2
    cube = pyspeckle.create_deformed_speckle((n, n), 4, 2, axial=axial, pupil_distance=distance, rng=5)
    for y0, x0 in [(40, 40), (40, 215), (215, 40), (215, 215)]:
        r = np.array([y0 - centre, x0 - centre])
        found = _shift_2d(cube[..., 0], cube[..., 1], y0, x0, half=24)
        assert found == pytest.approx(axial * r / distance, abs=0.25)  # 0.7 pixels expected


def test_brute_force_optics_confirms_axial_magnification_factor():
    """Exact propagation through a real lens also gives a_z r / L0, not Yamaguchi's 2 a_z r / L0.

    This shares nothing with create_deformed_speckle.  A 1D diffuser at L0 is
    imaged at unit magnification by a thin lens whose aperture is the stop,
    so the entrance pupil is at L0 as in Yamaguchi's figure 4.  The field is
    carried by exact angular-spectrum propagation, the diffuser moves a_z
    toward the lens, and the camera stays put.  It backs the factor used in
    test_create_deformed_speckle_axial_motion_magnifies_without_telecentricity.
    """
    lam, dx, n = 1.0, 0.5, 2**14  # lengths in wavelengths
    x = (np.arange(n) - n / 2) * dx
    fx = np.fft.fftfreq(n, dx)
    distance, focal = 4000.0, 2000.0  # object at 2f: magnification -1
    camera = 1 / (1 / focal - 1 / distance)
    stop = np.abs(x) <= 0.1 * distance  # numerical aperture 0.1
    kz = 2 * np.pi * np.sqrt(np.maximum(1 / lam**2 - fx**2, 0)) * (np.abs(fx) < 1 / lam)

    def propagate(u, z):
        return np.fft.ifft(np.fft.fft(u) * np.exp(1j * kz * z) * (np.abs(fx) < 1 / lam))

    def image(u, axial):
        at_lens = propagate(u, distance - axial) * stop * np.exp(-1j * np.pi * x**2 / (lam * focal))
        return np.abs(propagate(at_lens, camera)) ** 2

    def lag(a, b, i0, half=60, search=30):
        ref = a[i0 - half : i0 + half]
        r = np.array([np.corrcoef(ref, b[i0 - half + d : i0 + half + d])[0, 1] for d in range(-search, search + 1)])
        i = int(np.argmax(r))
        y = r[i - 1 : i + 2]
        return (i - search + 0.5 * (y[0] - y[2]) / (y[0] - 2 * y[1] + y[2])) * dx

    rng = np.random.default_rng(0)
    axial = 20.0  # a fifth of the depth of focus, lam / na**2
    found, single = [], []
    for _ in range(6):
        # a diffuser of half-width 400 scattering into angles below 0.3, so nothing wraps
        u = rng.normal(size=n) + 1j * rng.normal(size=n)
        u = np.fft.ifft(np.fft.fft(u) * (np.abs(fx) < 0.3)) * (np.abs(x) < 400)
        before, after = image(u, 0), image(u, axial)
        for r in (-250, -150, 150, 250):  # the image of object point r is at -r
            found.append(lag(before, after, int(round(-r / dx + n / 2))))
            single.append(-axial * r / distance)  # -r (1 + a_z / L0) - (-r)
    found, single = np.array(found), np.array(single)
    factor = np.sum(found * single) / np.sum(single**2)
    assert factor == pytest.approx(1, abs=0.15)  # 1.04 measured; eq. (40) would give 2


@pytest.mark.parametrize("shape", [4096, (128, 128)])
def test_create_deformed_speckle_is_fully_developed(shape):
    """Gaussian surface cells give unit contrast; unit phasors would not in 1D."""
    cube = pyspeckle.create_deformed_speckle(shape, 4, 2, strain=0.01)
    frame = cube[..., 1]
    assert abs(np.std(frame) / np.mean(frame) - 1) < 0.08


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shape": (16, 16, 16)},  # no volumes
        {"pix_per_speckle": 1.5},
        {"pix_per_speckle": np.nan},
        {"frames": 0},
        {"frames": 2.5},
        {"strain": (0.01, 0.01, 0.01)},
        {"strain": 0.2, "frames": 4},  # 0.6 accumulated
        {"strain": np.nan},
        {"frames": np.nan},
        {"na": 0},
        {"na": 1},
        {"defocus": np.inf},
        {"illumination": (0.8, 0.8)},  # not a direction
        {"illumination": (0.1, 0.1, 0.1)},
        {"strain": [[0, 0.01], [0.02, 0]]},  # not symmetric
        {"strain": np.zeros((3, 3))},
        {"translation": (1, 2, 3)},
        {"tilt": np.nan},
        {"axial": np.nan},
        {"rotation": 0.01, "shape": 64},  # no rotation in 1D
        {"magnification": 0},
        {"magnification": 2},  # 2 / 2 = 1 object pixel per speckle
        {"pupil_distance": 0},
        {"source": (0, 0)},  # needs a height after the two in-plane coordinates
        {"source": (0, 0, -100)},  # below the surface
        {"source": (0, 0, 100), "illumination": 0.2},
        {"displacement": 3},
        {"displacement": lambda k, y, x: (0 * y,)},  # one component for two axes
    ],
)
def test_create_deformed_speckle_invalid_args(kwargs):
    """Volumes, coarse sampling, bad frame counts, large strains, bad deformations, and bad optics raise."""
    args = {"shape": (32, 32), "pix_per_speckle": 2, "frames": 3, "strain": 0.01}
    args.update(kwargs)
    with pytest.raises(ValueError):
        pyspeckle.create_deformed_speckle(**args)
