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
        {"shape": 1},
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
        {"frames": 0},
        {"frames": 999},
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
        {"dz": 0},
        {"dz": -1},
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


def test_local_contrast_accepts_boolean_kernel():
    """A boolean disc is a valid window."""
    speckle = pyspeckle.create_exponential((64, 64), 2)
    C, _ = pyspeckle.local_contrast(speckle, np.ones((5, 5), dtype=bool))
    assert C.shape == (60, 60)


def test_local_contrast_of_zero_region_is_nan_without_warning():
    """A zero-mean window has no contrast; it gives NaN and no RuntimeWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        C, K = pyspeckle.local_contrast(np.zeros((10, 10)), np.ones((3, 3)))
    assert np.all(np.isnan(C))
    assert np.isnan(K)
