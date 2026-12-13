"""
Verify the numerics against references that do not come from pyspeckle.

Each test names the source of its reference.  "D&K" is Duncan & Kirkpatrick,
Proc. SPIE 6855 (2008), docs/Algorithms_simulation.pdf.  "Moment theorem" is
the complex Gaussian moment theorem behind D&K eq. (9): irradiance covariance
is the squared magnitude of the field covariance, which by van Cittert-Zernike
is the Fourier transform of the aperture.

These tests run only locally.  The whole file is skipped on CI, where GitHub
sets the `CI` variable.  Only the convergence-order test needs `physverify`.
"""

# pylint: disable=protected-access

import os

import numpy as np
import pytest
import scipy.special

import pyspeckle

pytestmark = pytest.mark.skipif(bool(os.environ.get("CI")), reason="verification tests run only locally")


def _disc_overlap(a):
    """Overlap of two unit-diameter discs a apart, over the disc area, by integrating the chord."""
    x = np.linspace(a / 2, 0.5, 20001)
    chord = 2 * np.sqrt(np.maximum(0.25 - x**2, 0))
    return 2 * np.sum((chord[1:] + chord[:-1]) / 2) * (x[1] - x[0]) / (np.pi / 4)


def _mean_covariance(patterns):
    """Average circular covariance of patterns, each divided by its own mean."""
    total = 0
    for y in patterns:
        y = y / y.mean() - 1
        total = total + np.fft.ifftn(abs(np.fft.fftn(y)) ** 2).real / y.size
    return total / len(patterns)


class _Impulse(np.random.RandomState):  # pylint: disable=too-few-public-methods
    """Random source whose 'white noise' is one impulse, exposing a filter's response."""

    def normal(self, loc=0.0, scale=1.0, size=None):  # pylint: disable=unused-argument
        """Return an impulse at the origin."""
        out = np.zeros(size)
        out.flat[0] = 1
        return out


# ---------------------------------------------------------------- quadrature


def test_copula_quadrature_matches_mehler_series():
    """
    The Gauss-Hermite table equals an independent series for the same expectation.

    Mehler: if E[h_m(Z1) h_n(Z2)] = r**n delta_mn for orthonormal Hermite
    polynomials h_n, then E[g(Z1) conj(g(Z2))] = sum |c_n|**2 r**n, where
    c_n = E[g h_n].  Here g = exp(2 pi i Phi(Z)), the phasor of D&K eq. (9).
    """
    z = np.linspace(-12, 12, 12001)
    weight = np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi) * (z[1] - z[0])
    g = np.exp(2j * np.pi * scipy.special.ndtr(z))
    r, rho = pyspeckle.core._copula_table()

    before, h = np.zeros_like(z), np.ones_like(z)
    series = np.zeros_like(r)
    for n in range(200):
        series += abs(np.sum(weight * g * h)) ** 2 * r**n
        before, h = h, (z * h - np.sqrt(n) * before) / np.sqrt(n + 1)
    assert np.max(np.abs(series**2 - rho)) < 1e-8  # 3e-10 measured


# ------------------------------------------------------- order of convergence


@pytest.mark.parametrize("direction, order", [((0.6, 0.8), 2), ((0.0, 1.0), 3)], ids=["oblique", "normal"])
def test_point_source_expansion_converges_at_taylor_order(direction, order):
    """
    The second-order source path approaches the exact spherical wave at the Taylor rate.

    With R the source distance and s its direction, |r - R s| expands to
    R - s.r + (r**2 - (s.r)**2)/(2R) + (s.r)(r**2 - (s.r)**2)/(2R**2) - ...
    The first dropped term is O(1/R**2), or -r**4/(8R**3) at normal incidence.
    """
    physverify = pytest.importorskip("physverify")
    distances = np.array([1000, 2000, 4000, 8000, 16000])
    errors = []
    for distance in distances:
        kwargs = {"source": tuple(distance * d for d in direction), "na": 0.5, "rng": 1}
        expanded = pyspeckle.create_deformed_speckle(64, 4, 1, **kwargs)
        exact = pyspeckle.create_deformed_speckle(64, 4, 1, exact_source=True, **kwargs)
        errors.append(np.max(np.abs(expanded - exact)))
    result = physverify.check_order(1 / distances, errors, expected=order, tol=0.3)
    assert result.status == "PASS", result.message


# -------------------------------------------------------------- exact results


def test_nudft_matches_direct_sum():
    """The chunked phasor products equal the defining sum, evaluated term by term."""
    rng = np.random.default_rng(0)
    c = rng.normal(size=300) + 1j * rng.normal(size=300)
    y, x = rng.uniform(-200, 200, (2, 300))
    fy, fx = np.arange(-60, 61) / 500, np.arange(-40, 41) / 400
    direct = np.array([[np.sum(c * np.exp(-2j * np.pi * (p * y + q * x))) for q in fx] for p in fy])
    # 121 * 7 elements puts 7 points in each chunk
    found = pyspeckle.core._nudft2(c, y, x, fy, fx, elements=121 * 7)
    assert np.max(np.abs(found - direct)) < 1e-11 * np.sum(np.abs(c))


def test_subpixel_translation_is_exact():
    """
    A fractional shift equals band-limited interpolation of the first frame.

    Fourier shift theorem, D&K section 2.2.  One pixel per speckle makes the
    frame a whole period, and alpha = 0.4 narrows the aperture along y so that
    the irradiance, whose band is twice the field's, stays below Nyquist there.
    """
    n, step = 64, 0.37
    cube = pyspeckle.create_translating_speckle((n, n), 1, (step, 0), 4, alpha=0.4, rng=0)
    f = np.fft.fftfreq(n)[:, np.newaxis]
    for k in range(4):
        moved = np.fft.ifft2(np.fft.fft2(cube[..., 0]) * np.exp(-2j * np.pi * f * k * step)).real
        assert np.allclose(cube[..., k], moved, atol=1e-12)


def test_deformed_speckle_translates_rigidly():
    """
    A whole-cell translation, in focus or out, moves the image without changing it.

    A telecentric system under collimated light is shift invariant, so the
    irradiance obeys I(q, a) = I(q - a, 0) exactly.
    """
    kwargs = {"translation": (2, -3), "illumination": (0.2, 0.4), "defocus": 500, "rng": 0}
    cube = pyspeckle.create_deformed_speckle((48, 48), 4, 2, **kwargs)
    assert np.allclose(cube[2:, :-3, 1], cube[:-2, 3:, 0], atol=1e-10)


def test_deformed_speckle_quarter_turn_is_exact():
    """Turning the target +x toward +y by 90 degrees turns the image clockwise, by symmetry."""
    cube = pyspeckle.create_deformed_speckle((24, 24), 4, 2, rotation=np.pi / 2, rng=0)
    assert np.allclose(cube[..., 1], np.rot90(cube[..., 0], -1), atol=1e-10)


def test_local_contrast_matches_direct_windows():
    """Every window equals numpy's sample standard deviation (ddof=1) over its mean."""
    x = np.random.default_rng(0).exponential(size=(12, 15))
    disc = np.hypot(*np.ogrid[-2:3, -2:3]) <= 2
    found, _ = pyspeckle.local_contrast(x, disc)
    windows = [[x[i : i + 5, j : j + 5][disc] for j in range(11)] for i in range(8)]
    direct = [[w.std(ddof=1) / w.mean() for w in row] for row in windows]
    assert np.allclose(found, direct, rtol=1e-10)


def test_oct_attenuation_is_exact():
    """
    Absorption multiplies each row by exp(-mu_eff z).

    Diffusion theory: mu_eff = sqrt(3 mua (mua + musp)).  The same seed with
    mua = 0 gives the unattenuated image, so no statistics are involved.
    """
    mua, musp, dz = 1.5, 12, 0.004
    image, _, _ = pyspeckle.create_oct_speckle((40, 40), 2, mua=mua, musp=musp, dz=dz, rng=0)
    clear, _, _ = pyspeckle.create_oct_speckle((40, 40), 2, mua=0, musp=musp, dz=dz, rng=0)
    expected = np.exp(-np.sqrt(3 * mua * (mua + musp)) * dz * np.arange(40))
    assert np.allclose(image / clear, expected[:, np.newaxis], rtol=1e-12)


def test_boiling_theory_is_squared_disc_overlap():
    """The returned theory is the squared overlap of two discs (D&K Fig. 8), found by quadrature."""
    _, _, theory = pyspeckle.create_boiling_speckle((32, 32), 2, rng=0)
    expected = [_disc_overlap(n / 32) ** 2 for n in range(33)]
    assert np.allclose(theory, expected, atol=1e-5)


# --------------------------------------------------------------- conservation


def test_energy_is_conserved_between_frames():
    """
    Total irradiance over a whole period is the same in every frame.

    Parseval: sum |FFT(field)|**2 = size * sum |field|**2, and both motions
    change only the phase of the field.  One pixel per speckle keeps the crop
    from discarding any of the period.
    """
    moving = pyspeckle.create_translating_speckle((64, 64), 1, (0.3, 1.7), 6, polarization=0.4, rng=0)
    changing, _ = pyspeckle.create_decorrelating_speckle((64, 64), 1, [1, 0.8, 0.3, 0], rng=0)
    for cube in (moving, changing):
        energy = cube.sum(axis=(0, 1))
        assert np.allclose(energy, energy[0], rtol=1e-12)


# ------------------------------------------------------- ensemble statistics


@pytest.mark.parametrize("p", [0, 0.3, 0.7, 1])
def test_irradiance_follows_the_partially_polarized_pdf(p):
    """
    The whole distribution, not only the contrast, matches D&K eq. (2).

    That density is the sum of independent exponentials with means (1 +- p)/2.
    Integrated, with unit mean, its cumulative distribution is
    1 - [(1+p) exp(-2i/(1+p)) - (1-p) exp(-2i/(1-p))] / (2p); the limits are
    1 - exp(-i) at p = 1 and the gamma-2 law 1 - (1 + 2i) exp(-2i) at p = 0.
    """
    # a filled aperture at one pixel per speckle makes the pixels nearly independent
    y = pyspeckle.create_exponential((256, 256), 1, aperture="rectangle", polarization=p, rng=0).ravel()
    i = np.sort(y / y.mean())
    if p == 0:
        cdf = 1 - (1 + 2 * i) * np.exp(-2 * i)
    elif p == 1:
        cdf = 1 - np.exp(-i)
    else:
        cdf = 1 - ((1 + p) * np.exp(-2 * i / (1 + p)) - (1 - p) * np.exp(-2 * i / (1 - p))) / (2 * p)
    # the 0.1% Kolmogorov-Smirnov point is 1.95/sqrt(N) = 0.0076
    assert np.max(np.abs(cdf - (np.arange(i.size) + 0.5) / i.size)) < 0.0076


def test_tapered_aperture_covariance():
    """
    An arbitrary real pupil A gives irradiance covariance |FT(A**2)|**2 / (sum A**2)**2.

    Moment theorem, less the sum A**4 that remains because a finite number of
    unit phasors is not quite Gaussian: E|a|**4 = 1 rather than 2.
    """
    n = 256
    pupil = np.zeros(n)
    pupil[20:60] = np.hanning(40)
    pupil[90:110] = 0.5
    patterns = [pyspeckle.create_from_aperture(pupil, n, rng=seed) for seed in range(4000)]
    expected = (abs(np.fft.fft(pupil**2)) ** 2 - np.sum(pupil**4)) / np.sum(pupil**2) ** 2
    assert np.max(np.abs(_mean_covariance(patterns) - expected)) < 0.02


@pytest.mark.parametrize("alpha", [0.5, 1, 2])
def test_speckle_size_is_the_airy_pattern(alpha):
    """
    Covariance of circular and elliptical apertures is [2 J1(v)/v]**2.

    Moment theorem with the transform of a uniform disc, v = pi D q / L.  D&K
    section 2.1 put L/D at `pix_per_speckle` for the smallest speckle, and an
    aperture stretched one way gives speckle stretched the other, so the x and
    y sizes are in the ratio alpha.
    """
    pps, lags = 4, np.arange(1, 13)
    size_x, size_y = pps * max(alpha, 1), pps * max(1 / alpha, 1)
    along_x, along_y = [], []
    for seed in range(40):
        y = pyspeckle.create_exponential((128, 128), pps, alpha=alpha, rng=seed)
        y = y / y.mean() - 1
        along_x.append([np.mean(y[:, :-q] * y[:, q:]) for q in lags])
        along_y.append([np.mean(y[:-q, :] * y[q:, :]) for q in lags])
    for found, size in ((along_x, size_x), (along_y, size_y)):
        v = np.pi * lags / size
        assert np.max(np.abs(np.mean(found, axis=0) - (2 * scipy.special.jv(1, v) / v) ** 2)) < 0.04


def test_speckle_size_in_three_dimensions():
    """
    An ellipsoid gives covariance [3 (sin v - v cos v) / v**3]**2 on each axis.

    Moment theorem with the transform of a uniform ball.  alpha = 2 and
    beta = 1.5 make the speckle along x 2 times that along y and 1.5 times
    that along z, with axes in y, x, z order.
    """
    lags = np.arange(1, 9)
    found = np.zeros((3, lags.size))
    for seed in range(12):
        y = pyspeckle.create_exponential((40, 40, 40), 2, alpha=2, beta=1.5, rng=seed)
        y = y / y.mean() - 1
        for axis in range(3):
            w = np.moveaxis(y, axis, 0)
            found[axis] += [np.mean(w[:-q] * w[q:]) / 12 for q in lags]
    for measured, size in zip(found, (2, 4, 4 / 1.5)):
        v = np.pi * lags / size
        assert np.max(np.abs(measured - (3 * (np.sin(v) - v * np.cos(v)) / v**3) ** 2)) < 0.04


def test_boiling_correlation_approaches_the_disc_overlap():
    """The ensemble correlation converges on the squared disc overlap as the pupil is refined."""
    worst = []
    for n, seeds in ((32, 30), (128, 10)):
        measured = np.mean([pyspeckle.create_boiling_speckle((n, n), 2, rng=s)[1] for s in range(seeds)], axis=0)
        expected = np.array([_disc_overlap(k / n) ** 2 for k in range(n + 1)])
        worst.append(np.max(np.abs(measured - expected)))
    # the softened pupil edge is a fixed two pixels wide, so its effect falls with n
    assert worst[1] < 0.035  # 0.019 measured
    assert worst[1] < worst[0]  # 0.056 measured


@pytest.mark.parametrize("illumination", [0, 0.6])
@pytest.mark.parametrize("fraction", [0.1, 0.25, 0.5])
def test_tilt_decorrelates_as_the_pupil_overlap(illumination, fraction):
    """
    Tilting an in-focus target decorrelates the speckle by the squared pupil overlap.

    A slope w adds the path (l_sz + 1) w x (Yamaguchi's m . a with m = l_s + l),
    which turns the scattered field through sines (1 + l_sz) w and so slides it
    across a pupil 2 na wide.  The moment theorem squares the common area.
    """
    na = 0.1
    tilt = fraction * 2 * na / (1 + np.sqrt(1 - illumination**2))
    found = []
    for seed in range(12):
        cube = pyspeckle.create_deformed_speckle((96, 96), 4, 2, tilt=tilt, illumination=illumination, na=na, rng=seed)
        found.append(np.corrcoef(cube[..., 0].ravel(), cube[..., 1].ravel())[0, 1])
    assert np.mean(found) == pytest.approx(_disc_overlap(fraction) ** 2, abs=0.04)


# ---------------------------------------------------------- correlated noise


@pytest.mark.parametrize("correlation, power", [("gaussian", 2), ("exponential", 1)])
@pytest.mark.parametrize("shape", [2048, (128, 160), (48, 48, 64)])
def test_correlated_noise_filter_has_the_stated_autocorrelation(shape, correlation, power):
    """
    White noise leaves the filter with autocorrelation exp(-(r/cl)**power).

    Wiener-Khinchin: the response to an impulse has the filter's power
    spectrum, so no averaging is needed.  Removing the mean of the field takes
    the mean m of the wanted function from it, which leaves (A - m) / (1 - m).
    The lag r wraps, and cl is 1/20 of the shortest side.
    """
    cl = np.min(shape) / 20
    field = pyspeckle.create_correlated(shape, 0, 1, cl, correlation, rng=_Impulse(0))
    found = np.fft.ifftn(abs(np.fft.fftn(field)) ** 2).real
    found /= found.flat[0]
    lags = np.meshgrid(*[np.minimum(np.arange(n), n - np.arange(n)) for n in field.shape], indexing="ij")
    wanted = np.exp(-((np.sqrt(sum(g**2 for g in lags)) / cl) ** power))
    assert np.allclose(found, (wanted - wanted.mean()) / (1 - wanted.mean()), atol=1e-12)
