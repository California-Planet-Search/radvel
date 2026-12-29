import numpy as np
import pytest

import radvel


def _likelihood(names, suffix='_h', linear=False, gamma=0., preset=False):
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 100, 40))
    vectors = {name: rng.normal(size=40) for name in names}
    slopes = {'c1_' + name + suffix: i + 1. for i, name in enumerate(names)}
    params = radvel.Parameters(1, basis='per tc secosw sesinw k')
    values = dict(per1=20., tc1=3., secosw1=0., sesinw1=0., k1=10.)
    if preset:
        values.update(slopes)
    for name, value in values.items():
        params[name] = radvel.Parameter(value=value)
    params['gamma' + suffix] = radvel.Parameter(value=gamma, vary=not linear, linear=linear)
    params['jit' + suffix] = radvel.Parameter(value=0.)
    model = radvel.RVModel(params)
    noise = rng.normal(size=40)
    trend = sum((i + 1.) * (vectors[name] - vectors[name].mean()) for i, name in enumerate(names))
    like = radvel.likelihood.RVLikelihood(
        model, t, model(t) + trend + noise, np.linspace(0.5, 3, 40), suffix=suffix,
        decorr_vars=names, decorr_vectors=vectors)
    if not preset:
        for name, slope in slopes.items():
            like.vector.vector[like.vector.indices[name]][0] = slope
    return like, noise


@pytest.mark.parametrize("preset", [False, True])
@pytest.mark.parametrize("names", [['airmass'], ['s', 'bis'], ['h', 'fwhm'], ['s_index', 'bis_span']])
def test_decorrelation_uses_own_vector(names, preset):
    like, noise = _likelihood(names, preset=preset)
    np.testing.assert_allclose(like.residuals(), noise, atol=1e-12)


def test_linear_gamma_with_decorrelation():
    gammas = np.linspace(-10, 10, 4001)
    lnl = np.array([_likelihood(['bis'], gamma=gamma)[0].logprob() for gamma in gammas])
    expected = np.log(np.sum(np.exp(lnl)) * (gammas[1] - gammas[0]))
    assert _likelihood(['bis'], linear=True)[0].logprob() == pytest.approx(expected, abs=1e-6)
