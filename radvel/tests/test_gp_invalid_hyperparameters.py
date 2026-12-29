import numpy as np
import pytest

import radvel


def _posterior(amp):
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 100, 40))
    params = radvel.Parameters(1, basis='per tc secosw sesinw k')
    values = dict(per1=20., tc1=3., secosw1=0., sesinw1=0., k1=10., gamma=0., jit=0.5,
                  gp_per=9., gp_perlength=0.5, gp_explength=15., gp_amp=amp)
    for name, value in values.items():
        params[name] = radvel.Parameter(value=value, vary=name in ('k1', 'gp_amp'))
    model = radvel.RVModel(params)
    like = radvel.likelihood.GPLikelihood(model, t, model(t) + rng.normal(size=40), np.ones(40))
    return radvel.posterior.Posterior(like)


@pytest.mark.filterwarnings("ignore:Non-positive definite kernel")
def test_invalid_hyperparameter_has_zero_likelihood():
    assert _posterior(-1.).logprob() == -np.inf


@pytest.mark.filterwarnings("ignore:Non-positive definite kernel")
def test_fit_steps_over_invalid_hyperparameters():
    post = radvel.fitting.maxlike_fitting(_posterior(0.5), verbose=False)
    assert np.isfinite(post.logprob())
    assert post.params['gp_amp'].value >= 0


def test_gp_logprob_raises_for_wrong_length_velocity_array():
    post = _posterior(1.0)
    post.likelihood.y = post.likelihood.y[:-1]
    with pytest.raises(ValueError):
        post.likelihood.logprob()
