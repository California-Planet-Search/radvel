import copy

import numpy as np
import pytest

import radvel


def _posterior(seed=0):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 100, 50))
    params = radvel.Parameters(1, basis='per tc secosw sesinw k')
    values = dict(per1=20., tc1=3., secosw1=0.1, sesinw1=0.2, k1=10., dvdt=0., curv=0.)
    for name, value in values.items():
        params[name] = radvel.Parameter(value=value, vary=name in ('k1',))
    params['gamma'] = radvel.Parameter(value=0.)
    params['jit'] = radvel.Parameter(value=1.)
    model = radvel.RVModel(params)
    vel = model(t) + rng.normal(size=t.size)
    like = radvel.likelihood.RVLikelihood(model, t, vel, np.ones(t.size))
    return radvel.posterior.Posterior(like)


@pytest.mark.parametrize("comparison, prior", [
    ('nplanets', radvel.prior.HardBounds('k1', 0., 100.)),
    ('nplanets', radvel.prior.Jeffreys('k1', 0.01, 100.)),
    ('nplanets', radvel.prior.UserDefinedPrior(['k1'], lambda x: 0. if x[0] > 0 else -np.inf, 'K>0')),
    ('jit', radvel.prior.Jeffreys('jit', 0.01, 100.)),
])
def test_null_model_is_refit_despite_prior(comparison, prior):
    """A prior that excludes the null value must not keep the null model from being fit."""
    post = _posterior()
    radvel.fitting.maxlike_fitting(post, verbose=False)
    bounded = copy.deepcopy(post)
    bounded.priors = [prior]

    expected = radvel.fitting.model_comp(post, params=[comparison], mc_list=[])[0]
    result = radvel.fitting.model_comp(bounded, params=[comparison], mc_list=[])[0]
    assert np.isfinite(result[r'$\ln{\mathcal{L}}$'][0])
    assert result['BIC'][0] == pytest.approx(expected['BIC'][0], abs=0.05)
    assert bounded.priors == [prior]
