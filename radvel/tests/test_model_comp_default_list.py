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


def test_model_comp_calls_are_independent():
    post = _posterior()
    assert len(radvel.fitting.model_comp(post)) == 1
    assert len(radvel.fitting.model_comp(post)) == 1
