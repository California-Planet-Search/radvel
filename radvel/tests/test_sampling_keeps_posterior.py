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


def test_mcmc_leaves_posterior_at_map():
    post = _posterior()
    radvel.fitting.maxlike_fitting(post, verbose=False)
    logprob, values = post.logprob(), post.vector.vector[:, 0].copy()
    radvel.mcmc(post, nrun=50, nwalkers=10, ensembles=2, serial=True, headless=True)
    np.testing.assert_array_equal(post.vector.vector[:, 0], values)
    assert post.logprob() == logprob
    repr(post)
    assert post.params['k1'].value == values[post.vector.indices['k1']]


def test_nested_sampling_leaves_posterior_unchanged():
    post = _posterior()
    post.priors = [radvel.prior.HardBounds(name, low, high) for name, low, high in
                   [('k1', 5., 15.), ('gamma', -2., 2.), ('jit', 0., 3.)]]
    values = post.vector.vector[:, 0].copy()
    radvel.nested_sampling.run(post, run_kwargs=dict(max_iters=20, max_num_improvement_loops=0))
    np.testing.assert_array_equal(post.vector.vector[:, 0], values)


def test_nested_sampling_restores_posterior_on_error(monkeypatch):
    post = _posterior()
    post.priors = [radvel.prior.HardBounds(name, low, high) for name, low, high in
                   [('k1', 5., 15.), ('gamma', -2., 2.), ('jit', 0., 3.)]]
    values = post.vector.vector[:, 0].copy()

    def failing_backend(p, **kwargs):
        p.logprob_array(np.array([12.0, 1.0, 2.0]))
        raise KeyboardInterrupt("interrupted")

    monkeypatch.setattr(radvel.nested_sampling, "_run_ultranest", failing_backend)
    with pytest.raises(KeyboardInterrupt):
        radvel.nested_sampling.run(post, sampler="ultranest")
    np.testing.assert_array_equal(post.vector.vector[:, 0], values)
    assert post.params['k1'].value == values[post.vector.indices['k1']]
