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


def test_trend_model_comp_drops_prior_and_keeps_initial_slope():
    """Trend model_comp must keep the initial slope for the with-trend model
    and drop priors on dvdt when fixing dvdt=0 for the no-trend model."""
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 100, 50))
    params = radvel.Parameters(1, basis='per tc secosw sesinw k')
    values = dict(per1=20., tc1=3., secosw1=0.0, sesinw1=0.0, k1=10., dvdt=0.1, curv=0.)
    for name, value in values.items():
        params[name] = radvel.Parameter(value=value, vary=name in ('k1', 'dvdt'))
    params['gamma'] = radvel.Parameter(value=0., vary=True)
    params['jit'] = radvel.Parameter(value=1., vary=False)
    model = radvel.RVModel(params)
    vel = model(t) + rng.normal(size=t.size)
    like = radvel.likelihood.RVLikelihood(model, t, vel, np.ones(t.size))
    post = radvel.posterior.Posterior(like)
    post.priors = [radvel.prior.HardBounds('dvdt', 0., 1.)]
    radvel.fitting.maxlike_fitting(post, verbose=False)

    # Refit both models by hand
    with_trend_ref = copy.deepcopy(post)
    radvel.fitting.maxlike_fitting(with_trend_ref, verbose=False)

    no_trend_ref = copy.deepcopy(post)
    no_trend_ref.priors = []
    no_trend_ref.vector.vector[no_trend_ref.vector.indices['dvdt']][0] = 0.
    no_trend_ref.vector.vector[no_trend_ref.vector.indices['dvdt']][1] = 0
    no_trend_ref.list_vary_params()
    no_trend_ref.likelihood.list_vary_params()
    radvel.fitting.maxlike_fitting(no_trend_ref, verbose=False)

    mc = radvel.fitting.model_comp(post, params=['trend'], mc_list=[])
    assert len(mc) == 2
    with_trend, no_trend = mc

    assert with_trend['BIC'][0] == pytest.approx(round(with_trend_ref.likelihood.bic(), 2), abs=0.05)
    assert no_trend['BIC'][0] == pytest.approx(round(no_trend_ref.likelihood.bic(), 2), abs=0.05)
    assert with_trend['BIC'][0] < no_trend['BIC'][0] - 50.0
    assert len(post.priors) == 1


def test_gp_model_comp_drops_user_defined_prior():
    """GP model_comp must drop UserDefinedPrior referencing GP hyperparameters
    on the no-GP null model."""
    rng = np.random.default_rng(2)
    t = np.linspace(0, 30, 25)
    vel = 5.0 * np.sin(2.0 * np.pi * t / 10.0) + 4.0 * np.cos(2.0 * np.pi * t / 35.0) + rng.normal(0.0, 0.5, t.size)
    err = np.full(t.size, 0.5)

    params = radvel.Parameters(1, basis='per tc secosw sesinw k')
    for name, value, vary in [
        ('per1', 10.0, False), ('tc1', 0.0, False),
        ('secosw1', 0.0, False), ('sesinw1', 0.0, False),
        ('k1', 5.0, True), ('dvdt', 0.0, False), ('curv', 0.0, False),
        ('gamma', 0.0, True), ('jit', 0.5, False),
        ('gp_amp', 4.0, True), ('gp_length', 10.0, True),
    ]:
        params[name] = radvel.Parameter(value=value, vary=vary)

    mod = radvel.RVModel(params)
    like = radvel.likelihood.GPLikelihood(
        mod, t, vel, err, hnames=['gp_amp', 'gp_length'], kernel_name='SqExp'
    )
    post = radvel.posterior.Posterior(like)
    gp_prior = radvel.prior.UserDefinedPrior(
        ['gp_amp'], lambda x: 0.0 if x[0] > 0.0 else -np.inf, 'gp_amp > 0'
    )
    post.priors = [
        gp_prior,
        radvel.prior.HardBounds('gp_length', 1.0, 100.0),
    ]
    radvel.fitting.maxlike_fitting(post, verbose=False)

    # Refit no-GP null model by hand
    no_gp_ref = copy.deepcopy(post)
    no_gp_ref.priors = []
    no_gp_ref.vector.vector[no_gp_ref.vector.indices['gp_amp']][0] = 0.0
    no_gp_ref.vector.vector[no_gp_ref.vector.indices['gp_amp']][1] = 0
    no_gp_ref.vector.vector[no_gp_ref.vector.indices['gp_length']][1] = 0
    no_gp_ref.list_vary_params()
    no_gp_ref.likelihood.list_vary_params()
    radvel.fitting.maxlike_fitting(no_gp_ref, verbose=False)

    mc = radvel.fitting.model_comp(post, params=['gp'], mc_list=[])
    assert len(mc) == 2
    no_gp, _with_gp = mc

    assert no_gp['BIC'][0] == pytest.approx(round(no_gp_ref.likelihood.bic(), 2), abs=0.05)
    assert gp_prior in post.priors

