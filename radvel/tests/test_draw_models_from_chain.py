import numpy as np
import pandas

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


def test_draw_models_from_chain():
    post = _posterior()
    model = post.model
    t = np.linspace(0, 40, 30)
    before = model(t)
    amplitudes = np.arange(5., 50., 1.)
    chain = pandas.DataFrame(dict(k1=amplitudes, gamma=0., jit=1.))[::3]  # thinned, so its index has gaps
    models = radvel.utils.draw_models_from_chain(model, chain, t, nsamples=20)

    ratio = models / before
    np.testing.assert_allclose(ratio, ratio[:, :1] * np.ones(t.size))  # each row is one chain sample
    assert set(np.round(10 * ratio[:, 0], 6)) <= set(chain.k1)
    assert len(set(np.round(ratio[:, 0], 6))) > 5
    np.testing.assert_array_equal(model(t), before)  # the model is left as it was
    assert not model.params['per1'].vary and model.params['k1'].vary
