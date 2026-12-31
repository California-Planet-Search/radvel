import types

import numpy as np
import pandas as pd
import pytest

import radvel
import radvel.driver
from radvel.report import RadvelReport, TexTable


def test_geterr_angular_does_not_modify_input():
    chain = pd.DataFrame(dict(w1=[3.10, 3.12, -3.13, -3.11, 3.14]))
    original = chain.copy()
    med, low, high = radvel.utils.geterr(chain['w1'], angular=True)
    assert med == pytest.approx(3.14)
    pd.testing.assert_frame_equal(chain, original)


@pytest.mark.parametrize("omega", [np.pi, -np.pi / 2, 1.0])
def test_uncertainties_of_wrapped_parameters(omega):
    """w is cut at +/-pi and tp at w = -pi/2; neither may inflate the error bars."""
    basis = 'per tc secosw sesinw k'
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 200, 80))
    e = 0.3
    params = radvel.Parameters(1, basis=basis)
    values = dict(per1=20., tc1=3., secosw1=np.sqrt(e) * np.cos(omega),
                  sesinw1=np.sqrt(e) * np.sin(omega), k1=10., dvdt=0., curv=0.)
    for name, value in values.items():
        params[name] = radvel.Parameter(value=value, vary=name in ('secosw1', 'sesinw1'))
    params['gamma'] = radvel.Parameter(value=0., vary=False)
    params['jit'] = radvel.Parameter(value=0., vary=False)
    model = radvel.RVModel(params)
    like = radvel.likelihood.RVLikelihood(model, t, model(t) + rng.normal(size=80), np.ones(80))
    post = radvel.posterior.Posterior(radvel.likelihood.CompositeLikelihood([like]))
    chains = pd.DataFrame({name: rng.normal(values[name], 0.02, 2000) for name in ('secosw1', 'sesinw1')})
    chains['lnprobability'] = 0.

    post, _, chains = radvel.driver.sampling_postprocessing(post, chains)
    sigma_w = 0.02 / np.sqrt(e)
    assert post.uparams['w1'] == pytest.approx(sigma_w, rel=0.1)
    assert post.uparams['tp1'] < 0.3
    assert abs(post.maxparams['w1'] - post.medparams['w1']) < 1
    assert abs(post.maxparams['tp1'] - post.medparams['tp1']) < 1

    setup = types.SimpleNamespace(starname='test', nplanets=1, fitting_basis=basis)
    report = RadvelReport(setup, post, chains, 1, 1, 1, 1)
    assert np.std(report.chains['tp1']) < 0.3
    assert r'\omega' in TexTable(report).tab_params()


def test_single_unbound_eccentricity_sample_does_not_poison_unwrapping():
    """A single e >= 1 sample produces NaN for Tperi and must not turn all
    samples NaN or crash sampling_postprocessing / TexTable."""
    basis = 'per tc secosw sesinw k'
    rng = np.random.default_rng(2)
    t = np.sort(rng.uniform(0, 200, 80))
    e = 0.3
    omega = -np.pi / 2
    params = radvel.Parameters(1, basis=basis)
    values = dict(per1=20., tc1=3., secosw1=np.sqrt(e) * np.cos(omega),
                  sesinw1=np.sqrt(e) * np.sin(omega), k1=10., dvdt=0., curv=0.)
    for name, value in values.items():
        params[name] = radvel.Parameter(value=value, vary=name in ('secosw1', 'sesinw1'))
    params['gamma'] = radvel.Parameter(value=0., vary=False)
    params['jit'] = radvel.Parameter(value=0., vary=False)
    model = radvel.RVModel(params)
    like = radvel.likelihood.RVLikelihood(model, t, model(t) + rng.normal(size=80), np.ones(80))
    post = radvel.posterior.Posterior(radvel.likelihood.CompositeLikelihood([like]))
    chains = pd.DataFrame({name: rng.normal(values[name], 0.02, 1000) for name in ('secosw1', 'sesinw1')})
    chains['lnprobability'] = 0.
    # Inject a single e >= 1 sample (secosw1^2 + sesinw1^2 = 1.21 >= 1)
    chains.loc[0, 'secosw1'] = 1.1
    chains.loc[0, 'sesinw1'] = 0.0

    post, _, chains = radvel.driver.sampling_postprocessing(post, chains)
    assert np.isfinite(post.medparams['tp1'])
    assert np.isfinite(post.uparams['tp1'])
    assert post.uparams['tp1'] < 0.3

    setup = types.SimpleNamespace(starname='test', nplanets=1, fitting_basis=basis)
    report = RadvelReport(setup, post, chains, 1, 1, 1, 1)
    assert np.isnan(report.chains['tp1']).sum() == 1
    assert np.nanstd(report.chains['tp1']) < 0.3
    assert r'\omega' in TexTable(report).tab_params()
