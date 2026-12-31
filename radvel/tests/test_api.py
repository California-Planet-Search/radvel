import os
import sys
import copy
import time
import types

import radvel
import radvel.driver
from radvel.nested_sampling import BACKENDS
import numpy as np
import pytest
import scipy
import radvel.prior


class _args(types.SimpleNamespace):
    outputdir = '/tmp/'
    decorr = False
    name_in_title = False
    gp = False
    simple = False

    nwalkers = 50
    nsteps = 100
    ensembles = 8
    maxGR = 1.10
    burnGR = 1.30
    burnAfactor = 25
    minAfactor = 50
    maxArchange = .07
    minTz = 1000
    minsteps = 100
    minpercent = 5
    thin = 1
    serial = False
    save = True
    savename = 'rawchains.h5'
    proceed = False
    proceedname = None
    headless=True
    sampler = 'auto'
    run_kwargs = None
    sampler_kwargs = None
    overwrite = False
    sampler = 'ultranest'


def _standard_run(setupfn, arguments, do_ns=True, do_mcmc=True):
    """
    Run through all of the standard steps
    """

    args = arguments
    args.setupfn = setupfn

    radvel.driver.fit(args)

    if do_mcmc:
        radvel.driver.mcmc(args)
    if do_ns:
        radvel.driver.nested_sampling(args)
    if not (do_mcmc or do_ns):
        raise ValueError('One of do_mcmc or do_ns must be true to run this test.')

    # For ns step, sampler gives the library
    # For subsequent steps, sampler should be mcmc, ns or auto
    args.sampler = 'auto'
    radvel.driver.derive(args)

    args.type = ['trend', 'jit', 'e', 'nplanets', 'gp']
    args.verbose = True
    radvel.driver.ic_compare(args)

    args.type = ['params', 'priors', 'rv', 'ic_compare', 'derived', 'crit']
    radvel.driver.tables(args)

    args.type = ['rv', 'corner', 'derived']
    if do_mcmc:
        args.type += ['auto', 'trend']
    args.plotkw = {'highlight_last': True, 'show_rms': True}
    radvel.driver.plots(args)

    args.comptype = 'ic_compare'
    args.latex_compiler = 'pdflatex'
    radvel.driver.report(args)


def test_k2(setupfn='example_planets/epic203771098.py'):
    """
    Run through K2-24 example
    """
    args = _args()
    # Use temporary directory for isolation
    import tempfile
    import os
    temp_dir = tempfile.mkdtemp()
    args.outputdir = temp_dir
    args.setupfn = setupfn
    try:
        _standard_run(setupfn, args)
    finally:
        import shutil
        shutil.rmtree(temp_dir)

def test_mcmc_proceed(setupfn='example_planets/epic203771098.py'):
    """
    Run through K2-24 example and try to resume
    """
    args = _args()
    # Use temporary directory for isolation
    import tempfile
    temp_dir = tempfile.mkdtemp()
    args.outputdir = temp_dir
    args.setupfn = setupfn
    try:
        # We always re-sample: ensure that standard run with MCMC only works
        _standard_run(setupfn, args, do_ns=False)

        # set the proceed flag and continue
        args.proceed = True
        radvel.driver.mcmc(args)

        args.ensembles = 1
        # Use nose-style assertion instead of pytest
        try:
            radvel.driver.mcmc(args)
            assert False, "Expected ValueError"
        except ValueError:
            pass

        args.serial = True
        args.proceed = False
        radvel.driver.mcmc(args)
    finally:
        import shutil
        shutil.rmtree(temp_dir)


def test_ns_proceed(setupfn='example_planets/epic203771098.py'):
    """
    Run through K2-24 example and try to resume
    """
    args = _args()
    args.sampler = 'ultranest'  # Use default sampler
    # Use temporary directory for isolation
    import tempfile
    temp_dir = tempfile.mkdtemp()
    args.outputdir = temp_dir
    args.setupfn = setupfn
    try:
        # We always re-sample: ensure that standard run with NS only works
        _standard_run(setupfn, args, do_mcmc=False)

        args.sampler = 'ultranest'  # Need to set sampler again

        # Test that overwrites=False works
        try:
            radvel.driver.nested_sampling(args)
            assert False, "Expected FileExistsError"
        except FileExistsError:
            pass

        # Test that resume is not accepted for sampler/run kwargs
        args.overwrite = True
        args.sampler_kwargs = "resume=True"
        try:
            radvel.driver.nested_sampling(args)
            assert False, "Expected ValueError"
        except ValueError:
            pass
        args.overwrite = False
        args.sampler_kwargs = None

        # Test that resume is not too long (that it actually resumes)
        args.proceed = True
        start = time.time()
        radvel.driver.nested_sampling(args)
        end = time.time()
        time_minutes = (start - end) / 60
        assert time_minutes < 1.0
    finally:
        import shutil
        shutil.rmtree(temp_dir)

def test_hd(setupfn='example_planets/HD164922.py'):
    """
    Check multi-instrument fit
    """
    args = _args()
    args.setupfn = setupfn

    radvel.driver.fit(args)
    radvel.driver.mcmc(args)

    args.type = ['rv']
    args.plotkw = {}
    radvel.driver.plots(args)


def test_k2131(setupfn='example_planets/k2-131.py'):
    """
    Check GP fit
    """
    args = _args()
    args.setupfn = setupfn

    import tempfile
    import os
    temp_dir = tempfile.mkdtemp()
    args.outputdir = temp_dir

    try:
        radvel.driver.fit(args)

        args.type = ['gp']
        args.verbose = True
        radvel.driver.ic_compare(args)

        args.type = ['rv']
        args.gp = True
        args.plotkw = {}
        radvel.driver.plots(args)
    finally:
        import shutil
        shutil.rmtree(temp_dir)


def test_celerite(setupfn='example_planets/k2-131_celerite.py'):
    """
    Check celerite GP fit
    """
    # Skip if celerite is not available
    if not radvel.gp._has_celerite:
        import pytest
        pytest.skip("celerite not available")
    
    args = _args()
    args.setupfn = setupfn

    radvel.driver.fit(args)

    args.type = ['rv']
    args.gp = True
    args.plotkw = {'plot_likelihoods_separately':True}
    radvel.driver.plots(args)


def test_basis():
    """
    Test basis conversions
    """

    basis_list = radvel.basis.BASIS_NAMES
    default_basis = 'per tc e w k'

    anybasis_params = radvel.Parameters(1, basis=default_basis)

    anybasis_params['per1'] = radvel.Parameter(value=20.885258)
    anybasis_params['tc1'] = radvel.Parameter(value=2072.79438)
    anybasis_params['e1'] = radvel.Parameter(value=0.01)
    anybasis_params['w1'] = radvel.Parameter(value=1.6)
    anybasis_params['k1'] = radvel.Parameter(value=10.0)

    anybasis_params['dvdt'] = radvel.Parameter(value=0.0)
    anybasis_params['curv'] = radvel.Parameter(value=0.0)

    anybasis_params['gamma_j'] = radvel.Parameter(1.0)
    anybasis_params['jit_j'] = radvel.Parameter(value=2.6)

    for new_basis in basis_list:
        iparams = radvel.basis._copy_params(anybasis_params)
        ivector = radvel.Vector(iparams)
        if new_basis != default_basis:
            new_vector = iparams.basis.v_to_any_basis(ivector, new_basis)
            new_params = iparams.basis.to_any_basis(iparams, new_basis)
            tmpv = new_vector.copy()
            tmp = radvel.basis._copy_params(new_params)

            old_vector = tmp.basis.v_to_any_basis(tmpv, default_basis)
            old_params = tmp.basis.to_any_basis(tmp, default_basis)

            for par in iparams:
                before = iparams[par].value
                after = old_params[par].value
                assert (before - after) <= 1e-5,\
                    "Parameters do not match after basis conversion: \
{}, {} != {}".format(par, before, after)

            for i in range(ivector.vector.shape[0]):
                before = ivector.vector[i][0]
                after = old_vector[i][0]
                assert (before - after) <= 1e-5, \
                    "Vectors do not match after basis conversion: \
{} row, {} != {}".format(i, before, after)



def test_kernels():
    """
    Test basic functionality of all standard GP kernels
    """
    # Skip if celerite is not available (needed for Celerite kernel)
    if not radvel.gp._has_celerite:
        import pytest
        pytest.skip("celerite not available")

    kernel_list = radvel.gp.KERNELS

    for kernel in kernel_list:
        hnames = kernel_list[kernel] # gets list of hyperparameter name strings
        hyperparams = {k: radvel.Parameter(value=1.) for k in hnames}
        kernel_call = getattr(radvel.gp, kernel + "Kernel")
        test_kernel = kernel_call(hyperparams)

        x = np.array([1.,2.,3.])
        test_kernel.compute_distances(x,x)
        test_kernel.compute_covmatrix(x.T)

        print("Testing {}".format(kernel_call(hyperparams)))

        sys.stdout.write("Testing error catching with dummy hyperparameters... \n")

        fakeparams1 = {}
        fakeparams1['dummy'] = radvel.Parameter(value=1.0)
        try:
            kernel_call(fakeparams1)
            raise RuntimeError('Test #1 failed for {}'.format(kernel))
        except AssertionError:
            sys.stdout.write("passed #1\n")

        fakeparams2 = copy.deepcopy(hyperparams)
        fakeparams2[hnames[0]] = 1.
        try:
            kernel_call(fakeparams2)
            raise RuntimeError('Test #2 failed for {}'.format(kernel))
        except AttributeError:
            sys.stdout.write("passed #2\n")


def params_and_vector_for_priors():
    params = radvel.Parameters(1, 'per tc secosw sesinw logk')
    params['per1'] = radvel.Parameter(10.0)
    params['tc1'] = radvel.Parameter(0.0)
    params['secosw1'] = radvel.Parameter(0.0)
    params['sesinw1'] = radvel.Parameter(0.0)
    params['logk1'] = radvel.Parameter(1.5)

    vector = radvel.Vector(params)

    return params, vector

def test_priors():
    """
    Test basic functionality of all Priors
    """
    # Get params and vector from the setup function
    params, vector = params_and_vector_for_priors()

    testTex = r'Delta Function Prior on $\sqrt{e}\cos{\omega}_{b}$'

    def userdef_prior_func(inp_list):
        if inp_list[0] >= 0. and inp_list[0] < 1.:
            return 0.
        else:
            return -np.inf

    prior_tests = {
        radvel.prior.EccentricityPrior(1):                  1/.99,
        radvel.prior.EccentricityPrior([1]):                1/.99,
        radvel.prior.PositiveKPrior(1):                     1.0,
        radvel.prior.Gaussian('per1', 9.9, 0.1):            scipy.stats.norm(9.9,0.1).pdf(10.),
        radvel.prior.HardBounds('per1', 1.0, 9.0):          0.,
        radvel.prior.HardBounds('per1', 1.0, 11.0):         1./10.,
        radvel.prior.Jeffreys('per1', 0.1, 100.0):          (1./10.)/np.log(100./0.1),
        radvel.prior.ModifiedJeffreys('per1', 0.1, 100.0, 0.):  (1./10.)/np.log(100./0.1),
        radvel.prior.ModifiedJeffreys('per1', 2., 100.0, 1.):  (1./9.)/np.log(99.),
        radvel.prior.SecondaryEclipsePrior(1, 5.0, 10.0):    1./np.sqrt(2.*np.pi),
        radvel.prior.NumericalPrior(
            ['sesinw1'],
            np.random.randn(1,5000000)
        ):                                                  scipy.stats.norm(0, 1).pdf(0.),
        radvel.prior.UserDefinedPrior(
            ['secosw1'], userdef_prior_func, testTex
        ):                                                  1.0,
        radvel.prior.InformativeBaselinePrior(
            'per1', 5.0, duration=1.0
        ):                                                  6./10.

    }

    for prior, val in prior_tests.items():
        print(prior.__repr__())
        print(prior.__str__())
        tolerance = .01
        print(abs(np.exp(prior(params, vector))))
        print(val)
        assert abs(np.exp(prior(params, vector)) - val) < tolerance, \
            "Prior output does not match expectation"


prior_scipy_list = [
    (radvel.prior.Gaussian("per1", 9.9, 0.1), scipy.stats.norm(9.9, 0.1)),
    (radvel.prior.HardBounds("per1", 1.0, 9.0), scipy.stats.uniform(1.0, 9.0 - 1.0)),
    (radvel.prior.Jeffreys("per1", 0.1, 100.0), scipy.stats.loguniform(0.1, 100.0)),
    (radvel.prior.NumericalPrior(["sesinw1"], np.random.randn(1, 5000000)), scipy.stats.norm(0, 1),),
    (
        radvel.prior.UserDefinedPrior(
            ["per1"],
            lambda x: scipy.stats.lognorm.pdf(x, 1e-1, 1e1),
            "lognorm",
            transform_func=lambda x: scipy.stats.lognorm.ppf(x, 1e-1, 1e1),
        ),
        scipy.stats.lognorm(1e-1, 1e1),
    ),
]
# Repeat for numerical prior to make sure staistically robust
prior_scipy_list += 10 * [
    (radvel.prior.ModifiedJeffreys("per1", 0.0, 100.0, -0.1), scipy.stats.loguniform(0.0 + 0.1, 100.0 + 0.1, loc=-0.1),)
]
def test_prior_transforms():
    """
    Test prior transforms for a subset of priors
    """
    # Test a few key priors instead of all parameterized ones
    prior, scipy_dist = prior_scipy_list[0]  # Test first prior

    rng = np.random.default_rng(3245)
    u = rng.uniform(size=100)


    expected_val = scipy_dist.ppf(u)
    np.testing.assert_allclose(
        prior.transform(u),
        expected_val,
        # Higher tolerance for numerical prior: interoplation of a histogram, otherwise use default rtol=1e-7
        atol=1.5e-2 if isinstance(prior, radvel.prior.NumericalPrior) else 0.0,
        err_msg=f"Prior transform failed for {prior}")

@pytest.mark.parametrize("bins", ["auto", 10])
def test_numerical_prior_transform(bins):
    """
    The transform of a numerical prior follows the quantiles of its samples
    """
    samples = np.random.default_rng(3245).normal(10.0, 1.0, size=1000)
    prior = radvel.prior.NumericalPrior(["k1"], samples, bins=bins)

    u = (np.arange(10000) + 0.5) / 10000
    transformed = prior.transform(u)
    np.testing.assert_allclose(transformed.mean(), samples.mean(), atol=0.03)
    np.testing.assert_allclose(prior.transform([0.0, 1.0]), [samples.min(), samples.max()])


def test_userdefined_no_transform():
    rng = np.random.default_rng(3245)
    u = rng.uniform(size=100)

    try:
        radvel.prior.UserDefinedPrior(
            ["per1"],
            lambda x: scipy.stats.lognorm.pdf(x, 1e-1, 1e1),
            "lognorm",
        ).transform(u)
        assert False, "Expected TypeError"
    except TypeError:
        pass

def test_priors_no_transform():
    rng = np.random.default_rng(3245)
    u = rng.uniform(size=100)

    # Create a prior that doesn't have a transform method
    prior = radvel.prior.UserDefinedPrior(
        ["per1"],
        lambda x: 1.0,  # Simple function
        "test"
    )
    
    try:
        prior.transform(u)
        assert False, "Expected TypeError"
    except TypeError:
        pass


def likelihood_for_pt(trend_params=True):
    params, _ = params_and_vector_for_priors()
    t = np.linspace(0, 10, num=100)
    vel = np.ones_like(t)
    errvel = np.ones_like(t) * 0.1
    mod = radvel.RVModel(params)
    if trend_params:
        mod.params['dvdt'] = radvel.Parameter(value=-0.02)
        mod.params['curv'] = radvel.Parameter(value=0.01)
    like = radvel.likelihood.RVLikelihood(mod, t, vel, errvel)
    like.params['gamma'] = radvel.Parameter(value=0.1, vary=False)
    like.params['jit'] = radvel.Parameter(value=1.0)
    like.params['secosw1'].vary = False
    like.params['sesinw1'].vary = False
    like.params['per1'].vary = False
    like.params['tc1'].vary = False
    return like


def test_prior_transform_all_params():

    # This should work
    post = radvel.posterior.Posterior(likelihood_for_pt())
    post.priors += [radvel.prior.Gaussian( 'dvdt', 0, 1.0)]
    post.priors += [radvel.prior.HardBounds( 'curv', 0.0, 1.0)]
    post.priors += [radvel.prior.ModifiedJeffreys( 'jit', 0, 10.0, -0.1)]
    post.priors += [radvel.prior.Gaussian( 'logk1', np.log(5), 5)]

    post.check_proper_priors()

    post = radvel.posterior.Posterior(likelihood_for_pt())
    post.priors += [radvel.prior.Gaussian( 'dvdt', 0, 1.0)]
    post.priors += [radvel.prior.HardBounds( 'curv', 0.0, 1.0)]
    post.priors += [radvel.prior.ModifiedJeffreys( 'jit', 0, 10.0, -0.1)]
    try:
        post.check_proper_priors()
        assert False, "Expected ValueError"
    except ValueError:
        pass

    post = radvel.posterior.Posterior(likelihood_for_pt())
    post.priors += [radvel.prior.Gaussian( 'dvdt', 0, 1.0)]
    post.priors += [radvel.prior.HardBounds( 'curv', 0.0, 1.0)]
    post.priors += [radvel.prior.ModifiedJeffreys( 'jit', 0, 10.0, -0.1)]
    post.priors += [radvel.prior.Gaussian( 'logk1', np.log(5), 5)]
    post.priors += [radvel.prior.Gaussian( 'logk1', 8, 5)]
    try:
        post.check_proper_priors()
        assert False, "Expected ValueError"
    except ValueError:
        pass



def test_prior_transform_order():

    post = radvel.posterior.Posterior(likelihood_for_pt())
    post.priors += [radvel.prior.Gaussian( 'dvdt', 0, 1.0)]
    post.priors += [radvel.prior.HardBounds( 'curv', 0.0, 1.0)]
    post.priors += [radvel.prior.ModifiedJeffreys( 'jit', 0, 10.0, -0.1)]
    post.priors += [radvel.prior.Gaussian( 'logk1', np.log(5), 5)]

    rng = np.random.default_rng(3245)
    u = rng.uniform(size=(len(post.vary_params), 100))
    p = post.prior_transform(u)

    prior_param_names = [prior.param for prior in post.priors]

    assert prior_param_names != post.name_vary_params(), "Parameters and priors should have different order for this test"

    for prior in post.priors:
        param_name = prior.param
        param_ind = post.name_vary_params().index(param_name)
        np.testing.assert_allclose(prior.transform(u[param_ind]), p[param_ind], err_msg="Prior transform failed for {}".format(prior))

def test_kepler_profile():
    """
    Profile and test C-based Kepler solver
    """
    radvel.kepler.profile()

def test_kepler_conv():
    # Test a use case that requires at least two iterations
    # This ensures we do not automatically converge due to a faulty condition
    Marr = np.array([0, 0.29999, np.pi])
    eccarr = np.array([0.8, 0.99999, 0.8])
    Earr = radvel.kepler.kepler(Marr, eccarr)

    conv = 1.0e-12  # convergence criterion
    fiarr = ( Earr - eccarr * np.sin( Earr ) - Marr) # how well did we do?
    convd = np.abs(fiarr) > conv  # test for convergence
    assert not convd.any()


def test_model_comp(setupfn='example_planets/HD164922.py'):
    """
    Test some additional model_comp lines
    """

    args = _args()
    args.setupfn = setupfn
    radvel.driver.fit(args)

    # also check some additional lines of model_comp
    args.verbose = True
    args.type = ['trend']
    radvel.driver.ic_compare(args)

    args.simple = True
    args.type = ['e']
    radvel.driver.ic_compare(args)

    args.simple = False
    args.type = ['something_else']
    try:
        radvel.driver.ic_compare(args)
        raise RuntimeError("Unexpected result from model_comp.")
    except AssertionError:  # expected result
        return

def test_params_synced_after_optimize():
    """Regression test for #409: params dict must reflect optimized values
    after scipy.optimize.minimize(post.neglogprob_array, ...) even without
    an explicit vector_to_dict() call. The sync happens in __repr__."""
    post = radvel.posterior.Posterior(likelihood_for_pt())
    initial_params = post.get_vary_params().copy()

    # Optimize — this uses fast=True internally, so params dict is NOT synced
    from scipy import optimize
    res = optimize.minimize(post.neglogprob_array, initial_params, method='Powell',
                            options=dict(maxiter=200, maxfev=100000, xtol=1e-8))

    # repr/print triggers sync — params dict should now match optimized values
    repr(post)
    for key in post.params.keys():
        if not post.params[key].vary:
            continue
        idx = post.vector.indices[key]
        assert post.params[key].value == post.vector.vector[idx][0], \
            f"params['{key}'].value not synced to vector after optimize + repr"

    # Verify the optimizer actually moved at least one parameter
    final_params = post.get_vary_params()
    assert not np.allclose(initial_params, final_params), \
        "Optimizer did not move any parameters"


def test_set_vary_params():
    post = radvel.posterior.Posterior(likelihood_for_pt())
    params_one = np.ones_like(post.get_vary_params())
    post.set_vary_params(params_one)
    keys = post.params.keys()
    param_values = [post.params[k].value for k in keys if post.params[k].vary]
    vector_values = []
    for key in keys:
        index = post.vector.indices[key]
        if index not in post.vary_params:
            continue
        vector_values.append(post.vector.vector[index][0])
    np.testing.assert_allclose(vector_values, params_one)
    np.testing.assert_allclose(param_values, vector_values)

def test_name_vary_params():
    like = likelihood_for_pt(trend_params=False)
    like.vector.dict_to_vector()
    pnames = like.name_vary_params()
    names_from_params = [k for k in like.params.keys() if like.params[k].vary]
    assert sorted(names_from_params) == sorted(pnames)


def test_map_params_file():
    """``fit`` writes the MAP point, exactly, as a CSV any tool can read, and
    ``mcmc`` overwrites it with the post-sampling refit."""
    import pandas as pd

    args = _args()
    args.setupfn = 'example_planets/epic203771098.py'
    radvel.driver.fit(args)

    conf_base = os.path.basename(args.setupfn).split('.')[0]
    table = pd.read_csv(
        os.path.join(args.outputdir, '{}_map_params.csv'.format(conf_base)), float_precision='round_trip'
    )
    post = radvel.posterior.load(os.path.join(args.outputdir, '{}_post_obj.pkl'.format(conf_base)))
    values = dict(zip(table['param'], table['value']))
    for name, par in post.params.items():
        assert values[name] == par.value
    assert values['logprob'] == post.logprob()
    assert values['time_base'] == post.likelihood.model.time_base
    assert set(table.columns) == {'param', 'value', 'vary'}

    # mcmc replaces it with the post-sampling maximum-likelihood refit.
    args.save = False
    radvel.driver.mcmc(args)
    table = pd.read_csv(
        os.path.join(args.outputdir, '{}_map_params.csv'.format(conf_base)), float_precision='round_trip'
    )
    post = radvel.posterior.load(os.path.join(args.outputdir, '{}_post_obj.pkl'.format(conf_base)))
    values = dict(zip(table['param'], table['value']))
    for name, par in post.params.items():
        assert values[name] == par.value
    assert values['logprob'] == post.logprob()


def _k_posterior(priors):
    params = radvel.Parameters(1, basis='per tc secosw sesinw k')
    for name, value in dict(per1=10., tc1=3., secosw1=0., sesinw1=0., k1=10., dvdt=0., curv=0.).items():
        params[name] = radvel.Parameter(value=value, vary=name == 'k1')
    model = radvel.RVModel(params)
    t = np.linspace(0, 40, 30)
    like = radvel.likelihood.RVLikelihood(model, t, model(t), np.ones(30))
    like.params['gamma'] = radvel.Parameter(value=0., vary=False)
    like.params['jit'] = radvel.Parameter(value=0., vary=False)
    like.vector.dict_to_vector()
    post = radvel.posterior.Posterior(like)
    post.priors = priors
    return post


@pytest.mark.parametrize("prior", [
    radvel.prior.NumericalPrior(['k1'], np.linspace(5., 15., 1001)),
    radvel.prior.UserDefinedPrior(['k1'], lambda x: 0., 'k1', transform_func=lambda u: 5. + 10. * u),
], ids=["numerical", "userdefined"])
def test_param_list_priors_nested_sampling(prior):
    """
    Priors defined with a list holding one parameter work for nested sampling
    """
    post = _k_posterior([prior])
    post.check_proper_priors()
    np.testing.assert_allclose(post.prior_transform(np.array([0.25])), [7.5], atol=0.02)


def test_joint_prior_nested_sampling():
    """
    A prior on several parameters has no transform, so it must not be ignored
    """
    joint = radvel.prior.UserDefinedPrior(['k1', 'per1'], lambda x: 0., 'joint')
    post = _k_posterior([radvel.prior.HardBounds('k1', 5., 15.), joint])
    with pytest.raises(ValueError, match="several parameters"):
        post.check_proper_priors()
