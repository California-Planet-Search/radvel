from __future__ import annotations

import warnings

import scipy.optimize
import numpy as np
import copy
from collections import OrderedDict
import itertools

import radvel.likelihood
from radvel.posterior import Posterior

ALPHABET = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm',
            'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z']


def maxlike_fitting(post: Posterior, verbose: bool =True, method: str='Powell') -> Posterior:
    """Maximum A Posteriori Fitting

    Perform a maximum a posteriori fit.

    Args:
        post (radvel.Posterior): Posterior object with initial guesses
        verbose (bool [optional]): Print messages and fitted values?
        method (string [optional]): Minimization method. See documentation for `scipy.optimize.minimize` for available
            options.

    Returns:
        radvel.Posterior : Posterior object with parameters
        updated to their maximum a posteriori values

    """

    if verbose:
        print("Initial loglikelihood = %f" % post.logprob())
        print("Performing maximum a posteriori fit...")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered")
        result = scipy.optimize.minimize(
            post.neglogprob_array, post.get_vary_params(), method=method,
            options=dict(maxiter=200, maxfev=100000, xtol=1e-8))
        # Reevaluate the returned point to update any solved linear offsets.
        logprob = post.logprob_array(result.x)
    post.vector.vector_to_dict()

    if verbose:
        print("Final loglikelihood = %f" % logprob)
        print("Best-fit parameters:")
        print(post)

    return post


def _drop_priors(post: Posterior, names: list[str]) -> None:
    """Remove the priors on parameters that a comparison model does not have.

    The null value (e.g. K=0) is often outside a prior's support. The posterior
    is then -inf everywhere and the rest of the model is never refit.
    """
    names = set(names)
    post.priors = [
        prior for prior in post.priors
        if getattr(prior, 'param', None) not in names
        and names.isdisjoint(getattr(prior, 'param_list', []))
    ]


def model_comp(
    post: Posterior,
    params: list[str]=[],
    mc_list: list[OrderedDict] | None=None,
    verbose: bool=False
) -> list[OrderedDict]:
    """Model Comparison

    Vary the presence of additional parameters and check how the improve the model fit
    Save results as list of dictionaries of posterior statistics.

    Args:
        post (radvel.Posterior): posterior object for final best-fit solution
            with all planets
        params (list of strings): (optional) type of comparison to make via bic/aic
        mc_list (list of OrderedDicts): (optional) list of dictionaries from different
            model comparisons. Each value in the dictionary is a tuple with a statistic
            as the first element and a description as the second element.
        verbose (bool): (optional) print out statistics

    Returns:
        list of OrderedDicts:
            List of dictionaries with fit statistics. Each value in the
            dictionary is a tuple with the statistic value as the first
            element and a description of that statistic in the second element.
    """

    if mc_list is None:
        mc_list = []

    assert isinstance(post, radvel.likelihood.Likelihood), \
        "model_comp requires a radvel likelihood object as the first argument"
    assert isinstance(mc_list, list), \
        "mc_list must be either an empty list or a list of model comparison dictionaries"
    assert isinstance(params, list), \
        "The params argument must contain a list of parameters for model comparison."

    valid_mc_args = ['e', 'nplanets', 'trend', 'jit', 'gp']
    for element in params:
        assert element in valid_mc_args, \
            "The valid model comparison strings in the params argument are: " \
            + ", ".join(valid_mc_args)

    # If there are no parameters to compare simply do a maximum likelihood fit
    #   to get BIC and AIC values among other diagnostics.
    if not params:

        fitpost = maxlike_fitting(post, verbose=verbose)

        ndata = len(fitpost.likelihood.y)
        nfree = len(fitpost.get_vary_params())
        chi = np.sum((fitpost.likelihood.residuals()/fitpost.likelihood.errorbars())**2)

        chi_red = chi / (ndata - nfree)

        if verbose:
            print(fitpost)
            print("N_free = %d" % nfree)
            print("RMS = %4.2f" % np.std(fitpost.likelihood.residuals()))
            print("logprob = %4.2f" % fitpost.logprob())
            print("chi = %4.2f" % chi)
            print("chi_red = %4.2f" % chi_red)
            print("BIC = %4.2f" % fitpost.likelihood.bic())
            print("AIC = %4.2f" % fitpost.likelihood.aic())

        comparison_parameters = ['Free Params', r'$N_{\rm free}$', r'$N_{\rm data}$',
                                 'RMS', r'$\ln{\mathcal{L}}$', 'BIC', 'AICc']
        pdict = OrderedDict.fromkeys(comparison_parameters)
        pdict[r'$N_{\rm data}$'] = (ndata, 'number of measurements')
        pdict[r'$N_{\rm free}$'] = (nfree, 'number of free parameters')
        pdict['RMS'] = (
            np.round(np.std(fitpost.likelihood.residuals()), 2),
            'RMS of residuals in m s$^{-1}$'
        )
        # pdict['$\\chi^{2}$'] = (np.round(chi,2), "jitter fixed")
        # pdict['$\\chi^{2}_{\\nu}$'] = (
        #    np.round(chi_red,2), "jitter fixed"
        # )
        pdict[r'$\ln{\mathcal{L}}$'] = (
            np.round(fitpost.likelihood.logprob(), 2), "natural log of the likelihood"
        )
        pdict['BIC'] = (
            np.round(fitpost.likelihood.bic(), 2),
            'Bayesian information criterion'
        )
        pdict['AICc'] = (
            np.round(fitpost.likelihood.aic(), 2),
            'Aikaike information (small sample corrected) criterion'
        )
        freepar = []
        eparams = fitpost.vector.params.basis.get_eparams()
        circparams = fitpost.vector.params.basis.get_circparams()
        eparam = eparams[0]
        leparam = len(eparam)
        circparam = circparams[-1]
        lcparam = len(circparam)
        letter = fitpost.likelihood.vector.params.planet_letter
        jitterchecked = False
        for pari in fitpost.vector.names:
            if (len(pari) >= lcparam) and (pari[0:lcparam] == circparam) \
                    and fitpost.vector.vector[fitpost.vector.indices[pari]][1]:
                freepar.append('$K_{'+letter(pari[lcparam+0:])+'}$')
            if (len(pari) >= leparam) and (pari[0:leparam] == eparam) \
                    and fitpost.vector.vector[fitpost.vector.indices[pari]][1]:
                freepar.append('$e_{'+letter(pari[leparam+0:])+'}$')
            if (pari == 'dvdt') \
                    and fitpost.vector.vector[fitpost.vector.indices[pari]][1]:
                freepar.append(r'$\dot{\gamma}$')
            if (pari == 'curv') \
                    and fitpost.vector.vector[fitpost.vector.indices[pari]][1]:
                freepar.append(r'$\ddot{\gamma}$')
            if (len(pari) >= 3) and (pari[0:3] == 'jit') \
                    and fitpost.vector.vector[fitpost.vector.indices[pari]][1] \
                    and (not jitterchecked):
                partex = r'{$\sigma$}'
                freepar.append(partex)
                jitterchecked = True
            if (len(pari) >= 6) and (pari[0:6] == 'gp_amp') \
                    and fitpost.vector.vector[fitpost.vector.indices[pari]][1]:
                freepar.append(r'GP$_{\rm %s}$' % pari[6:].replace('_', ''))

        pdict['Free Params'] = (freepar, "The free parameters in this model")
        mc_list.append(pdict)
        return mc_list

    # Otherwise parse the different parameter comparison options and perform a maximum
    #   likelihood model comparison for each case

    elif 'gp' in params:
        newparams = [pi for pi in params if pi != 'gp']
        if verbose:
            print("Warning: BIC/AIC comparisons with and without GP are only implemented for "
                  + "kernels where the amplitude of the GP is described by the 'gp_amp' "
                  + "hyper parameter")
        have_gpamp = False
        for param in post.vector.names:
            if 'gp_amp' in param:
                have_gpamp = True
                break
            else:
                continue
        if have_gpamp:
            gpparamlist = post.likelihood.hnames
            ipost = copy.deepcopy(post)
            allfixed = True
            for gpparam in gpparamlist:
                if len(gpparam) >= 6 and gpparam.startswith('gp_amp'):
                    ipost.vector.vector[ipost.vector.indices[gpparam]][0] = 0.
                    if gpparam in ipost.params:
                        ipost.params[gpparam].value = 0.
                if ipost.vector.vector[ipost.vector.indices[gpparam]][1]:
                    allfixed = False
                    ipost.vector.vector[ipost.vector.indices[gpparam]][1] = False
                    if gpparam in ipost.params:
                        ipost.params[gpparam].vary = False
            if not allfixed:
                ipost.priors = [
                    p for p in ipost.priors
                    if getattr(p, 'param', None) not in gpparamlist
                ]
                ipost.list_vary_params()
                ipost.likelihood.list_vary_params()
                mc_list = model_comp(ipost, newparams, mc_list=mc_list)
            post.list_vary_params()
            post.likelihood.list_vary_params()
            mc_list = model_comp(post, newparams, mc_list=mc_list)
            return mc_list
        else:
            if verbose:
                print("Warning: You requested a GP BIC/AIC comparison")
                print("   However, your model does not include GPs")
            post.list_vary_params()
            post.likelihood.list_vary_params()
            mc_list = model_comp(post, newparams, mc_list=mc_list)
            return mc_list

    elif 'jit' in params:
        ipost = copy.deepcopy(post)
        cpost = copy.deepcopy(ipost)
        newparams = [pi for pi in params if pi != 'jit']
        anyjitteron = False
        jitparams = []
        for parami in ipost.vector.names:
            if len(parami) >= 3 and parami[:3] == 'jit' \
                    and ipost.vector.vector[ipost.vector.indices[parami]][1]:
                cpost.vector.vector[cpost.vector.indices[parami]][0] = 1e-6
                cpost.vector.vector[cpost.vector.indices[parami]][1] = 0
                jitparams.append(parami)
                anyjitteron = True
        if anyjitteron:
            _drop_priors(cpost, jitparams)
            cpost.list_vary_params()
            cpost.likelihood.list_vary_params()
            mc_list = model_comp(cpost, newparams, mc_list=mc_list)
        else:
            if verbose:
                print("Warning: You requested a jitter BIC/AIC comparison")
                print("   However, your model has a fixed jitter")
        ipost.list_vary_params()
        ipost.likelihood.list_vary_params()
        mc_list = model_comp(ipost, newparams, mc_list=mc_list)
        return mc_list

    elif 'trend' in params:
        ipost = copy.deepcopy(post)
        newparams = [pi for pi in params if pi != 'trend']
        trendparamlist = ['curv', 'dvdt']
        anytrendparam = False
        for cparam in trendparamlist:
            if ipost.vector.vector[ipost.vector.indices[cparam]][1]:
                ipost.vector.vector[ipost.vector.indices[cparam]][0] = 0
                cpost = copy.deepcopy(ipost)
                cpost.list_vary_params()
                cpost.likelihood.list_vary_params()
                mc_list = model_comp(cpost, newparams, mc_list=mc_list)
                ipost.vector.vector[ipost.vector.indices[cparam]][1] = 0
                anytrendparam = True
        if not anytrendparam:
            if verbose:
                print("Warning: You requested a trend BIC/AIC comparison")
                print("   However, your model has a fixed dv/dt and curv")
        ipost.list_vary_params()
        ipost.likelihood.list_vary_params()
        mc_list = model_comp(ipost, newparams, mc_list=mc_list)
        return mc_list

    elif 'nplanets' in params:
        eparams = post.vector.params.basis.get_eparams()
        circparams = post.vector.params.basis.get_circparams()
        allparams = eparams+circparams

        ipost = copy.deepcopy(post)

        newparams = [pi for pi in params if pi != 'nplanets']
        num_planets = post.likelihood.model.num_planets
        pllist = [pl+1 for pl in range(num_planets)]
        plgroups = ()
        for p in [pl+1 for pl in range(num_planets)]:
            plgroups = itertools.chain(plgroups, itertools.combinations(pllist, p))
        plparams = []
        for plgroup in plgroups:
            suffixes = [str(pl) for pl in plgroup]
            plparams.append([[pari+''+sufi for pari in allparams] for sufi in suffixes])
        for plparamset in plparams:
            if all([any([post.vector.vector[post.vector.indices[pari]][1] for pari in pparam]) for pparam in plparamset]):
                cpost = copy.deepcopy(post)
                for pparam in plparamset:
                    for pari in pparam:
                        if pari[0] == 'k':
                            cpost.vector.vector[cpost.vector.indices[pari]][0] = 0.
                        if len(pari) >= 4 and pari[0:4] == 'logk':
                            cpost.vector.vector[cpost.vector.indices[pari]][0] = -np.inf
                        cpost.vector.vector[cpost.vector.indices[pari]][1] = 0
                    _drop_priors(cpost, pparam)
                del cpost.vary_params
                cpost.list_vary_params()
                cpost.likelihood.list_vary_params()
                mc_list = model_comp(cpost, newparams, mc_list=mc_list)
        ipost.list_vary_params()
        ipost.likelihood.list_vary_params()
        mc_list = model_comp(ipost, newparams, mc_list=mc_list)
        return mc_list

    elif 'e' in params:
        eparams = post.vector.params.basis.get_eparams()

        ipost = copy.deepcopy(post)
        newparams = [pi for pi in params if pi != 'e']
        num_planets = post.likelihood.model.num_planets
        pllist = [pl+1 for pl in range(num_planets)]
        plgroups = ()
        for p in [pl+1 for pl in range(num_planets)]:
            plgroups = itertools.chain(plgroups, itertools.combinations(pllist, p))
        plparams = []
        for plgroup in plgroups:
            suffixes = [str(pl) for pl in plgroup]
            plparams.append([[pari+''+sufi for pari in eparams] for sufi in suffixes])
        anyefree = False
        for plparamset in plparams:
            if all([any([post.vector.vector[post.vector.indices[pari]][1] for pari in pparam]) for pparam in plparamset]):
                cpost = copy.deepcopy(post)
                for pparam in plparamset:
                    for pari in pparam:
                        cpost.vector.vector[cpost.vector.indices[pari]][0] = 0.
                        cpost.vector.vector[cpost.vector.indices[pari]][1] = 0.
                    _drop_priors(cpost, pparam)
                cpost.list_vary_params()
                cpost.likelihood.list_vary_params()
                mc_list = model_comp(cpost, newparams, mc_list=mc_list)
                anyefree = True
        if not anyefree:
            if verbose:
                print("Warning: You requested an eccentricity BIC/AIC comparison")
                print("   However, your model has fixed e for all planets")
        ipost.list_vary_params()
        ipost.likelihood.list_vary_params()
        mc_list = model_comp(ipost, newparams, mc_list=mc_list)
        return mc_list

    else:
        errorstring = 'The given params argument was:\n' + ' '.join(params)
        errorstring += '\n'
        errorstring += 'The only valid comparison parameters are:\n'\
            + ' '.join(valid_mc_args)
        raise NotImplementedError(errorstring)
