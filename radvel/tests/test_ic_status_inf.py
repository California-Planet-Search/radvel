import numpy as np

import radvel.driver


def test_infinite_statistics_survive_the_status_file(tmp_path):
    """AICc is inf when there are not more measurements than free parameters + 1."""
    statfile = str(tmp_path / 'x.stat')
    stats = [{'AICc': (np.round(np.inf, 2), ''), 'BIC': (np.float64(-np.inf), ''), 'RMS': (np.float64(np.nan), '')}]
    radvel.driver.save_status(statfile, 'ic_compare', {'ic': stats})
    text = radvel.driver.load_status(statfile).get('ic_compare', 'ic').replace('-inf', '-np.inf')
    loaded = eval(text, vars(radvel.driver))
    assert loaded[0]['AICc'][0] == np.inf
    assert loaded[0]['BIC'][0] == -np.inf
    assert np.isnan(loaded[0]['RMS'][0])
