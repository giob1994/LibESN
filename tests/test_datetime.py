import numpy as np
import pandas as pd
import pytest

from libesn.datetime import (
    closest_past_date, closest_future_date,
    pd_infer_periods, pd_max_freq, pd_max_freq_dates, pd_min_freq_dates,
)


@pytest.fixture
def dates():
    return pd.date_range("2000-01-01", periods=200, freq="B")


class TestClosestDates:
    @pytest.mark.parametrize("strict", [False, True])
    def test_past_matches_brute_force(self, dates, strict):
        for d in list(dates[::13]) + [dates[-1]]:
            ref = [x for x in dates if (x < d if strict else x <= d)]
            if not ref:
                with pytest.raises(ValueError):
                    closest_past_date(dates, d, strict=strict)
                continue
            cpd, i = closest_past_date(dates, d, strict=strict)
            assert cpd == max(ref)
            assert i == dates.get_loc(cpd)

    @pytest.mark.parametrize("strict", [False, True])
    def test_future_matches_brute_force(self, dates, strict):
        for d in list(dates[::13]) + [dates[0]]:
            ref = [x for x in dates if (x > d if strict else x >= d)]
            if not ref:
                with pytest.raises(ValueError):
                    closest_future_date(dates, d, strict=strict)
                continue
            cfd, j = closest_future_date(dates, d, strict=strict)
            assert cfd == min(ref)
            assert j == dates.get_loc(cfd)

    def test_past_cutoff(self, dates):
        cpd, i = closest_past_date(dates, dates[20], cutoff=10)
        assert i == 20
        # cutoff beyond the match -> not found
        with pytest.raises(ValueError):
            closest_past_date(dates, dates[5], cutoff=10)

    def test_future_cutoff(self, dates):
        cfd, j = closest_future_date(dates, dates[20], cutoff=30)
        assert j == 20
        with pytest.raises(ValueError):
            closest_future_date(dates, dates[35], cutoff=30)

    def test_monotonic_cutoff_sweep(self, dates):
        # the calling pattern used in mf_dt_states_to_matrix
        kt = 0
        for d in dates[::17]:
            cpd, kt = closest_past_date(dates, d, cutoff=kt)
            assert cpd <= d
            assert kt == dates.get_loc(cpd)

    def test_numeric_index(self):
        idx = np.arange(100)
        cpd, i = closest_past_date(idx, 50)
        assert cpd == 50 and i == 50
        cfd, j = closest_future_date(idx, 50, strict=True)
        assert cfd == 51 and j == 51

    def test_strict_must_be_bool(self, dates):
        with pytest.raises(AssertionError):
            closest_past_date(dates, dates[5], strict=1)


class TestFreqHelpers:
    def test_infer_periods(self):
        assert pd_infer_periods('MS') == pd.Timedelta(days=31) or pd_infer_periods('MS') >= pd.Timedelta(days=28)
        assert pd_infer_periods('QE') >= pd.Timedelta(days=89)

    def test_max_freq(self):
        assert pd_max_freq('MS', 'QE') == 'MS'
        assert pd_max_freq(['MS', 'QE']) == 'MS'
        assert pd_max_freq('MS', 'QE', return_index=True) == 0

    def test_max_min_freq_dates(self):
        m = pd.date_range("2000-01-31", periods=24, freq="ME")
        q = pd.date_range("2000-03-31", periods=8, freq="QE")
        assert pd_max_freq_dates([m, q]).equals(m)
        assert pd_min_freq_dates([m, q]).equals(q)
