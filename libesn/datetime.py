import numpy as np
import pandas as pd

def _date_values(list_date):
    """Sorted 1D numpy array of (datetime64 or numeric) values, plus a base-date caster."""
    vals = list_date.values if hasattr(list_date, "values") else np.asarray(list_date)
    vals = np.asarray(vals)
    cast = np.datetime64 if np.issubdtype(vals.dtype, np.datetime64) else (lambda x: x)
    return vals, cast

def _as_index_values(ref_dates, like_vals):
    """Convert ref_dates to a numpy array comparable with like_vals (e.g. datetime64)."""
    ref_vals = np.asarray(ref_dates)
    if np.issubdtype(like_vals.dtype, np.datetime64) and not np.issubdtype(ref_vals.dtype, np.datetime64):
        ref_vals = np.asarray(pd.DatetimeIndex(ref_vals))
    return ref_vals

def past_positions(index, ref_dates):
    """
    Vectorized closest-past lookup: for each date in ref_dates, the position of the
    closest past (or contemporary) entry in the sorted `index` (O(log n) per date).
    Returns -1 where no past entry exists.
    """
    idx_vals, _ = _date_values(index)
    ref_vals = _as_index_values(ref_dates, idx_vals)
    return np.searchsorted(idx_vals, ref_vals, side='right') - 1

def closest_past_date(list_date, base_date, cutoff=0, strict=False):
    """
    list_date: sorted collection of dates to compare (e.g. a pandas DatetimeIndex).
    base_date: reference date to compare to for closest match.
    cutoff: cutoff index to reduce search array (search is performed on list_date[cutoff:]).
    strict: if True, only dates strictly before base_date are considered.

    Returns the closest past (or contemporary, if strict=False) date and its
    integer position in list_date. Implemented with binary search (O(log n)).
    """
    assert type(strict) is bool, "strict must be a boolean"
    vals, cast = _date_values(list_date)
    base = cast(base_date)

    side = 'left' if strict else 'right'
    j = int(np.searchsorted(vals[cutoff:], base, side=side)) - 1
    if j < 0:
        raise ValueError(f"No past date found at base_date {base_date} with cutoff {cutoff}")
    i = j + cutoff
    return list_date[i], i

def closest_future_date(list_date, base_date, cutoff=None, strict=False):
    """
    list_date: sorted collection of dates to compare (e.g. a pandas DatetimeIndex).
    base_date: reference date to compare to for closest match.
    cutoff: cutoff index to reduce search array (search is performed on list_date[:cutoff]).
    strict: if True, only dates strictly after base_date are considered.

    Returns the closest future (or contemporary, if strict=False) date and its
    integer position in list_date. Implemented with binary search (O(log n)).
    """
    assert type(strict) is bool, "strict must be a boolean"
    vals, cast = _date_values(list_date)
    base = cast(base_date)

    hi = len(vals) if cutoff is None else int(cutoff)
    side = 'right' if strict else 'left'
    j = int(np.searchsorted(vals[:hi], base, side=side))
    if j >= hi:
        raise ValueError(f"No future date found at base_date {base_date} with cutoff {cutoff}")
    return list_date[j], j

def pd_infer_periods(freq, periods=10**3, scale=100):
    """
    freq : str pandas frequency alias.
    periods : numeric, given freq, should create many years. 
    scale: scale of years to group by (century = 100).
    """
    # while True:
    #     try:
    #         s = pd.Series(data=pd.date_range('1970-01-01', freq=freq, periods=periods))
    #         break
    #     # reduce periods if too large
    #     except (pd.errors.OutOfBoundsDatetime, OverflowError, ValueError): 
    #         periods = periods / 10
    # return s.groupby(s.dt.year // scale * scale).size().value_counts().index[0]
    # NOTE: the above is too convoluted, use diffs 
    while True:
        try:
            # 3 points are enough to infer the (constant) period
            test_series = pd.Series(data=pd.date_range('1970-01-01', freq=freq, periods=min(3, int(periods))))
            break
        # reduce periods if too large
        except (pd.errors.OutOfBoundsDatetime, OverflowError, ValueError, TypeError):
            periods = max(1, int(periods / 10))
    return test_series.diff().max()

def pd_max_2freq(f1, f2):
    """
    Find the maximum frequency between two pandas freq strings.
    f1 : frequency 1, str pandas frequency alias.
    f2 : frequency 2, str pandas frequency alias.
    """
    p1 = pd_infer_periods(f1)
    p2 = pd_infer_periods(f2)
    return (f1 if p1 > p2 else f2)

def pd_max_freq(*freqs, **kwargs):
    """
    Find the maximum frequency in either a variable number of pandas frequency
    strings or a list/tuple of freq. strings.
    *freqs: arguments or list/tuple
    """
    return_index = False if not 'return_index' in kwargs.keys() else kwargs['return_index']
    assert type(return_index) is bool, "return_index must be a boolean"
    
    if len(freqs) == 1:
        freqs = freqs[0]
        assert len(freqs) > 0

    pmax = pd.Timedelta(days=1e5)
    fmax = None
    jmax = 0
    for j, f in enumerate(freqs):
        if not f is None:
            p = pd_infer_periods(f)
            if p < pmax:
                pmax = p
                fmax = f
                jmax = j

    if return_index:
        return jmax
    return fmax

def pd_max_freq_dates(*dates, **kwargs):
    """
    Find the dates (index) associated to the maximum frequency in either a 
    variable number of pandas frequency strings or a list/tuple of freq. strings.
    *dates: arguments or list/tuple
    """
    return_index = False if not 'return_index' in kwargs.keys() else kwargs['return_index']
    assert type(return_index) is bool, "return_index must be a boolean"
    
    if len(dates) == 1:
        dates = dates[0]
        assert len(dates) > 0

    pmax = pd.Timedelta(days=1e5)
    # fmax = None
    dmax = None
    jmax = 0
    for j, d in enumerate(dates):
        if not d is None:
            f = pd.infer_freq(d)
            p = pd_infer_periods(f)
            if p < pmax:
                pmax = p
                # fmax = f
                dmax = d
                jmax = j

    if return_index:
        return jmax
    return dmax

def pd_min_freq_dates(*dates, **kwargs):
    """
    Find the dates (index) associated to the minimum frequency in either a 
    variable number of pandas frequency strings or a list/tuple of freq. strings.
    *dates: arguments or list/tuple
    """
    return_index = False if not 'return_index' in kwargs.keys() else kwargs['return_index']
    assert type(return_index) is bool, "return_index must be a boolean"
    
    if len(dates) == 1:
        dates = dates[0]
        assert len(dates) > 0

    pmin = pd.Timedelta(microseconds=1)
    # fmin = None
    dmin = None
    jmin = 0
    for j, d in enumerate(dates):
        if not d is None:
            f = pd.infer_freq(d)
            p = pd_infer_periods(f)
            if p > pmin:
                pmin = p
                # fmin = f
                dmin = d
                jmin = j
                
    if return_index:
        return jmin
    return dmin