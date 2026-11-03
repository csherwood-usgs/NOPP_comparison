"""
NHERI_funcs.py
csherwood@usgs.gov, 2026-11-03, generated with Claude Opus 5.5

Helper routines for NHERI RAPID wave-gauge (pressure) records from Cedar Key, FL,
Hurricane Helene (2024).

The RAPID loggers were set to sample at 16 Hz but could not keep up, so many
1-s intervals contain fewer than 16 samples. Each sample carries only an
integer-second time stamp.

Processing steps
    1) read_rwg_csv, fix_timing  - assign sub-second times by spreading the n samples
                                   logged in each second uniformly over that second
       bin_resample              - block-average onto a uniform 4 Hz grid
    2) read_met_csv, interp_to   - subtract NOAA CO-OPS atmospheric pressure
       water_level               - hydrostatic depth above sensor, and m NAVD88 when
                                   the sensor elevation is known
    3) write_csv                 - water-level / pressure time series with header metadata
    process_gauge wraps steps 1-3 for one gauge; plot_gauge makes a diagnostic figure.

Units: raw pressure (mbar) is converted to dbar (1 dbar = 100 mbar = 1e4 Pa).
Times are naive UTC (RAPID time stamps assumed GMT, as are CO-OPS "Time (GMT)").
"""
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RHO = 1025.     # seawater density (kg/m3)
G = 9.81        # gravitational acceleration (m/s2)
DBAR2PA = 1.e4  # Pa per dbar
_T_REF = pd.Timestamp('2000-01-01')


def _sec(t):
    """Seconds since 2000-01-01 for a DatetimeIndex or datetime Series (unit-safe)."""
    return np.asarray((pd.DatetimeIndex(t) - _T_REF).total_seconds())


# ---------------------------------------------------------------- step 1: timing
def read_rwg_csv(filename):
    """
    Read a RAPID *_Data.CSV file (columns: date, time, pressure; leading spaces).

    Returns DataFrame with
        tsec : integer-second time stamp (naive UTC)
        p    : absolute pressure (mbar)
    """
    df = pd.read_csv(filename, skipinitialspace=True)
    df['tsec'] = pd.to_datetime(df['date'] + ' ' + df['time'], format='%Y/%m/%d %H:%M:%S')
    return df[['tsec', 'pressure']].rename(columns={'pressure': 'p'})


def fix_timing(df, center=True):
    """
    Spread the samples logged within each second uniformly over that second.

    Sample j (0..n-1) of the n samples stamped with second tsec is placed at
        t = tsec + (j + 1/2)/n    (center=True, default)
        t = tsec + j/n            (center=False, as in the original notebook)
    Centering bounds the placement error at 1/(2n) s if samples are evenly spaced, and
    roughly halves the worst-case error if the dropped samples are clustered.

    Seconds are identified by changes in tsec (run-length), so a second that repeats
    after a clock reset is not merged with an earlier one.

    Adds columns n (samples in that second) and time (corrected time).
    """
    sid = df['tsec'].ne(df['tsec'].shift()).cumsum()
    g = df.groupby(sid)['p']
    j = g.cumcount().to_numpy()
    n = g.transform('size').to_numpy()
    df = df.copy()
    df['n'] = n
    df['time'] = df['tsec'] + pd.to_timedelta((j + 0.5 * center) / n, unit='s')
    return df


def second_counts(df):
    """
    One row per logged second: tsec, n (samples in that second), and gap_s
    (seconds since the previous logged second; > 1 means whole seconds are missing).
    """
    sc = df.loc[df['tsec'].ne(df['tsec'].shift()), ['tsec', 'n']].reset_index(drop=True)
    sc['gap_s'] = sc['tsec'].diff().dt.total_seconds()
    return sc


def bin_resample(time, p, dt=0.25, max_gap=1.0):
    """
    Block-average irregularly timed samples onto a uniform grid.

    Grid times are t_k = t0 + k*dt, with t0 the first time floored to the whole second.
    Sample i goes to bin k = round((t_i - t0)/dt), so each bin is centered on t_k and
    is dt wide. This is a boxcar (moving-average) low-pass filter followed by decimation.
    Its amplitude response is |H(f)| = |sinc(f*dt)| (numpy sinc), e.g. 0.991 at
    0.3 Hz and 0.974 at 0.5 Hz for dt = 0.25 s.

    Empty bins in gaps <= max_gap (s) are filled by linear interpolation. Longer gaps
    are left as NaN.

    Returns DataFrame indexed by time with columns p (bin mean) and nbin (samples per bin).
    """
    t0 = pd.Timestamp(time.iloc[0]).floor('s')
    k = np.round((_sec(time) - _sec([t0])[0]) / dt).astype(int)
    cnt = np.bincount(k)
    with np.errstate(invalid='ignore', divide='ignore'):
        pb = np.bincount(k, weights=np.asarray(p, float)) / cnt
    # fill only NaN runs no longer than max_gap
    isn = np.isnan(pb)
    runlen = pd.Series(isn).groupby(np.cumsum(~isn)).transform('sum').to_numpy()
    fill = isn & (runlen <= int(round(max_gap / dt)))
    pi = pd.Series(pb).interpolate(limit_area='inside').to_numpy()
    pb[fill] = pi[fill]
    tg = t0 + pd.to_timedelta(np.arange(len(cnt)) * dt, unit='s')
    return pd.DataFrame({'p': pb, 'nbin': cnt}, index=pd.DatetimeIndex(tg, name='time'))


# ---------------------------------------------------------------- step 2: atmosphere, datum
def read_met_csv(filename):
    """
    Read a NOAA CO-OPS met CSV ("Date","Time (GMT)",...,"Baro (mb)",...).
    Missing values ('-') become NaN.

    Returns Series p_atm (dbar) indexed by time (naive UTC).
    """
    df = pd.read_csv(filename, na_values='-')
    t = pd.to_datetime(df['Date'] + ' ' + df['Time (GMT)'], format='%Y/%m/%d %H:%M')
    return pd.Series(df['Baro (mb)'].to_numpy() / 100., index=pd.DatetimeIndex(t, name='time'),
                     name='p_atm')


def interp_to(series, time):
    """Linearly interpolate a time-indexed Series onto DatetimeIndex time (NaN outside its range)."""
    s = series.dropna()
    return np.interp(_sec(time), _sec(s.index), s.to_numpy(), left=np.nan, right=np.nan)


def water_level(p_water, z_sensor=np.nan, rho=RHO, g=G, dry_thresh=0.01):
    """
    Hydrostatic water depth above the sensor and water-surface elevation.

        h   = p_w * 1e4 / (rho * g)       (m above sensor; p_w in dbar)
        eta = z_sensor + h                (m NAVD88 when z_sensor is m NAVD88)

    Where p_w < dry_thresh (dbar, default 0.01 dbar, about 1 cm) the sensor is treated
    as dry and h and eta are NaN, because the water level below the sensor is unknown.
    This is the static (mean) level; the dynamic pressure-response correction for waves
    belongs in the wave-statistics step.
    """
    p_water = np.asarray(p_water, float)
    h = np.where(p_water >= dry_thresh, p_water * DBAR2PA / (rho * g), np.nan)
    return h, z_sensor + h


# ---------------------------------------------------------------- gauge metadata
def file_stem(filename):
    """'2024-Sept-30_RAPID-WG01_Data.CSV' -> '2024-Sept-30_RAPID-WG01' (used for output names)."""
    return re.sub(r'_Data$', '', os.path.splitext(os.path.basename(filename))[0])


def gauge_label(filename):
    """Summary-table label for a RAPID file: '..._RAPID-WG01_Data.CSV' -> 'WG-1'."""
    num = int(re.search(r'WG-?(\d+)', os.path.basename(filename)).group(1))
    return f'WG-{num}'


def read_gauge_table(filename):
    """
    Read the summary table (Helene-wavegages-prelim_table_edited_CRS.csv), keeping RAPID
    wave gages, indexed by 'Label' (e.g., 'WG-1'). 'Long' in the table is degrees W
    (positive), so a signed column 'lon' = -Long is added.
    """
    df = pd.read_csv(filename)
    df = df[df['Sensor type'].str.startswith('RAPID', na=False)].copy()
    df['Label'] = df['Label'].str.strip()
    df['lon'] = -df['Long'].astype(float)
    return df.set_index('Label')


# ---------------------------------------------------------------- step 3: output
def write_csv(out, filename, meta):
    """
    Write the processed time series to CSV, preceded by '#' metadata lines
    (read back with pd.read_csv(filename, comment='#', parse_dates=['time'])).
    """
    with open(filename, 'w', newline='') as f:
        for k, v in meta.items():
            f.write(f'# {k}: {v}\n')
        out.to_csv(f, float_format='%.4f', date_format='%Y-%m-%d %H:%M:%S.%f')


def process_gauge(data_file, gauge_table, p_atm, dt=0.25, max_gap=1.0, center=True,
                  rho=RHO, g=G, dry_thresh=0.01):
    """
    Steps 1-3 for one RAPID gauge.

    data_file   : path to *_Data.CSV
    gauge_table : DataFrame from read_gauge_table
    p_atm       : Series from read_met_csv (dbar)

    Returns
        out  : DataFrame on the uniform dt grid with p_raw_dbar, p_atm_dbar, p_water_dbar,
               nbin, and, if 'Corrected Elevation (NAVD88) (m)' is given, depth_m and
               eta_navd88_m
        raw  : timing-corrected raw samples (tsec, p, n, time)
        sc   : per-second sample counts (second_counts)
        meta : dict of metadata for write_csv
    """
    label = gauge_label(data_file)
    info = gauge_table.loc[label]
    z = float(info['Corrected Elevation (NAVD88) (m)'])  # NaN if blank

    raw = fix_timing(read_rwg_csv(data_file), center=center)
    sc = second_counts(raw)
    rs = bin_resample(raw['time'], raw['p'] / 100., dt=dt, max_gap=max_gap)

    out = pd.DataFrame(index=rs.index)
    out['p_raw_dbar'] = rs['p']
    out['p_atm_dbar'] = interp_to(p_atm, rs.index)
    out['p_water_dbar'] = out['p_raw_dbar'] - out['p_atm_dbar']
    out['nbin'] = rs['nbin']
    if np.isfinite(z):
        out['depth_m'], out['eta_navd88_m'] = water_level(out['p_water_dbar'], z, rho, g, dry_thresh)

    meta = {'gauge': label, 'location': info['Location Label'],
            'lat': info['Lat'], 'lon': info['lon'],
            'sensor_elevation_navd88_m': z if np.isfinite(z) else 'not available (p_water_dbar is dbar above sensor)',
            'source_file': os.path.basename(data_file),
            'sample_interval_s': dt, 'rho_kg_m3': rho, 'g_m_s2': g, 'dry_thresh_dbar': dry_thresh,
            'time': 'UTC; bin centers of dt-wide block averages',
            'processing': 'samples spread uniformly within each logged second, block-averaged to dt, '
                          'atmospheric pressure (NOAA CO-OPS 8727520) linearly interpolated and subtracted',
            'atm_coverage': f"{np.isfinite(out['p_atm_dbar']).mean():.3f} (fraction of record with p_atm)",
            'created': f'{pd.Timestamp.now():%Y-%m-%d} with NHERI_funcs.py'}
    return out, raw, sc, meta


# ---------------------------------------------------------------- diagnostics
def plot_gauge(out, raw, sc, label, figfile, zoom=None):
    """
    Three-panel diagnostic figure:
        a  samples per logged second vs time
        b  water level (m NAVD88) or water pressure (dbar) for the full record
        c  zoom (zoom=(start, end) strings) showing timing-corrected raw samples and the 4 Hz series
    """
    yv, ylab = (('eta_navd88_m', 'Water level (m NAVD88)') if 'eta_navd88_m' in out
                else ('p_water_dbar', 'Water pressure (dbar)'))
    if zoom is None:
        tz = out[yv].idxmax()
        zoom = (tz - pd.Timedelta('60s'), tz + pd.Timedelta('60s'))
    t1, t2 = pd.Timestamp(zoom[0]), pd.Timestamp(zoom[1])

    fig, ax = plt.subplots(3, 1, figsize=(10, 9))
    ax[0].plot(sc['tsec'], sc['n'], '.', ms=1, c='k')
    ax[0].set_ylabel('Samples per second')
    ax[0].set_title(label)

    ax[1].plot(out.index, out[yv], lw=0.5, c='k')
    ax[1].axvspan(t1, t2, color='C1', alpha=0.4)
    ax[1].set_ylabel(ylab)

    r = raw[(raw['time'] >= t1) & (raw['time'] <= t2)]
    o = out[t1:t2]
    ax[2].plot(r['time'], r['p'] / 100. - o['p_atm_dbar'].mean(), '.', ms=2, c='gray',
               label='Raw, timing corrected')
    ax[2].plot(o.index, o['p_water_dbar'], '-', lw=1, c='C0', label='4 Hz block mean')
    ax[2].set_ylabel('Water pressure (dbar)')
    ax[2].legend(loc='upper right')

    for a, l in zip(ax, 'abc'):
        a.text(0.01, 0.97, l, transform=a.transAxes, va='top', ha='left')
    fig.tight_layout()
    fig.savefig(figfile, dpi=200)
    return fig
