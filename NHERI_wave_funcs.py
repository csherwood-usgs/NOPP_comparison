"""
NHERI_wave_funcs.py
csherwood@usgs.gov, 2026-11-03, generated with Claude Opus 5.5

Step 4 of NHERI RAPID wave-gauge processing: 1-D spectral wave statistics from the
4 Hz water-pressure series written by NHERI_funcs.process_gauge / write_csv.

Strategy
    Water depth changes through the storm, so spectra are computed in short fixed-length
    windows (default 1024 s) centered on regularly spaced output times (default every 600 s).
    Within each window:
      - pressure (dbar) -> pressure head (m): p_h = p * 1e4 / (rho g)
      - Welch spectrum: Hann segments (default 256 s), 50% overlap, linear detrend per segment
        (removes the surge trend); dof ~ 36 K^2 / (19 K - 1) for K segments
        (Percival & Walden, 1993, Spectral Analysis for Physical Applications)
      - linear-theory pressure response with the window-mean depth:
            K_p(f) = cosh(k d_s) / cosh(k h),    S_eta = S_p / K_p^2
        h = total depth (depth above sensor + d_s), d_s = sensor height above bed,
        omega^2 = g k tanh(k h)
        The correction is applied only up to f_max, the lower of fmax_cap and the frequency
        where K_p falls to kp_min (Bishop & Donelan, 1987, Coastal Engineering 11, 309-328;
        Jones & Monismith, 2007, Limnol. Oceanogr. Methods 5, 317-327).
      - moments m_n = int f^n S_eta df over a sea-swell band [fmin, f_max] and an
        infragravity band [fig_min, fig_max]
            Hm0 = 4 sqrt(m0), Tm01 = m0/m1, Tm02 = sqrt(m0/m2), Tp = 1/f_peak
    Quality flags (bit values, summed):
        1  depth change over window |dh|/h_mean > dh_frac (default 0.1)
        2  window-mean depth above sensor < h_min (default 0.3 m): sensor dry or nearly so,
           linear theory doubtful (window skipped, stats NaN)
        4  fewer than min_valid (default 0.95) of the samples finite (window skipped, stats NaN)

Requires numpy, pandas, scipy, xarray (netCDF output).
"""
import numpy as np
import pandas as pd
import xarray as xr
from scipy.signal import welch

RHO = 1025.
G = 9.81
DBAR2PA = 1.e4


def read_4hz_csv(filename):
    """
    Read a *_4Hz.csv from NHERI_funcs.write_csv.
    Returns (df indexed by time, meta dict from the '#' header lines; values are strings).
    """
    meta = {}
    with open(filename) as f:
        for line in f:
            if not line.startswith('#'):
                break
            k, v = line[1:].split(':', 1)
            meta[k.strip()] = v.strip()
    df = pd.read_csv(filename, comment='#', parse_dates=['time'], index_col='time')
    return df, meta


def wavenumber(f, h, g=G):
    """
    Wavenumber k (rad/m) from omega^2 = g k tanh(k h) for frequency f (Hz) and depth h (m).
    Starts from the Eckart (1952) approximation and applies Newton iterations.
    """
    w = 2 * np.pi * np.asarray(f, float)
    k = w**2 / (g * np.sqrt(np.tanh(w**2 * h / g)))
    for _ in range(5):
        th = np.tanh(k * h)
        fk = g * k * th - w**2
        dfk = g * th + g * k * h * (1 - th**2)
        k = k - fk / dfk
    return k


def pressure_response(f, h, d_s=0., g=G):
    """K_p(f) = cosh(k d_s)/cosh(k h); h = total depth (m), d_s = sensor height above bed (m)."""
    k = wavenumber(f, h, g)
    return np.cosh(k * d_s) / np.cosh(k * h)


def welch_dof(nseg):
    """Equivalent degrees of freedom for Hann-window Welch estimates with 50% overlap."""
    return 36. * nseg**2 / (19. * nseg - 1.)


def window_stats(f, Sp, h_s, d_s=0., fmin=0.04, fmax_cap=0.5, kp_min=0.1,
                 fig_min=0.005, fig_max=0.04, g=G):
    """
    Wave statistics from one pressure-head spectrum.

    f, Sp : frequency (Hz) and pressure-head spectrum (m^2/Hz)
    h_s   : mean depth above sensor (m); total depth h = h_s + d_s
    Returns (dict of statistics, S_eta) where S_eta is NaN above f_max.
    """
    h = h_s + d_s
    kp = pressure_response(np.maximum(f, 1e-6), h, d_s, g)
    bad = (kp < kp_min) & (f > fmin)
    fmax = min(fmax_cap, f[bad][0]) if bad.any() else fmax_cap
    Se = np.where(f <= fmax, Sp / kp**2, np.nan)
    df = f[1] - f[0]

    ss = (f >= fmin) & (f <= fmax)
    m0, m1, m2 = [np.sum(f[ss]**n * Se[ss]) * df for n in (0, 1, 2)]
    ig = (f >= fig_min) & (f < fig_max)
    ipk = np.argmax(np.where(ss, Se, -1.))
    st = {'Hm0': 4 * np.sqrt(m0), 'Tp': 1. / f[ipk], 'Tm01': m0 / m1, 'Tm02': np.sqrt(m0 / m2),
          'Hm0_ig': 4 * np.sqrt(np.sum(Se[ig]) * df), 'fmax': fmax}
    return st, Se


def wave_stats_series(p_water, d_s=0., z_sensor=np.nan, window=1024., step=600., seg=256.,
                      fmin=0.04, fmax_cap=0.5, kp_min=0.1, fig_min=0.005, fig_max=0.04,
                      dh_frac=0.1, h_min=0.3, min_valid=0.95, rho=RHO, g=G):
    """
    Sliding-window spectral wave statistics for one gauge.

    p_water  : Series of water pressure (dbar) on a uniform time index (e.g., 4 Hz)
    d_s      : sensor height above bed (m); 0 assumes the sensor is on the bed
    z_sensor : sensor elevation (m NAVD88) for window-mean eta; NaN if unknown
    window, step, seg : window length, output spacing, Welch segment length (s)

    Window centers are on multiples of step. Windows with fewer than min_valid finite
    samples are skipped (stats NaN, flag 4); otherwise short NaN runs are interpolated.

    Returns
        stats : DataFrame indexed by window-center time
        ds    : xarray Dataset with S_eta(time, freq) (m^2/Hz) and K_p(time, freq)
    """
    dt = (p_water.index[1] - p_water.index[0]).total_seconds()
    nwin, nseg = int(round(window / dt)), int(round(seg / dt))
    ph = p_water.to_numpy() * DBAR2PA / (rho * g)
    t = p_water.index
    half = pd.Timedelta(seconds=window / 2)
    tc = pd.date_range((t[0] + half).ceil(f'{int(step)}s'), t[-1] - half, freq=f'{int(step)}s')
    i0 = np.searchsorted(t, tc - pd.Timedelta(seconds=window / 2))
    f = np.fft.rfftfreq(nseg, dt)
    K = int((nwin - nseg) // (nseg // 2) + 1)

    rows, S_all, Kp_all = [], np.full((len(tc), len(f)), np.nan), np.full((len(tc), len(f)), np.nan)
    for j, (tcj, i) in enumerate(zip(tc, i0)):
        x = ph[i:i + nwin]
        good = np.isfinite(x)
        row = {'time': tcj, 'valid_frac': good.mean()}
        if good.mean() < min_valid:
            row['flag'] = 4
            rows.append(row)
            continue
        x = pd.Series(x).interpolate(limit_direction='both').to_numpy()
        h_s = x.mean()
        if h_s < h_min:  # dry or nearly dry: skip (also avoids h <= 0 in the dispersion relation)
            row.update({'depth_m': h_s, 'eta_navd88_m': z_sensor + h_s, 'flag': 2})
            rows.append(row)
            continue
        slope = np.polyfit(np.arange(nwin) * dt, x, 1)[0]
        dh = abs(slope) * window / h_s
        fr, Sp = welch(x, fs=1 / dt, window='hann', nperseg=nseg, noverlap=nseg // 2,
                       detrend='linear')
        st, Se = window_stats(fr, Sp, h_s, d_s, fmin, fmax_cap, kp_min, fig_min, fig_max, g)
        S_all[j], Kp_all[j] = Se, pressure_response(np.maximum(fr, 1e-6), h_s + d_s, d_s, g)
        row.update({'depth_m': h_s, 'eta_navd88_m': z_sensor + h_s, 'dh_frac': dh, **st,
                    'dof': welch_dof(K), 'flag': int(dh > dh_frac)})
        rows.append(row)

    stats = pd.DataFrame(rows).set_index('time')
    ds = xr.Dataset({'S_eta': (('time', 'freq'), S_all, {'units': 'm2 Hz-1',
                                                       'long_name': 'sea-surface elevation spectrum'}),
                     'K_p': (('time', 'freq'), Kp_all, {'long_name': 'pressure response factor'})},
                    coords={'time': tc, 'freq': ('freq', f, {'units': 'Hz'})})
    return stats, ds


def plot_wave_stats(stats, ds, p_water, label, figfile, z_sensor=np.nan, rho=RHO, g=G):
    """
    Four-panel figure for one gauge:
        a  4 Hz water level (m NAVD88, or depth above sensor (m) if z_sensor is NaN) and window means
        b  spectrogram log10 S_eta (m2/Hz)
        c  Hm0 sea-swell and infragravity (flagged windows as open symbols)
        d  Tp, Tm01, Tm02
    """
    import matplotlib.pyplot as plt
    y = p_water * DBAR2PA / (rho * g) + (0. if np.isnan(z_sensor) else z_sensor)
    ym = stats['depth_m'] + (0. if np.isnan(z_sensor) else z_sensor)
    ylab = 'Depth above sensor (m)' if np.isnan(z_sensor) else 'Water level (m NAVD88)'
    ok = stats['flag'] == 0

    fig, ax = plt.subplots(4, 1, figsize=(10, 11), sharex=True)
    ax[0].plot(y.index, y, lw=0.3, c='0.6')
    ax[0].plot(stats.index, ym, '.-', c='k', lw=1, ms=3)
    ax[0].set_ylabel(ylab)
    ax[0].set_title(label)

    with np.errstate(divide='ignore', invalid='ignore'):
        lS = np.log10(ds['S_eta'].values.T)
    pc = ax[1].pcolormesh(stats.index, ds['freq'].values, lS, shading='nearest',
                          cmap='viridis', vmin=-4, vmax=0)
    ax[1].plot(stats.index, stats['fmax'], c='w', lw=1)
    ax[1].set_ylim(0, 0.5)
    ax[1].set_ylabel('Frequency (Hz)')
    cax = ax[1].inset_axes([0.80, 0.90, 0.18, 0.05])  # colorbar inside panel keeps widths equal
    cb = fig.colorbar(pc, cax=cax, orientation='horizontal')
    cb.set_label('log$_{10}$ $S_\\eta$ (m$^2$/Hz)', color='w', fontsize=8)
    cb.ax.tick_params(colors='w', labelsize=7)

    for v, c, lab in [('Hm0', 'k', '$H_{m0}$'), ('Hm0_ig', 'C0', '$H_{m0,IG}$')]:
        ax[2].plot(stats.index[ok], stats[v][ok], 'o', c=c, ms=3, label=lab)
        ax[2].plot(stats.index[~ok], stats[v][~ok], 'o', mfc='none', c=c, ms=3)
    ax[2].set_ylabel('Wave height (m)')
    ax[2].legend(loc='upper right')

    for v, c, lab in [('Tp', 'k', '$T_p$'), ('Tm01', 'C1', '$T_{m01}$'), ('Tm02', 'C0', '$T_{m02}$')]:
        ax[3].plot(stats.index, stats[v], '.', c=c, ms=4, label=lab)
    ax[3].set_ylabel('Period (s)')
    ax[3].legend(loc='upper right')

    for a, l in zip(ax, 'abcd'):
        a.text(0.01, 0.97, l, transform=a.transAxes, va='top', ha='left',
               color='w' if l == 'b' else 'k')
        a.tick_params(labelbottom=True)
    fig.tight_layout()
    fig.savefig(figfile, dpi=200)
    return fig
