from pathlib import Path
from datetime import datetime, timezone
import shutil
import os

# --- Config (your files) ---
datadir = Path(r"F:\crs\proj\2025_NOPP_comparison\helene_adcirc_model_results\bulk_wave_stats")
fnames  = [
    "allnodes_direction_ts_swan_DIR_63.nc",
    "allnodes_sig_waveheight_ts_swan_HS_63.nc",
    "allnodes_TPSperiod_ts_swan_TPS_63.nc",
]

OLD_UNITS = "seconds since 2022-09-13 00:00:00"
NEW_UNITS = "seconds since 2024-09-13 00:00:00"
NEW_BASE  = "2024-09-13 00:00:00"  # optional companion attribute

def edit_in_place_with_netcdf4(path: Path) -> None:
    """Edit attributes in-place with netCDF4; raise on failure."""
    from netCDF4 import Dataset  # import here so we can run even if missing
    with Dataset(str(path), "r+") as ds:
        # find time var
        tname = next((nm for nm in ("time","Time","TIME") if nm in ds.variables), None)
        if tname is None:
            raise KeyError("No variable named 'time' (or Time/TIME) found.")
        tvar = ds.variables[tname]

        # update attrs
        tvar.setncattr("units", NEW_UNITS)
        tvar.setncattr("base_date", NEW_BASE)

        # append to global history
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        note = f"{now_utc} - corrected time origin from '{OLD_UNITS}' to '{NEW_UNITS}'."
        prev = getattr(ds, "history", "")
        ds.history = (prev + "\n" + note) if prev else note

def rewrite_with_xarray(path: Path) -> None:
    """Open without decoding, edit attrs, write new file and replace original."""
    import xarray as xr

    tmp = path.with_suffix(".tmp.nc")
    # open without decoding times so we only change attrs, not values
    ds = xr.open_dataset(path, decode_times=False, engine="netcdf4")

    # find time var
    tname = next((nm for nm in ("time","Time","TIME") if nm in ds.variables), None)
    if tname is None:
        raise KeyError("No variable named 'time' (or Time/TIME) found.")

    # edit attrs
    v = ds[tname]
    v.attrs = dict(v.attrs)  # make mutable copy
    v.attrs["units"] = NEW_UNITS
    v.attrs["base_date"] = NEW_BASE

    # append to global history
    hist = ds.attrs.get("history", "")
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    note = f"{now_utc} - corrected time origin from '{OLD_UNITS}' to '{NEW_UNITS}'."
    ds.attrs["history"] = (hist + "\n" + note) if hist else note

    # write a new file (uses netcdf4 engine; add compression if you like)
    ds.to_netcdf(tmp, engine="netcdf4")
    ds.close()

    # replace original atomically
    os.replace(tmp, path)

for fname in fnames:
    fpath  = datadir / fname
    backup = datadir / f"{fpath.stem}_copy.nc"

    # backup first
    shutil.copy2(fpath, backup)
    print(f"Backup written to: {backup}")

    # try in-place edit; on failure, rewrite with xarray
    try:
        edit_in_place_with_netcdf4(fpath)
        print(f"[netCDF4 in-place] Updated: {fpath.name}")
    except Exception as e:
        print(f"[netCDF4 in-place] Failed: {e}\n-> Falling back to xarray rewrite...")
        rewrite_with_xarray(fpath)
        print(f"[xarray rewrite] Updated: {fpath.name}")

    # quick verification (optional)
    try:
        import xarray as xr
        ds = xr.open_dataset(fpath, decode_times=True)
        tname = next((nm for nm in ("time","Time","TIME") if nm in ds.variables), "time")
        print("Decoded first 3 times:", ds[tname].values[:3])
        print("History tail:", ds.attrs.get("history","").splitlines()[-1])
        ds.close()
    except Exception as e:
        print("Verification skipped/failed:", e)

print("Done.")
