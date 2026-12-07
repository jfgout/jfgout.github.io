#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tnotrack.py - recovery manager for the DECam TNO candidates
(Hugging Face dataset huangzs/decam-tno-candidates).

What it does
  * downloads every candidate's astrometry (ADES PSV) and the team's orbit files
  * fits its own orbits (N-body: Sun + Jupiter/Saturn/Uranus/Neptune, light-time,
    topocentric observer, outlier rejection, covariance) including YOUR network's
    measurements once you import them
  * ephemerides with 1-sigma uncertainty ellipses for any MPC observatory code
  * night planner: ranks candidates for a site and date (altitude, darkness,
    magnitude vs. your limit, uncertainty vs. field of view, Moon, recovery status)
  * a recovery log: who tried/detected/measured/reported which object, and when
  * a static HTML progress report that opens with the most promising candidates
  * a graphical interface (`gui`): pick a station and night, see the ranked
    candidates, progress, details, and log observations with a click

Requirements: Python 3.9+, numpy, scipy.  Optional: pyerfa (`pip install pyerfa`)
gives a more accurate Earth/planet ephemeris (km-level instead of ~thousands of km);
strongly recommended when you fit orbits with your own sub-arcsecond astrometry.

Quick start
  python tnotrack.py sync                 # download the dataset into ./tnotrack_data
  python tnotrack.py obscodes             # download the MPC observatory-code list
  python tnotrack.py fit --all            # fit orbits (a few minutes)
  python tnotrack.py station add W05 --lim-mag 22.5 --fov 25 --min-alt 25
  python tnotrack.py plan --site W05      # tonight's best candidates
  python tnotrack.py ephem C504 --site W05 --days 30
  python tnotrack.py log add C504 --site W05 --observer "Your Name" --status detected
  python tnotrack.py import my_astrometry.psv      # ADES PSV/XML or MPC 80-column
  python tnotrack.py report --out progress.html
  python tnotrack.py gui                  # graphical interface in your browser
Run `python tnotrack.py -h` or `python tnotrack.py <command> -h` for all options.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import io
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

try:  # optional, more accurate Earth & planets
    import erfa  # pyerfa
    HAVE_ERFA = True
except Exception:  # pragma: no cover
    erfa = None
    HAVE_ERFA = False

__version__ = "1.3"

HF_BASE = "https://huggingface.co/datasets/huangzs/decam-tno-candidates/resolve/main"
MPC_OBSCODES_URL = "https://minorplanetcenter.net/iau/lists/ObsCodes.html"

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
AU_KM = 149597870.7
C_AU_D = 299792.458 * 86400.0 / AU_KM          # speed of light, au/day
GM_SUN = 2.9591220828559115e-4                 # au^3/day^2
_MASS_RATIO = {"mercury": 6023597.4, "venus": 408523.72, "emb": 328900.56,
               "mars": 3098703.6, "jupiter": 1047.348644, "saturn": 3497.9018,
               "uranus": 22902.98, "neptune": 19412.26}
# inner planets are lumped into the Sun (they barely matter at 30-100 au)
GM_CENTRAL = GM_SUN * (1 + sum(1 / _MASS_RATIO[k] for k in ("mercury", "venus", "emb", "mars")))
GM_PLANETS = np.array([GM_SUN / _MASS_RATIO[k] for k in ("jupiter", "saturn", "uranus", "neptune")])
EARTH_MOON_RATIO = 81.30056
R_EARTH_AU = 6378.137 / AU_KM
ARCSEC = math.pi / 180 / 3600
DEG = math.pi / 180
EPS_J2000 = 23.4392911 * DEG
_CE, _SE = math.cos(EPS_J2000), math.sin(EPS_J2000)
R_ECL2EQ = np.array([[1, 0, 0], [0, _CE, -_SE], [0, _SE, _CE]])

# Default astrometric uncertainty (arcsec) when a measurement carries none
DEFAULT_SIGMA = {"W84": 0.15, "807": 0.15, "X05": 0.10, "I11": 0.15, "568": 0.15}
DEFAULT_SIGMA_OTHER = 0.5

# Planner score weights (edit to taste)
SCORE = dict(visibility=25, altitude=15, magnitude=20, short_arc=15, never_recovered=15,
             second_night=12, recently_done=-15, moon=-10, crowded=-5, big_uncertainty=-10,
             priority=20, assigned_here=15, assigned_elsewhere=-10)

# Approximate geodetic coordinates for a few stations, used only when the MPC
# observatory list has not been downloaded (a few km error is irrelevant at 40 au).
BUILTIN_SITES = {
    "500": ("Geocentric", None, None, None),
    "W05": ("Tree Gate Farm Observatory, Starkville", 33.34763, -88.73281, 100.0),
    "W84": ("Cerro Tololo-DECam", -30.16966, -70.80653, 2207.0),
    "807": ("Cerro Tololo Observatory, La Serena", -30.1690, -70.8040, 2200.0),
    "X05": ("Simonyi Survey Telescope, Rubin Observatory", -30.24463, -70.74942, 2647.0),
    "I11": ("Gemini South Observatory, Cerro Pachon", -30.24075, -70.73669, 2722.0),
    "568": ("Mauna Kea", 19.8261, -155.4700, 4100.0),
    "F51": ("Pan-STARRS 1, Haleakala", 20.7075, -156.2560, 3055.0),
    "695": ("Kitt Peak", 31.9583, -111.5967, 2096.0),
    "309": ("Cerro Paranal", -24.6275, -70.4044, 2635.0),
    "G96": ("Mt. Lemmon Survey", 32.4433, -110.7889, 2791.0),
}

LOG_STATUSES = ["planned", "attempted", "detected", "not_found", "measured", "reported", "weather"]


# ----------------------------------------------------------------------------
# Time scales
# ----------------------------------------------------------------------------
_LEAP_MJD = np.array([41317, 41499, 41683, 42048, 42413, 42778, 43144, 43509, 43874, 44239,
                      44786, 45151, 45516, 46247, 47161, 47892, 48257, 48804, 49169, 49534,
                      50083, 50630, 51179, 53736, 54832, 56109, 57204, 57754], float)
_LEAP_VAL = np.arange(10, 38, dtype=float)
MJD0 = dt.datetime(1858, 11, 17)


def tai_utc(mjd):
    mjd = np.asarray(mjd, float)
    idx = np.searchsorted(_LEAP_MJD, mjd, side="right") - 1
    return np.where(idx >= 0, _LEAP_VAL[np.clip(idx, 0, None)], 10.0)


def utc_to_tt(mjd_utc):
    mjd_utc = np.asarray(mjd_utc, float)
    return mjd_utc + (tai_utc(mjd_utc) + 32.184) / 86400.0


def tt_to_tdb(tt):
    g = np.radians(357.53 + 0.98560028 * (np.asarray(tt, float) - 51544.5))
    return tt + (0.001657 * np.sin(g) + 0.000014 * np.sin(2 * g)) / 86400.0


def utc_to_tdb(mjd_utc):
    return tt_to_tdb(utc_to_tt(mjd_utc))


def datetime_to_mjd(d: dt.datetime) -> float:
    if d.tzinfo is not None:
        d = d.astimezone(dt.timezone.utc).replace(tzinfo=None)
    return (d - MJD0).total_seconds() / 86400.0


def mjd_to_datetime(m: float) -> dt.datetime:
    return MJD0 + dt.timedelta(days=float(m))


_ISO_RE = re.compile(r"^\s*(\d{4})-(\d{1,2})-(\d{1,2})(?:[T ](\d{1,2})(?::(\d{1,2})(?::(\d{1,2}(?:\.\d*)?))?)?)?")


def iso_to_mjd(s: str) -> float:
    m = _ISO_RE.match(s)
    if not m:
        raise ValueError(f"cannot parse date/time '{s}'")
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    hh = int(m.group(4) or 0)
    mm = int(m.group(5) or 0)
    ss = float(m.group(6) or 0)
    return datetime_to_mjd(dt.datetime(y, mo, d)) + (hh * 3600 + mm * 60 + ss) / 86400.0


def mjd_to_iso(m: float, prec: int = 1, sep: str = "T", zulu: bool = True) -> str:
    d = mjd_to_datetime(round(float(m) * 86400 * 10 ** prec) / (86400 * 10 ** prec))
    s = d.strftime(f"%Y-%m-%d{sep}%H:%M:%S")
    if prec > 0:
        s += f"{d.microsecond / 1e6:.{prec}f}"[1:]
    return s + ("Z" if zulu else "")


def now_mjd() -> float:
    return datetime_to_mjd(dt.datetime.now(dt.timezone.utc))


def utc_iso_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ----------------------------------------------------------------------------
# Small geometry helpers
# ----------------------------------------------------------------------------
def wrap_pi(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def ecl_to_eq(v):
    return np.asarray(v) @ R_ECL2EQ.T


def eq_to_ecl(v):
    return np.asarray(v) @ R_ECL2EQ


def radec_to_vec(ra, dec):
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def vec_to_radec(v):
    v = np.asarray(v, float)
    r = np.linalg.norm(v, axis=-1)
    return np.arctan2(v[..., 1], v[..., 0]) % (2 * np.pi), np.arcsin(np.clip(v[..., 2] / r, -1, 1))


def gmst_rad(mjd_ut1):
    d = np.asarray(mjd_ut1, float) - 51544.5
    T = d / 36525.0
    g = 280.46061837 + 360.98564736629 * d + 0.000387933 * T * T - T ** 3 / 38710000.0
    return np.radians(g % 360.0)


def prec_matrix(mjd_tt):
    """IAU 1976 precession matrix, mean J2000 -> mean of date: v_date = P @ v_J2000."""
    T = (np.atleast_1d(np.asarray(mjd_tt, float)) - 51544.5) / 36525.0
    zeta = (2306.2181 * T + 0.30188 * T ** 2 + 0.017998 * T ** 3) * ARCSEC
    z = (2306.2181 * T + 1.09468 * T ** 2 + 0.018203 * T ** 3) * ARCSEC
    th = (2004.3109 * T - 0.42665 * T ** 2 - 0.041833 * T ** 3) * ARCSEC
    cz, sz, cZ, sZ, ct, st = np.cos(zeta), np.sin(zeta), np.cos(z), np.sin(z), np.cos(th), np.sin(th)
    P = np.empty(T.shape + (3, 3))
    P[..., 0, 0] = cz * cZ * ct - sz * sZ
    P[..., 0, 1] = -sz * cZ * ct - cz * sZ
    P[..., 0, 2] = -cZ * st
    P[..., 1, 0] = cz * sZ * ct + sz * cZ
    P[..., 1, 1] = -sz * sZ * ct + cz * cZ
    P[..., 1, 2] = -sZ * st
    P[..., 2, 0] = cz * st
    P[..., 2, 1] = -sz * st
    P[..., 2, 2] = ct
    return P


def j2000_to_date(v, mjd_tt):
    v = np.atleast_2d(v)
    P = prec_matrix(np.broadcast_to(np.atleast_1d(mjd_tt), (len(v),)))
    return np.einsum("nij,nj->ni", P, v)


def date_to_j2000(v, mjd_tt):
    v = np.atleast_2d(v)
    P = prec_matrix(np.broadcast_to(np.atleast_1d(mjd_tt), (len(v),)))
    return np.einsum("nji,nj->ni", P, v)


def galactic_latitude(ra_deg, dec_deg):
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    ag, dg = math.radians(192.85948), math.radians(27.12825)
    return np.degrees(np.arcsin(np.sin(dec) * math.sin(dg) + np.cos(dec) * math.cos(dg) * np.cos(ra - ag)))


def ra_hms(deg, prec=2, sep=" "):
    h = (float(deg) % 360) / 15.0
    tot = round(h * 3600 * 10 ** prec)
    hh, rem = divmod(tot, 3600 * 10 ** prec)
    mm, ss = divmod(rem, 60 * 10 ** prec)
    hh %= 24
    w = 3 + prec if prec else 2
    return f"{hh:02d}{sep}{mm:02d}{sep}{ss / 10 ** prec:0{w}.{prec}f}"


def dec_dms(deg, prec=1, sep=" "):
    sign = "-" if deg < 0 else "+"
    tot = round(abs(float(deg)) * 3600 * 10 ** prec)
    dd, rem = divmod(tot, 3600 * 10 ** prec)
    mm, ss = divmod(rem, 60 * 10 ** prec)
    w = 3 + prec if prec else 2
    return f"{sign}{dd:02d}{sep}{mm:02d}{sep}{ss / 10 ** prec:0{w}.{prec}f}"


def parse_sexa(s: str, hours: bool) -> float:
    s = s.strip()
    sign = -1.0 if s.startswith("-") else 1.0
    parts = [float(p) for p in re.split(r"[\s:]+", s.lstrip("+-")) if p]
    val = parts[0] + (parts[1] / 60 if len(parts) > 1 else 0) + (parts[2] / 3600 if len(parts) > 2 else 0)
    return sign * val * (15.0 if hours else 1.0)


# ----------------------------------------------------------------------------
# Observatories
# ----------------------------------------------------------------------------
class Site:
    """An observing site given by MPC-style parallax constants (east longitude, rho cos/sin phi')."""

    def __init__(self, code, name, lon_east, rho_cos, rho_sin, tz=None):
        self.code, self.name = code, name
        self.lon = float(lon_east) % 360.0
        self.rho_cos, self.rho_sin = float(rho_cos), float(rho_sin)
        geoc = math.atan2(self.rho_sin, self.rho_cos) if (self.rho_cos or self.rho_sin) else 0.0
        f = 1 / 298.257223563
        self.lat = math.degrees(math.atan(math.tan(geoc) / (1 - f) ** 2)) if abs(geoc) < 1.57 else math.degrees(geoc)
        self.tz = tz

    @classmethod
    def from_geodetic(cls, code, name, lat, lon, alt_m=0.0, tz=None):
        a, f = 6378137.0, 1 / 298.257223563
        phi = math.radians(lat)
        u = math.atan((1 - f) * math.tan(phi))
        rs = (1 - f) * math.sin(u) + alt_m / a * math.sin(phi)
        rc = math.cos(u) + alt_m / a * math.cos(phi)
        s = cls(code, name, lon, rc, rs, tz)
        s.lat = lat
        return s

    @property
    def lon_signed(self):
        return self.lon - 360.0 if self.lon > 180 else self.lon

    @property
    def tz_hours(self):
        return self.tz if self.tz is not None else round(self.lon_signed / 15.0)

    @property
    def geocentric(self):
        return self.rho_cos == 0 and self.rho_sin == 0

    def geo_pos(self, mjd_utc):
        """Geocentric position of the site (au, ICRS axes), shape (n,3)."""
        mjd_utc = np.atleast_1d(np.asarray(mjd_utc, float))
        if self.geocentric:
            return np.zeros((len(mjd_utc), 3))
        lst = gmst_rad(mjd_utc) + math.radians(self.lon)
        v = R_EARTH_AU * np.stack([self.rho_cos * np.cos(lst), self.rho_cos * np.sin(lst),
                                   np.full_like(lst, self.rho_sin)], -1)
        return date_to_j2000(v, utc_to_tt(mjd_utc))

    def lst(self, mjd_utc):
        return gmst_rad(mjd_utc) + math.radians(self.lon)

    def altitude(self, ra_deg, dec_deg, mjd_utc):
        """Altitude (deg) of J2000 positions.  ra/dec shape (k,), times (g,) -> (k,g)."""
        ra = np.atleast_1d(np.asarray(ra_deg, float))
        dec = np.atleast_1d(np.asarray(dec_deg, float))
        t = np.atleast_1d(np.asarray(mjd_utc, float))
        tmid = utc_to_tt(np.full(len(ra), t.mean()))
        vd = j2000_to_date(radec_to_vec(np.radians(ra), np.radians(dec)), tmid)
        rad, decd = vec_to_radec(vd)
        H = self.lst(t)[None, :] - rad[:, None]
        phi = math.radians(self.lat)
        s = math.sin(phi) * np.sin(decd)[:, None] + math.cos(phi) * np.cos(decd)[:, None] * np.cos(H)
        return np.degrees(np.arcsin(np.clip(s, -1, 1)))

    def __repr__(self):
        return f"Site({self.code} {self.name}, lon={self.lon:.4f}, lat~{self.lat:.4f})"


# ----------------------------------------------------------------------------
# Earth, planets, Moon
# ----------------------------------------------------------------------------
# Standish (JPL) Keplerian elements, valid 1800-2050: a, e, I, L, long.peri, long.node + rates/century
_STANDISH = {
    "emb": ([1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0],
            [0.00000562, -0.00004392, -0.01294668, 35999.37244981, 0.32327364, 0.0]),
    "jupiter": ([5.20288700, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909],
                [-0.00011607, -0.00013253, -0.00183714, 3034.74612775, 0.21252668, 0.20469106]),
    "saturn": ([9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448],
               [-0.00125060, -0.00050991, 0.00193609, 1222.49362201, -0.41897216, -0.28867794]),
    "uranus": ([19.18916464, 0.04725744, 0.77263783, 313.23810451, 170.95427630, 74.01692503],
               [-0.00196176, -0.00004397, -0.00242939, 428.48202785, 0.40805281, 0.04240589]),
    "neptune": ([30.06992276, 0.00859048, 1.77004347, -55.12002969, 44.96476227, 131.78422574],
                [0.00026291, 0.00005105, 0.00035372, 218.45945325, -0.32241464, -0.00508664]),
}


def kepler_E(M, e, n_iter=30):
    M = np.asarray(M, float)
    E = M + e * np.sin(M)
    for _ in range(n_iter):
        dE = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E = E - dE
        if np.all(np.abs(dE) < 1e-14):
            break
    return E


def _standish(body, mjd_tdb):
    T = (np.asarray(mjd_tdb, float) - 51544.5) / 36525.0
    el, rt = _STANDISH[body]
    a, e, I, L, wbar, Om = [el[k] + rt[k] * T for k in range(6)]
    I, L, wbar, Om = np.radians(I), np.radians(L), np.radians(wbar), np.radians(Om)
    w = wbar - Om
    M = wrap_pi(L - wbar)
    E = kepler_E(M, e)
    xp = a * (np.cos(E) - e)
    yp = a * np.sqrt(1 - e * e) * np.sin(E)
    cw, sw, cO, sO, cI, sI = np.cos(w), np.sin(w), np.cos(Om), np.sin(Om), np.cos(I), np.sin(I)
    x = (cw * cO - sw * sO * cI) * xp + (-sw * cO - cw * sO * cI) * yp
    y = (cw * sO + sw * cO * cI) * xp + (-sw * sO + cw * cO * cI) * yp
    z = (sw * sI) * xp + (cw * sI) * yp
    return ecl_to_eq(np.stack([x, y, z], -1))


def moon_geo(mjd_tdb):
    """Low-precision geocentric Moon (~0.3 deg), au, ICRS axes."""
    t = np.atleast_1d(np.asarray(mjd_tdb, float))
    T = (t - 51544.5) / 36525.0
    s = lambda x: np.sin(np.radians(x))
    c = lambda x: np.cos(np.radians(x))
    lam = (218.32 + 481267.881 * T + 6.29 * s(135.0 + 477198.87 * T) - 1.27 * s(259.3 - 413335.36 * T)
           + 0.66 * s(235.7 + 890534.22 * T) + 0.21 * s(269.9 + 954397.74 * T)
           - 0.19 * s(357.5 + 35999.05 * T) - 0.11 * s(186.5 + 966404.03 * T))
    bet = (5.13 * s(93.3 + 483202.02 * T) + 0.28 * s(228.2 + 960400.89 * T)
           - 0.28 * s(318.3 + 6003.15 * T) - 0.17 * s(217.6 - 407332.21 * T))
    par = (0.9508 + 0.0518 * c(135.0 + 477198.87 * T) + 0.0095 * c(259.3 - 413335.36 * T)
           + 0.0078 * c(235.7 + 890534.22 * T) + 0.0028 * c(269.9 + 954397.74 * T))
    r = R_EARTH_AU / s(par)
    lr, br = np.radians(lam), np.radians(bet)
    v = r[:, None] * np.stack([np.cos(br) * np.cos(lr), np.cos(br) * np.sin(lr), np.sin(br)], -1)
    eps = np.radians(23.439291 - 0.0130042 * T)
    ve = np.stack([v[:, 0], np.cos(eps) * v[:, 1] - np.sin(eps) * v[:, 2],
                   np.sin(eps) * v[:, 1] + np.cos(eps) * v[:, 2]], -1)
    return date_to_j2000(ve, t)


def _pv_pos(pv):
    pv = np.asarray(pv)
    if pv.dtype.names:
        return np.asarray(pv["p"], float)
    return np.asarray(pv, float)[..., 0, :]


_ERFA_CHECKED = False


def _check_erfa():
    """Disable pyerfa if its output disagrees grossly with the built-in theory (guards against API changes)."""
    global HAVE_ERFA, _ERFA_CHECKED
    if _ERFA_CHECKED or not HAVE_ERFA:
        return
    _ERFA_CHECKED = True
    t = np.array([61000.0, 61400.0])
    try:
        e1 = _pv_pos(erfa.epv00(2400000.5, t)[0])
        e0 = _standish("emb", t) - moon_geo(t) / (1.0 + EARTH_MOON_RATIO)
        p1 = []
        for k in (5, 6, 7, 8):
            res = erfa.plan94(2400000.5, t, k)
            p1.append(_pv_pos(res[0] if isinstance(res, tuple) else res))
        p0 = np.stack([_standish(b, t) for b in ("jupiter", "saturn", "uranus", "neptune")], 1)
        ok = e1.shape == (2, 3) and np.abs(e1 - e0).max() < 1e-3 and np.abs(np.stack(p1, 1) - p0).max() < 0.05
    except Exception as ex:  # pragma: no cover
        ok = False
    if not ok:
        print("warning: pyerfa results look wrong - using the built-in ephemeris instead", file=sys.stderr)
        HAVE_ERFA = False


def earth_helio(mjd_tdb):
    """Heliocentric Earth position (au, ICRS axes), shape (n,3)."""
    t = np.atleast_1d(np.asarray(mjd_tdb, float))
    _check_erfa()
    if HAVE_ERFA:
        res = erfa.epv00(2400000.5, t)
        return _pv_pos(res[0])
    return _standish("emb", t) - moon_geo(t) / (1.0 + EARTH_MOON_RATIO)


def planets_helio(mjd_tdb):
    """Heliocentric Jupiter, Saturn, Uranus, Neptune, shape (n,4,3)."""
    t = np.atleast_1d(np.asarray(mjd_tdb, float))
    _check_erfa()
    if HAVE_ERFA:
        out = []
        for k in (5, 6, 7, 8):
            res = erfa.plan94(2400000.5, t, k)
            if isinstance(res, tuple):
                res = res[0]
            out.append(_pv_pos(res))
        return np.stack(out, 1)
    return np.stack([_standish(b, t) for b in ("jupiter", "saturn", "uranus", "neptune")], 1)


def ephemeris_backend():
    _check_erfa()
    return "pyerfa (EPV00 + PLAN94)" if HAVE_ERFA else "built-in low precision (Standish elements; install pyerfa for better accuracy)"


class PlanetTable:
    """Cubic-spline table of planet positions, extended on demand."""

    def __init__(self, step=2.0):
        self.step, self.lo, self.hi, self.spl = step, None, None, None
        self.lock = threading.Lock()

    def ensure(self, tmin, tmax):
        with self.lock:
            if self.lo is not None and tmin >= self.lo + 5 and tmax <= self.hi - 5:
                return
            lo = min(tmin, self.lo if self.lo is not None else tmin) - 400
            hi = max(tmax, self.hi if self.hi is not None else tmax) + 400
            grid = np.arange(math.floor(lo), math.ceil(hi) + self.step, self.step)
            P = planets_helio(grid)
            self.spl = CubicSpline(grid, P.reshape(len(grid), 12))
            self.lo, self.hi = grid[0], grid[-1]

    def __call__(self, t):
        return self.spl(t).reshape(4, 3)


PTAB = PlanetTable()


# ----------------------------------------------------------------------------
# Orbit propagation (heliocentric, Sun + 4 giant planets)
# ----------------------------------------------------------------------------
def _rhs(t, y, planets):
    Y = y.reshape(-1, 6)
    r = Y[:, :3]
    rr = np.sqrt(np.einsum("ij,ij->i", r, r))
    acc = -GM_CENTRAL * r / rr[:, None] ** 3
    if planets:
        rp = PTAB(t)                                   # (4,3)
        d = rp[None, :, :] - r[:, None, :]             # (n,4,3)
        dd = np.sqrt(np.einsum("ijk,ijk->ij", d, d))   # (n,4)
        rpn = np.sqrt(np.einsum("ij,ij->i", rp, rp))   # (4,)
        acc = acc + np.einsum("j,ijk->ik", GM_PLANETS, d / dd[:, :, None] ** 3) \
            - (GM_PLANETS[:, None] * rp / rpn[:, None] ** 3).sum(0)[None, :]
    out = np.empty_like(Y)
    out[:, :3] = Y[:, 3:]
    out[:, 3:] = acc
    return out.ravel()


class Propagation:
    """Propagate one or several heliocentric states (n,6) [au, au/day, ICRS] from `epoch` (MJD TDB)."""

    def __init__(self, states, epoch, tmin, tmax, planets=True, rtol=1e-11):
        self.states = np.atleast_2d(np.asarray(states, float))
        self.n, self.epoch = len(self.states), float(epoch)
        y0 = self.states.ravel()
        tmin, tmax = min(tmin, epoch), max(tmax, epoch)
        if planets:
            PTAB.ensure(tmin, tmax)
        f = lambda t, y: _rhs(t, y, planets)
        self.back = self.fwd = None
        kw = dict(method="DOP853", rtol=rtol, atol=1e-14, dense_output=True)
        if tmin < self.epoch - 1e-9:
            s = solve_ivp(f, (self.epoch, tmin), y0, **kw)
            if not s.success:
                raise RuntimeError("integration failed: " + s.message)
            self.back = s.sol
        if tmax > self.epoch + 1e-9:
            s = solve_ivp(f, (self.epoch, tmax), y0, **kw)
            if not s.success:
                raise RuntimeError("integration failed: " + s.message)
            self.fwd = s.sol

    def __call__(self, t):
        t = np.asarray(t, float)
        flat = t.ravel()
        out = np.empty((self.n, flat.size, 6))
        mb = flat < self.epoch
        for mask, sol in ((mb, self.back or self.fwd), (~mb, self.fwd or self.back)):
            if not mask.any():
                continue
            if sol is None:
                out[:, mask] = self.states[:, None, :]
            else:
                out[:, mask] = sol(flat[mask]).reshape(self.n, 6, -1).transpose(0, 2, 1)
        return out.reshape((self.n,) + t.shape + (6,))


def observe(prop, t_tdb, obs_helio):
    """Astrometric (light-time corrected) RA/Dec of all propagated particles.
    Returns ra, dec (rad, shape (n,m)), topocentric distance (n,m), states at emission (n,m,6), rho (n,m,3)."""
    t_tdb = np.asarray(t_tdb, float)
    tau = np.zeros_like(t_tdb)
    for _ in range(3):
        st = prop(t_tdb - tau)
        rho0 = st[0, :, :3] - obs_helio
        tau = np.linalg.norm(rho0, axis=-1) / C_AU_D
    st = prop(t_tdb - tau)
    rho = st[..., :3] - obs_helio[None]
    d = np.linalg.norm(rho, axis=-1)
    ra = np.arctan2(rho[..., 1], rho[..., 0]) % (2 * np.pi)
    dec = np.arcsin(np.clip(rho[..., 2] / d, -1, 1))
    return ra, dec, d, st, rho


def fd_steps(x):
    return np.r_[np.full(3, 1e-7 * np.linalg.norm(x[:3])), np.full(3, 1e-7 * np.linalg.norm(x[3:]))]


# ----------------------------------------------------------------------------
# Orbital elements
# ----------------------------------------------------------------------------
def elements_to_state(a, e, i, node, argperi, nu, mu=GM_CENTRAL):
    """Heliocentric ecliptic-J2000 osculating elements (deg) -> equatorial state (au, au/day)."""
    i, O, w, nu = (math.radians(v) for v in (i, node, argperi, nu))
    p = a * (1 - e * e)
    r = p / (1 + e * math.cos(nu))
    rp = np.array([r * math.cos(nu), r * math.sin(nu), 0.0])
    vp = math.sqrt(mu / p) * np.array([-math.sin(nu), e + math.cos(nu), 0.0])
    cO, sO, cw, sw, ci, si = math.cos(O), math.sin(O), math.cos(w), math.sin(w), math.cos(i), math.sin(i)
    Q = np.array([[cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
                  [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
                  [sw * si, cw * si, ci]])
    return np.r_[ecl_to_eq(Q @ rp), ecl_to_eq(Q @ vp)]


def state_to_elements(x, mu=GM_CENTRAL):
    r = eq_to_ecl(np.asarray(x[:3], float))
    v = eq_to_ecl(np.asarray(x[3:], float))
    rn, v2 = np.linalg.norm(r), v @ v
    h = np.cross(r, v)
    hn = np.linalg.norm(h)
    n = np.cross([0.0, 0.0, 1.0], h)
    ev = np.cross(v, h) / mu - r / rn
    e = float(np.linalg.norm(ev))
    inv_a = 2 / rn - v2 / mu
    a = 1 / inv_a if abs(inv_a) > 1e-12 else float("inf")
    i = math.degrees(math.acos(np.clip(h[2] / hn, -1, 1)))
    node = math.degrees(math.atan2(n[1], n[0])) % 360
    w = math.degrees(math.atan2(np.cross(n, ev) @ h / hn, n @ ev)) % 360 if e > 1e-10 else 0.0
    nu = math.degrees(math.atan2(np.cross(ev, r) @ h / hn, ev @ r)) % 360 if e > 1e-10 else 0.0
    out = dict(a=a, e=e, i=i, node=node, argperi=w, nu=nu, q=a * (1 - e) if math.isfinite(a) else hn ** 2 / mu / (1 + e),
               r=float(rn))
    if e < 1 and math.isfinite(a):
        E = 2 * math.atan2(math.sqrt(1 - e) * math.sin(math.radians(nu) / 2), math.sqrt(1 + e) * math.cos(math.radians(nu) / 2))
        out["M"] = math.degrees(E - e * math.sin(E)) % 360
        out["period_yr"] = 2 * math.pi * math.sqrt(a ** 3 / mu) / 365.25
        out["Q"] = a * (1 + e)
    return out


def kepler_propagate(x, dt_days, mu=GM_CENTRAL):
    """Analytic two-body propagation (elliptic) - used by the self-test."""
    el = state_to_elements(x, mu)
    a, e = el["a"], el["e"]
    n = math.sqrt(mu / a ** 3)
    M = math.radians(el["M"]) + n * dt_days
    E = float(kepler_E(wrap_pi(M), e))
    nu = math.degrees(2 * math.atan2(math.sqrt(1 + e) * math.sin(E / 2), math.sqrt(1 - e) * math.cos(E / 2)))
    return elements_to_state(a, e, el["i"], el["node"], el["argperi"], nu, mu)


def hg_mag(H, r, delta, alpha_rad, G=0.15):
    t = np.tan(np.asarray(alpha_rad) / 2)
    phi1 = np.exp(-3.33 * t ** 0.63)
    phi2 = np.exp(-1.87 * t ** 1.22)
    return H + 5 * np.log10(r * delta) - 2.5 * np.log10((1 - G) * phi1 + G * phi2)


# ----------------------------------------------------------------------------
# Observation sets and orbit fitting
# ----------------------------------------------------------------------------
class ObsSet:
    """Observations of one object prepared for fitting."""

    def __init__(self, rows, site_lookup):
        # rows: dicts with oid, mjd_utc, ra, dec (deg), rms_ra, rms_dec (arcsec), stn, excluded
        rows = sorted(rows, key=lambda r: r["mjd_utc"])
        self.rows = rows
        self.oid = np.array([r.get("oid", -1) for r in rows])
        self.mjd = np.array([r["mjd_utc"] for r in rows], float)
        self.t = utc_to_tdb(self.mjd)
        self.ra = np.radians([r["ra"] for r in rows])
        self.dec = np.radians([r["dec"] for r in rows])
        self.stn = [r["stn"] for r in rows]
        self.sra = np.array([max(0.05, r.get("rms_ra") or DEFAULT_SIGMA.get(r["stn"], DEFAULT_SIGMA_OTHER)) for r in rows])
        self.sdec = np.array([max(0.05, r.get("rms_dec") or DEFAULT_SIGMA.get(r["stn"], DEFAULT_SIGMA_OTHER)) for r in rows])
        self.use = np.array([not r.get("excluded") for r in rows], bool)
        self.obs = earth_helio(self.t)
        self.unknown_sites = set()
        for code in set(self.stn):
            site = site_lookup(code)
            m = np.array([s == code for s in self.stn])
            if site is None:
                self.unknown_sites.add(code)
                continue
            self.obs[m] += site.geo_pos(self.mjd[m])

    def __len__(self):
        return len(self.mjd)

    @property
    def arc_days(self):
        return float(self.mjd.max() - self.mjd.min()) if len(self) else 0.0


class FitResult:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _residuals_and_jac(os_, x, epoch, with_jac=True):
    states = np.vstack([x, x + np.diag(fd_steps(x))]) if with_jac else x[None]
    prop = Propagation(states, epoch, os_.t.min() - 1, os_.t.max() + 1)
    ra, dec, _, _, _ = observe(prop, os_.t, os_.obs)
    cosd = np.cos(os_.dec)
    dra = wrap_pi(os_.ra - ra[0]) * cosd / ARCSEC          # arcsec, observed - computed
    ddec = (os_.dec - dec[0]) / ARCSEC
    J = None
    if with_jac:
        st = fd_steps(x)
        Jra = (wrap_pi(ra[1:] - ra[0]) * cosd / ARCSEC) / st[:, None]   # d(computed)/dx, arcsec per unit
        Jdec = ((dec[1:] - dec[0]) / ARCSEC) / st[:, None]
        J = (Jra.T, Jdec.T)
    return dra, ddec, J


def _lm(os_, x, epoch, mask, prior, max_iter=30):
    def system(xx):
        dra, ddec, J = _residuals_and_jac(os_, xx, epoch)
        r = np.r_[dra[mask] / os_.sra[mask], ddec[mask] / os_.sdec[mask]]
        A = np.vstack([J[0][mask] / os_.sra[mask, None], J[1][mask] / os_.sdec[mask, None]])
        if prior is not None:
            xp, L = prior
            r = np.r_[r, L @ (xp - xx)]
            A = np.vstack([A, L])
        return r, A, (dra, ddec)

    lam = 1e-3
    r, A, raw = system(x)
    chi2 = r @ r
    converged = False
    for _ in range(max_iter):
        N = A.T @ A
        g = A.T @ r
        D = np.diag(np.maximum(np.diag(N), 1e-30))
        try:
            delta = np.linalg.solve(N + lam * D, g)
        except np.linalg.LinAlgError:
            lam *= 10
            continue
        xn = x + delta
        if np.linalg.norm(xn[:3]) < 0.5:
            lam *= 10
            continue
        try:
            rn, An, rawn = system(xn)
        except RuntimeError:
            lam *= 10
            continue
        chi2n = rn @ rn
        if chi2n <= chi2:
            small = (chi2 - chi2n) <= 1e-7 * chi2 + 1e-9
            x, r, A, raw, chi2 = xn, rn, An, rawn, chi2n
            lam = max(lam / 10, 1e-12)
            if small:
                converged = True
                break
        else:
            lam *= 10
            if lam > 1e10:
                converged = True  # cannot improve further
                break
    return x, A, raw, chi2, converged


def fit_orbit(os_, x0, epoch, prior=None, reject=True, max_iter=30):
    mask = os_.use.copy()
    x = np.asarray(x0, float).copy()
    for _round in range(5):
        x, A, raw, chi2, conv = _lm(os_, x, epoch, mask, prior, max_iter)
        if not reject or mask.sum() <= 6:
            break
        dra, ddec = raw
        chi = np.hypot(dra / os_.sra, ddec / os_.sdec)
        scale = np.median(chi[mask]) / 1.1774
        thr = 3.5 * max(scale, 1.0)
        new = os_.use & (chi <= thr)
        min_keep = max(6, int(math.ceil(0.8 * os_.use.sum())))
        if new.sum() < min_keep:
            order = np.argsort(np.where(os_.use, chi, np.inf))
            new = np.zeros_like(mask)
            new[order[:min_keep]] = True
        if np.array_equal(new, mask):
            break
        mask = new
    dra, ddec = raw
    nused = int(mask.sum())
    dof = max(1, 2 * nused - 6)
    chi2_obs = float(np.sum((dra[mask] / os_.sra[mask]) ** 2 + (ddec[mask] / os_.sdec[mask]) ** 2))
    chi2r = chi2_obs / dof
    try:
        cov = np.linalg.inv(A.T @ A) * max(1.0, chi2r)
    except np.linalg.LinAlgError:
        cov = np.full((6, 6), np.nan)
    rms = float(np.sqrt(np.mean(np.r_[dra[mask], ddec[mask]] ** 2))) if nused else float("nan")
    return FitResult(x=x, epoch=epoch, cov=cov, rms=rms, chi2r=chi2r, n_used=nused, n_total=len(os_),
                     mask=mask, dra=dra, ddec=ddec, converged=conv,
                     rejected=[int(o) for o, m, u in zip(os_.oid, mask, os_.use) if u and not m])


def quick_rms(os_, x, epoch):
    try:
        dra, ddec, _ = _residuals_and_jac(os_, np.asarray(x, float), epoch, with_jac=False)
    except Exception:
        return float("inf")
    v = np.r_[dra[os_.use], ddec[os_.use]]
    return float(np.sqrt(np.mean(v ** 2))) if v.size else float("inf")


def ranging_guesses(os_):
    """Crude initial orbits: object at heliocentric distance d along two lines of sight."""
    if len(os_) < 2:
        return []
    i1 = 0
    target = os_.t[0] + 20
    cand = [k for k in range(1, len(os_)) if os_.t[k] - os_.t[0] > 0.5]
    if not cand:
        return []
    i2 = min(cand, key=lambda k: abs(os_.t[k] - target))
    u1 = radec_to_vec(os_.ra[i1], os_.dec[i1])
    u2 = radec_to_vec(os_.ra[i2], os_.dec[i2])
    E1, E2 = os_.obs[i1], os_.obs[i2]
    out = []
    for d in (15, 22, 30, 38, 45, 55, 70, 90, 120):
        def pos(E, u):
            b = E @ u
            disc = b * b - E @ E + d * d
            return E + (-b + math.sqrt(disc)) * u if disc > 0 else None
        r1, r2 = pos(E1, u1), pos(E2, u2)
        if r1 is None or r2 is None:
            continue
        v = (r2 - r1) / (os_.t[i2] - os_.t[i1])
        out.append((f"ranging d={d} au", np.r_[r1, v], float(os_.t[i1])))
    return out


# ----------------------------------------------------------------------------
# Ephemerides
# ----------------------------------------------------------------------------
def ephemeris(orb, site, mjd_utc, with_unc=True, G=0.15):
    """Ephemeris of a fitted orbit for a site at UTC MJDs.
    Returns dict of arrays: ra, dec (deg J2000 astrometric), delta, r (au), elong, phase (deg),
    V, rate ("/h), rate_pa (deg), smaj, smin (1-sigma arcsec), unc_pa (deg)."""
    m = np.atleast_1d(np.asarray(mjd_utc, float))
    n = len(m)
    mm = np.r_[m, m + 1 / 24.0]
    t = utc_to_tdb(mm)
    O = earth_helio(t) + site.geo_pos(mm)
    x, cov = orb["x"], orb.get("cov")
    unc = with_unc and cov is not None and np.all(np.isfinite(cov))
    states = np.vstack([x, x + np.diag(fd_steps(x))]) if unc else x[None]
    prop = Propagation(states, orb["epoch"], t.min() - 1, t.max() + 1)
    ra, dec, d, st, rho = observe(prop, t, O)
    ra0, dec0 = ra[0, :n], dec[0, :n]
    dx = wrap_pi(ra[0, n:] - ra0) * np.cos(dec0) / ARCSEC
    dy = (dec[0, n:] - dec0) / ARCSEC
    r = np.linalg.norm(st[0, :n, :3], axis=-1)
    delta = d[0, :n]
    R = np.linalg.norm(O[:n], axis=-1)
    phase = np.arccos(np.clip((r ** 2 + delta ** 2 - R ** 2) / (2 * r * delta), -1, 1))
    elong = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", rho[0, :n], -O[:n]) / (delta * R), -1, 1)))
    H = orb.get("H")
    V = hg_mag(H, r, delta, phase, G) if H is not None and np.isfinite(H) else np.full(n, np.nan)
    out = dict(mjd=m, ra=np.degrees(ra0), dec=np.degrees(dec0), delta=delta, r=r, elong=elong,
               phase=np.degrees(phase), V=V, rate=np.hypot(dx, dy), rate_pa=np.degrees(np.arctan2(dx, dy)) % 360,
               smaj=np.full(n, np.nan), smin=np.full(n, np.nan), unc_pa=np.full(n, np.nan))
    if unc:
        steps = fd_steps(x)
        Jra = (wrap_pi(ra[1:, :n] - ra0) * np.cos(dec0) / ARCSEC) / steps[:, None]
        Jde = ((dec[1:, :n] - dec0) / ARCSEC) / steps[:, None]
        J = np.stack([Jra.T, Jde.T], 1)                    # (n,2,6)
        S = np.einsum("nai,ij,nbj->nab", J, cov, J)
        w, v = np.linalg.eigh(S)
        out["smaj"] = np.sqrt(np.maximum(w[:, 1], 0))
        out["smin"] = np.sqrt(np.maximum(w[:, 0], 0))
        out["unc_pa"] = np.degrees(np.arctan2(v[:, 0, 1], v[:, 1, 1])) % 180
    return out


# ----------------------------------------------------------------------------
# Database
# ----------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS candidates(
  id TEXT PRIMARY KEY, H REAL, d_low REAL, d_high REAL, arc_years REAL, nights INTEGER,
  a REAL, e REAL, i REAL, node REAL, argperi REAL, nu REAL, epoch_tdb REAL,
  evidence TEXT, chance_flag TEXT, orbit_complete TEXT, designation TEXT, notes TEXT, priority REAL);
CREATE TABLE IF NOT EXISTS ds_orbits(id TEXT PRIMARY KEY, json TEXT);
CREATE TABLE IF NOT EXISTS observations(
  oid INTEGER PRIMARY KEY AUTOINCREMENT, cand_id TEXT, mjd_utc REAL, obs_time TEXT,
  ra REAL, dec REAL, rms_ra REAL, rms_dec REAL, mag REAL, band TEXT, stn TEXT, source TEXT,
  trksub TEXT, tkey INTEGER, excluded INTEGER DEFAULT 0, added_at TEXT,
  UNIQUE(cand_id, stn, tkey));
CREATE INDEX IF NOT EXISTS obs_cand ON observations(cand_id);
CREATE TABLE IF NOT EXISTS orbits(
  cand_id TEXT PRIMARY KEY, epoch_tdb REAL, x TEXT, cov TEXT, rms REAL, chi2r REAL,
  n_used INTEGER, n_total INTEGER, rejected TEXT, arc_days REAL, first_mjd REAL, last_mjd REAL,
  guess TEXT, backend TEXT, fitted_at TEXT, n_net INTEGER);
CREATE TABLE IF NOT EXISTS stations(
  code TEXT PRIMARY KEY, name TEXT, lat REAL, lon REAL, alt REAL, lim_mag REAL,
  fov_arcmin REAL, min_alt REAL, sigma REAL, tz REAL, notes TEXT);
CREATE TABLE IF NOT EXISTS obscodes(code TEXT PRIMARY KEY, lon REAL, rho_cos REAL, rho_sin REAL, name TEXT);
CREATE TABLE IF NOT EXISTS assignments(
  cand_id TEXT, station TEXT, active INTEGER DEFAULT 1, note TEXT, updated_at TEXT, PRIMARY KEY(cand_id, station));
CREATE TABLE IF NOT EXISTS wamo_results(
  log_uuid TEXT, cand_id TEXT, input TEXT, obsid TEXT, obs80 TEXT, status TEXT, status_decoded TEXT,
  iau_desig TEXT, ref TEXT, submission_id TEXT, submission_block_id TEXT, queried_at TEXT);
CREATE INDEX IF NOT EXISTS wamo_log ON wamo_results(log_uuid);
CREATE TABLE IF NOT EXISTS wamo_checks(
  log_uuid TEXT PRIMARY KEY, cand_id TEXT, queried_at TEXT, state TEXT, summary TEXT, n_found INTEGER,
  n_lines INTEGER, desig TEXT, ref TEXT);
CREATE TABLE IF NOT EXISTS log(
  uuid TEXT PRIMARY KEY, cand_id TEXT, night TEXT, station TEXT, observer TEXT, status TEXT,
  mag REAL, lim_mag REAL, notes TEXT, created_at TEXT, updated_at TEXT);
"""


def _f(v):
    """Parse a float or return None."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(float(v)) else None
    s = str(v).strip()
    if s == "" or s.lower() in ("nan", "none", "null", "-"):
        return None
    try:
        x = float(s)
        return x if math.isfinite(x) else None
    except ValueError:
        return None


class DB:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
        self.con.row_factory = sqlite3.Row
        self.con.executescript(SCHEMA)
        self.lock = threading.RLock()
        self._sites = {}
        self._migrate()

    def _migrate(self):
        """Add columns introduced after version 1.0 to existing databases."""
        added = set()
        for table, col, typ in (("log", "tracklet", "TEXT"), ("candidates", "priority_updated_at", "TEXT"),
                                ("observations", "log_uuid", "TEXT"), ("log", "deleted", "INTEGER DEFAULT 0")):
            cols = {r[1] for r in self.con.execute(f"PRAGMA table_info({table})")}
            if col not in cols:
                self.con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
                added.add(col)
        if "log_uuid" in added:          # link positions to the tracklet log entries that added them
            for L in self.con.execute("SELECT uuid, cand_id, station, tracklet FROM log WHERE tracklet IS NOT NULL AND tracklet != ''").fetchall():
                for o in parse_astrometry(L["tracklet"])[0]:
                    stn = (o.get("stn") if o.get("stn") not in (None, "500") else L["station"]) or "500"
                    self.con.execute("UPDATE observations SET log_uuid=? WHERE cand_id=? AND stn=? AND tkey=? AND source!='dataset'",
                                     (L["uuid"], L["cand_id"], stn.upper(), int(round(o["mjd_utc"] * 864000))))
        self.con.commit()

    def q(self, sql, args=()):
        with self.lock:
            return self.con.execute(sql, args).fetchall()

    def x(self, sql, args=()):
        with self.lock:
            return self.con.execute(sql, args)

    def commit(self):
        with self.lock:
            self.con.commit()

    def get_meta(self, k, default=None):
        r = self.q("SELECT v FROM meta WHERE k=?", (k,))
        return r[0][0] if r else default

    def set_meta(self, k, v):
        self.x("INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)", (k, str(v)))

    # -- candidates ---------------------------------------------------------
    def candidate_ids(self):
        return [r[0] for r in self.q("SELECT id FROM candidates ORDER BY id")]

    def candidate(self, cid):
        r = self.q("SELECT * FROM candidates WHERE id=?", (cid,))
        return dict(r[0]) if r else None

    def resolve_id(self, s):
        s = s.strip()
        r = self.q("SELECT id FROM candidates WHERE upper(id)=upper(?) OR upper(replace(designation,' ',''))=upper(replace(?,' ',''))", (s, s))
        return r[0][0] if r else None

    def ds_orbit(self, cid):
        r = self.q("SELECT json FROM ds_orbits WHERE id=?", (cid,))
        return json.loads(r[0][0]) if r else None

    # -- sites ----------------------------------------------------------------
    def station_cfg(self, code):
        r = self.q("SELECT * FROM stations WHERE code=?", (code,))
        return dict(r[0]) if r else {}

    def site(self, code):
        code = (code or "").strip().upper()
        if code in self._sites:
            return self._sites[code]
        cfg = self.station_cfg(code)
        tz = cfg.get("tz")
        s = None
        if cfg and cfg.get("lat") is not None and cfg.get("lon") is not None:
            s = Site.from_geodetic(code, cfg.get("name") or code, cfg["lat"], cfg["lon"], cfg.get("alt") or 0.0, tz)
        if s is None:
            r = self.q("SELECT * FROM obscodes WHERE code=?", (code,))
            if r:
                s = Site(code, cfg.get("name") or r[0]["name"], r[0]["lon"], r[0]["rho_cos"], r[0]["rho_sin"], tz)
        if s is None and code in BUILTIN_SITES:
            name, lat, lon, alt = BUILTIN_SITES[code]
            s = Site(code, name, 0, 0, 0, tz) if lat is None else Site.from_geodetic(code, name, lat, lon, alt, tz)
        self._sites[code] = s
        return s

    def clear_site_cache(self):
        self._sites = {}

    # -- observations ---------------------------------------------------------
    def observations(self, cid):
        return [dict(r) for r in self.q("SELECT * FROM observations WHERE cand_id=? ORDER BY mjd_utc", (cid,))]

    def add_observation(self, cid, o, source, log_uuid=None):
        tkey = int(round(o["mjd_utc"] * 864000))
        cur = self.x("""INSERT OR IGNORE INTO observations
            (cand_id,mjd_utc,obs_time,ra,dec,rms_ra,rms_dec,mag,band,stn,source,trksub,tkey,added_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                     (cid, o["mjd_utc"], o.get("obs_time") or mjd_to_iso(o["mjd_utc"], 3), o["ra"], o["dec"],
                      o.get("rms_ra"), o.get("rms_dec"), o.get("mag"), o.get("band"), o["stn"].upper(), source,
                      o.get("trksub") or cid, tkey, utc_iso_now()))
        if log_uuid:
            self.x("UPDATE observations SET log_uuid=? WHERE cand_id=? AND stn=? AND tkey=? AND source!='dataset'",
                   (log_uuid, cid, o["stn"].upper(), tkey))
        return cur.rowcount

    def obs_oid(self, cid, o):
        r = self.q("SELECT oid FROM observations WHERE cand_id=? AND stn=? AND tkey=?",
                   (cid, o["stn"].upper(), int(round(o["mjd_utc"] * 864000))))
        return r[0][0] if r else None

    # -- priority flags and station assignments -------------------------------
    def set_priority(self, cid, flag, when=None):
        self.x("UPDATE candidates SET priority=?, priority_updated_at=? WHERE id=?",
               (1.0 if flag else 0.0, when or utc_iso_now(), cid))
        self.commit()

    def priorities(self):
        return {r[0] for r in self.q("SELECT id FROM candidates WHERE priority IS NOT NULL AND priority != 0")}

    def assign(self, cid, station, active=True, note=None, when=None):
        self.x("INSERT OR REPLACE INTO assignments(cand_id,station,active,note,updated_at) VALUES (?,?,?,?,?)",
               (cid, station.strip().upper(), 1 if active else 0, note, when or utc_iso_now()))
        self.commit()

    def assignments(self):
        """{cand_id: [station, ...]} for active assignments."""
        out = {}
        for r in self.q("SELECT cand_id, station FROM assignments WHERE active=1 ORDER BY station"):
            out.setdefault(r[0], []).append(r[1])
        return out

    # -- orbits ---------------------------------------------------------------
    def orbit(self, cid):
        r = self.q("SELECT o.*, c.H FROM orbits o LEFT JOIN candidates c ON c.id=o.cand_id WHERE o.cand_id=?", (cid,))
        return self._orbit_from_row(r[0]) if r else None

    def orbits(self, ids=None):
        rows = self.q("SELECT o.*, c.H FROM orbits o LEFT JOIN candidates c ON c.id=o.cand_id ORDER BY o.cand_id")
        out = [self._orbit_from_row(r) for r in rows]
        return [o for o in out if ids is None or o["cand_id"] in ids]

    @staticmethod
    def _orbit_from_row(r):
        d = dict(r)
        d["x"] = np.array(json.loads(d["x"]), float)
        c = json.loads(d["cov"]) if d.get("cov") else None
        d["cov"] = np.array(c, float) if c is not None else None
        d["epoch"] = d["epoch_tdb"]
        d["rejected"] = json.loads(d["rejected"] or "[]")
        return d

    def save_orbit(self, cid, res, os_, guess):
        n_net = sum(1 for r in os_.rows if r.get("source") not in (None, "dataset"))
        self.x("""INSERT OR REPLACE INTO orbits(cand_id,epoch_tdb,x,cov,rms,chi2r,n_used,n_total,rejected,arc_days,
                  first_mjd,last_mjd,guess,backend,fitted_at,n_net) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
               (cid, float(res.epoch), json.dumps(list(map(float, res.x))),
                json.dumps(np.asarray(res.cov).tolist()) if res.cov is not None and np.all(np.isfinite(res.cov)) else None,
                res.rms, res.chi2r, res.n_used, res.n_total, json.dumps(res.rejected), os_.arc_days,
                float(os_.mjd.min()), float(os_.mjd.max()), guess, ephemeris_backend(), utc_iso_now(), n_net))

    # -- recovery log ---------------------------------------------------------
    def log_entries(self, cid=None, station=None, include_deleted=False):
        sql, a = "SELECT * FROM log WHERE 1=1" + ("" if include_deleted else " AND COALESCE(deleted,0)=0"), []
        if cid:
            sql += " AND cand_id=?"
            a.append(cid)
        if station:
            sql += " AND station=?"
            a.append(station.upper())
        return [dict(r) for r in self.q(sql + " ORDER BY night DESC, updated_at DESC", a)]

    def log_add(self, cid, night, station, observer, status, mag=None, lim_mag=None, notes=None, uid=None, tracklet=None):
        if status not in LOG_STATUSES:
            raise ValueError(f"status must be one of {', '.join(LOG_STATUSES)}")
        now = utc_iso_now()
        uid = uid or str(uuid.uuid4())
        self.x("""INSERT INTO log(uuid,cand_id,night,station,observer,status,mag,lim_mag,notes,created_at,updated_at,tracklet)
                  VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
               (uid, cid, night, (station or "").upper(), observer, status, mag, lim_mag, notes, now, now, tracklet))
        self.commit()
        return uid

    def log_get(self, uid):
        r = self.q("SELECT * FROM log WHERE uuid LIKE ? AND COALESCE(deleted,0)=0", (uid.strip() + "%",))
        if len(r) != 1:
            raise ValueError(f"log entry '{uid}' not found" if not r else f"log entry id '{uid}' is ambiguous: give more characters")
        return dict(r[0])

    LOG_FIELDS = ("cand_id", "night", "station", "observer", "status", "mag", "lim_mag", "notes", "tracklet", "deleted")

    def log_update(self, uid, _null=(), **kw):
        uid = self.log_get(uid)["uuid"] if not kw.get("deleted") else uid
        if kw.get("status") and kw["status"] not in LOG_STATUSES:
            raise ValueError(f"status must be one of {', '.join(LOG_STATUSES)}")
        bad = [k for k in list(kw) + list(_null) if k not in self.LOG_FIELDS]
        if bad:
            raise ValueError(f"unknown log field(s): {bad}")
        if kw.get("station"):
            kw["station"] = kw["station"].strip().upper()
        sets = [(k, v) for k, v in kw.items() if v is not None] + [(k, None) for k in _null]
        if not sets:
            return uid
        self.x("UPDATE log SET " + ", ".join(f"{k}=?" for k, _ in sets) + ", updated_at=? WHERE uuid=?",
               [v for _, v in sets] + [utc_iso_now(), uid])
        self.commit()
        return uid

    def linked_obs(self, uid):
        return [dict(r) for r in self.q("SELECT * FROM observations WHERE log_uuid=? AND source!='dataset' ORDER BY mjd_utc", (uid,))]


# ----------------------------------------------------------------------------
# Astrometry formats
# ----------------------------------------------------------------------------
def parse_ades_psv(text):
    rows, header = [], None
    for line in text.splitlines():
        s = line.strip()
        if not s or s[0] in "#!":
            continue
        parts = [p.strip() for p in s.split("|")]
        if "obsTime" in parts:
            header = parts
            continue
        if header is None:
            continue
        rows.append(dict(zip(header, parts)))
    return rows


def _ades_to_obs(r):
    try:
        o = dict(mjd_utc=iso_to_mjd(r["obsTime"]), obs_time=r["obsTime"].strip(),
                 ra=float(r["ra"]), dec=float(r["dec"]), stn=(r.get("stn") or "500").strip().upper())
    except (KeyError, ValueError):
        return None
    o["rms_ra"] = _f(r.get("rmsRA"))
    o["rms_dec"] = _f(r.get("rmsDec"))
    o["mag"] = _f(r.get("mag"))
    o["band"] = (r.get("band") or "").strip() or None
    o["ident"] = [(r.get(k) or "").strip() for k in ("trkSub", "provID", "permID", "artSat") if (r.get(k) or "").strip()]
    o["trksub"] = o["ident"][0] if o["ident"] else None
    return o


def parse_ades_xml(text):
    out = []
    root = ET.fromstring(text)
    for el in root.iter():
        if el.tag.split("}")[-1] != "optical":
            continue
        r = {c.tag.split("}")[-1]: (c.text or "").strip() for c in el}
        o = _ades_to_obs(r)
        if o:
            out.append(o)
    return out


def parse_mpc80(text):
    out = []
    for line in text.splitlines():
        if len(line.rstrip()) < 56:
            continue
        line = line.rstrip("\n").ljust(80)
        if line[14] in "sSvVrR":       # second lines (satellite/roving/radar)
            continue
        try:
            date = line[15:32]
            y, mo = int(date[0:4]), int(date[5:7])
            day = float(date[8:17])
            mjd = datetime_to_mjd(dt.datetime(y, mo, 1)) + day - 1
            ra = parse_sexa(line[32:44], hours=True)
            dec = parse_sexa(line[44:56], hours=False)
        except (ValueError, IndexError):
            continue
        desig = line[5:12].strip() or line[0:5].strip()
        o = dict(mjd_utc=mjd, ra=ra, dec=dec, stn=line[77:80].strip().upper() or "500",
                 mag=_f(line[65:70]), band=line[70].strip() or None, rms_ra=None, rms_dec=None,
                 ident=[x for x in (line[5:12].strip(), line[0:5].strip()) if x], trksub=desig or None,
                 raw=line.rstrip())
        out.append(o)
    return out


def parse_astrometry(text):
    t = text.lstrip()
    if t.startswith("<"):
        return parse_ades_xml(t), "ADES XML"
    if "obsTime" in text and "|" in text:
        return [o for o in map(_ades_to_obs, parse_ades_psv(text)) if o], "ADES PSV"
    return parse_mpc80(text), "MPC 80-column"


def export_psv(rows, cid):
    cols = ["trkSub", "mode", "stn", "obsTime", "ra", "dec", "rmsRA", "rmsDec", "mag", "band", "notes"]
    lines = ["# version=2017", f"# comment: {cid} astrometry exported by tnotrack {__version__}", " | ".join(cols)]
    for r in rows:
        vals = [r.get("trksub") or cid, "CCD", r["stn"], r.get("obs_time") or mjd_to_iso(r["mjd_utc"], 3),
                f"{r['ra']:.7f}", f"{r['dec']:+.7f}",
                f"{r['rms_ra']:.3f}" if r.get("rms_ra") else "", f"{r['rms_dec']:.3f}" if r.get("rms_dec") else "",
                f"{r['mag']:.2f}" if r.get("mag") is not None else "", r.get("band") or "",
                ("excluded" if r.get("excluded") else "") + (f" src={r.get('source')}" if r.get("source") else "")]
        lines.append(" | ".join(vals))
    return "\n".join(lines) + "\n"


def mpc80_line(r, desig):
    d = mjd_to_datetime(r["mjd_utc"])
    dayf = d.day + (d.hour * 3600 + d.minute * 60 + d.second + d.microsecond / 1e6) / 86400
    date = f"{d.year:04d} {d.month:02d} {dayf:09.6f}"
    mag = f"{r['mag']:4.1f} " if r.get("mag") is not None else " " * 5
    band = (r.get("band") or " ")[:1]
    line = f"{'':5s}{desig[:7]:<7s}  C{date}{ra_hms(r['ra'], 3)}{dec_dms(r['dec'], 2)}{'':9s}{mag}{band}{'':6s}{r['stn'][:3]:>3s}"
    return line


def export_mpc80(rows, cid):
    return "\n".join(mpc80_line(r, cid) for r in rows) + "\n"


class IdentMatcher:
    """Match astrometry lines to candidates by candidate ID (trkSub/temporary designation) or MPC designation."""

    def __init__(self, db):
        self.ids = {c.upper(): c for c in db.candidate_ids()}
        self.desig = {re.sub(r"\s", "", (r["designation"] or "")).upper(): r["id"]
                      for r in db.q("SELECT id, designation FROM candidates WHERE designation IS NOT NULL AND designation!=''")}

    def __call__(self, o):
        for ident in o.get("ident") or []:
            k = re.sub(r"\s", "", ident).upper()
            cid = self.ids.get(k) or self.desig.get(k)
            if cid:
                return cid
        return None


def import_astrometry(db, text, cand=None, source="network"):
    obs, fmt = parse_astrometry(text)
    match = IdentMatcher(db)
    added = dup = skipped = 0
    touched = set()
    for o in obs:
        cid = match(o) or cand
        if cid is None:
            skipped += 1
            continue
        if o.get("rms_ra") is None:
            sig = db.station_cfg(o["stn"]).get("sigma")
            if sig:
                o["rms_ra"] = o["rms_dec"] = sig
        n = db.add_observation(cid, o, source)
        added += n
        dup += 1 - n
        if n:
            touched.add(cid)
    db.commit()
    return dict(format=fmt, parsed=len(obs), added=added, duplicates=dup, unmatched=skipped, candidates=sorted(touched))


# ----------------------------------------------------------------------------
# MPC tracklets
# ----------------------------------------------------------------------------
_MPC_HDR = re.compile(r"^(COD|CON|OBS|MEA|TEL|ACK|AC2|NET|COM|BND|NUM)\s(.*)$")


def parse_mpc_header(text):
    h = {}
    for line in text.splitlines():
        m = _MPC_HDR.match(line.rstrip())
        if m:
            h.setdefault(m.group(1), []).append(m.group(2).strip())
    return h


def night_of(db, mjd_utc, stn):
    """Local evening date (YYYY-MM-DD) of an observation at a station."""
    site = db.site(stn)
    lon = site.lon_signed if site is not None and not site.geocentric else 0.0
    return mjd_to_datetime(mjd_utc + lon / 360.0 - 0.5).strftime("%Y-%m-%d")


def angsep_arcsec(ra1, dec1, ra2, dec2):
    v1 = radec_to_vec(math.radians(ra1), math.radians(dec1))
    v2 = radec_to_vec(math.radians(ra2), math.radians(dec2))
    return math.degrees(math.atan2(np.linalg.norm(np.cross(v1, v2)), v1 @ v2)) * 3600


def tracklet_obs(db, text, default_stn=None):
    """Parse astrometry text; fill missing station codes from the COD header line (or default_stn)."""
    obs, fmt = parse_astrometry(text)
    hdr = parse_mpc_header(text)
    for o in obs:
        if not o.get("stn") or o["stn"] == "500":
            o["stn"] = ((hdr.get("COD") or [default_stn or "500"])[0] or "500").upper()
    return obs, hdr, fmt


def log_tracklets(db, text, observer=None, cand=None, source=None, refit=True, dry_run=False, force_cand=False):
    """Log MPC80 (or ADES) tracklets as sent to the MPC: identify each tracklet (by candidate ID / designation,
    else by position against all predicted positions), store the astrometry, write one 'reported' log entry per
    candidate, night and station (keeping the tracklet text), and refit the orbits.
    With dry_run=True nothing is written; the identification and offsets are returned for review."""
    obs, hdr, fmt = tracklet_obs(db, text)
    observer = (observer or "").strip() or (hdr.get("OBS") or hdr.get("MEA") or [None])[0]
    if not obs:
        return dict(format=fmt, observer=observer, groups=[], messages=["No astrometry lines recognised."], added=0)
    match = IdentMatcher(db)
    groups = {}
    for o in obs:
        key = ((o.get("ident") or ["?"])[0], o["stn"], night_of(db, o["mjd_utc"], o["stn"]))
        groups.setdefault(key, []).append(o)
    orbits = None
    out = []
    for (ident, stn, night), lst in sorted(groups.items(), key=lambda kv: kv[1][0]["mjd_utc"]):
        lst.sort(key=lambda o: o["mjd_utc"])
        o0 = lst[0]
        site = db.site(stn) or Site("500", "Geocentric", 0, 0, 0)
        warn = []
        if db.site(stn) is None:
            warn.append(f"unknown station {stn} (run obscodes)")
        cid = None if (force_cand and cand) else match(o0)
        how = "candidate ID" if cid else None
        if not cid and cand:
            cid, how = cand, "chosen"
        sep = nsig = None
        if not cid:
            if orbits is None:
                orbits = db.orbits()
            best = []
            for orb in orbits:
                try:
                    e = ephemeris(orb, site, [o0["mjd_utc"]])
                except Exception:
                    continue
                d = angsep_arcsec(o0["ra"], o0["dec"], e["ra"][0], e["dec"][0])
                best.append((d, orb["cand_id"], float(e["smaj"][0])))
            best.sort()
            if best:
                d, c, sg = best[0]
                thr = max(60.0, 5 * (sg if math.isfinite(sg) else 0))
                if d <= thr:
                    cid, how = c, f"position ({d:.0f}\" from prediction)"
                    if len(best) > 1 and best[1][0] <= max(60.0, 5 * best[1][2]):
                        warn.append(f"ambiguous: {best[1][1]} also within {best[1][0]:.0f}\"")
                else:
                    warn.append(f"no candidate predicted within {thr:.0f}\" (nearest {c} at {d:.0f}\")")
        orb = db.orbit(cid) if cid else None
        if orb is not None:
            e = ephemeris(orb, site, [o0["mjd_utc"]])
            sep = angsep_arcsec(o0["ra"], o0["dec"], e["ra"][0], e["dec"][0])
            sg = float(e["smaj"][0])
            nsig = sep / sg if math.isfinite(sg) and sg > 0 else None
            if sep > 10 and nsig is not None and nsig > 5:
                warn.append(f"{sep:.0f}\" = {nsig:.0f}σ from prediction: check the identification")
        if len(lst) < 2:
            warn.append("single position (MPC usually wants ≥2 per night)")
        mags = [o["mag"] for o in lst if o.get("mag") is not None]
        out.append(dict(ident=ident, stn=stn, night=night, n=len(lst), cid=cid, how=how, offset=sep, offset_sigma=nsig,
                        mag=float(np.mean(mags)) if mags else None, band=next((o.get("band") for o in lst if o.get("band")), None),
                        span_min=(lst[-1]["mjd_utc"] - lst[0]["mjd_utc"]) * 1440, first=mjd_to_iso(lst[0]["mjd_utc"], 0),
                        lines=[o.get("raw") or mpc80_line(o, ident) for o in lst], warnings=warn, _obs=lst))
    msgs = []
    added = 0
    if not dry_run:
        touched, new_oids = set(), {}
        for g in out:
            if not g["cid"]:
                msgs.append(f"{g['ident']} {g['stn']} {g['night']}: not logged (no candidate identified)")
                continue
            cid = g["cid"]
            notes = tracklet_notes(g)
            tr = "\n".join(g["lines"])
            ex = db.q("SELECT uuid, tracklet FROM log WHERE cand_id=? AND night=? AND station=? AND status='reported' "
                      "AND COALESCE(deleted,0)=0", (cid, g["night"], g["stn"]))
            if ex:
                old = ex[0]["tracklet"] or ""
                keyed = {}                      # one line per position: the newest wording wins
                for l in old.splitlines() + g["lines"]:
                    if l.strip():
                        keyed[l.rstrip().ljust(80)[15:80]] = l.rstrip()
                merged = "\n".join(keyed.values())
                uid = ex[0]["uuid"]
                db.log_update(uid, tracklet=merged, mag=g["mag"], notes=notes, observer=observer)
                msgs.append(f"{cid} {g['stn']} {g['night']}: updated existing log entry ({g['n']} obs)")
            else:
                uid = db.log_add(cid, g["night"], g["stn"], observer, "reported", g["mag"], None, notes, tracklet=tr)
                msgs.append(f"{cid} {g['stn']} {g['night']}: logged as reported ({g['n']} obs, {g['how']})")
            sig = db.station_cfg(g["stn"]).get("sigma")
            for o in g["_obs"]:
                if o.get("rms_ra") is None and sig:
                    o["rms_ra"] = o["rms_dec"] = sig
                added += db.add_observation(cid, o, source or g["stn"], log_uuid=uid)
                oid = db.obs_oid(cid, o)
                if oid:
                    new_oids.setdefault(cid, []).append(oid)
            touched.add(cid)
        db.commit()
        if refit:
            for cid in sorted(touched):
                r, info = fit_candidate(db, cid)
                if r is None:
                    msgs.append(f"refit {cid}: {info}")
                    continue
                bad = [o for o in new_oids.get(cid, []) if o in set(r.rejected)]
                msgs.append(f"refit {cid}: rms {r.rms:.3f}\" from {r.n_used}/{r.n_total} obs"
                            + (f" - WARNING: {len(bad)} of the new positions rejected by the fit" if bad else ""))
        st = candidate_status(db)
        for cid in sorted(touched):
            n = len(st[cid]["nights"])
            msgs.append(f"{cid} is now '{st[cid]['status']}' ({n} night{'s' if n != 1 else ''} observed)")
    for g in out:
        g.pop("_obs", None)
    return dict(format=fmt, observer=observer, groups=out, messages=msgs, added=added)


def tracklet_notes(g):
    notes = f"MPC tracklet: {g['n']} obs over {g['span_min']:.0f} min"
    if g.get("offset") is not None:
        notes += f", {g['offset']:.1f}\" from prediction" + (f" ({g['offset_sigma']:.1f}σ)" if g.get("offset_sigma") else "")
    if g.get("how") and g["how"].startswith("position"):
        notes += ", identified by position"
    return notes


def sync_entry_obs(db, L):
    """Make the network positions linked to log entry L match its tracklet text (none if deleted or no tracklet).
    Returns (candidates touched, positions now linked)."""
    cids = {r[0] for r in db.q("SELECT DISTINCT cand_id FROM observations WHERE log_uuid=?", (L["uuid"],))}
    db.x("DELETE FROM observations WHERE log_uuid=? AND source!='dataset'", (L["uuid"],))
    n = 0
    if not L.get("deleted") and (L.get("tracklet") or "").strip():
        obs, _, _ = tracklet_obs(db, L["tracklet"], L.get("station"))
        for o in obs:
            if o.get("rms_ra") is None:
                sig = db.station_cfg(o["stn"]).get("sigma")
                if sig:
                    o["rms_ra"] = o["rms_dec"] = sig
            db.add_observation(L["cand_id"], o, o["stn"], log_uuid=L["uuid"])
        n = len(db.linked_obs(L["uuid"]))
        cids.add(L["cand_id"])
    db.commit()
    return cids, n


def _refit_msgs(db, cids, new_uid=None):
    msgs = []
    new = {o["oid"] for o in db.linked_obs(new_uid)} if new_uid else set()
    for cid in sorted(cids):
        r, info = fit_candidate(db, cid)
        if r is None:
            msgs.append(f"refit {cid}: {info}")
            continue
        bad = new & set(r.rejected)
        msgs.append(f"refit {cid}: rms {r.rms:.3f}\" from {r.n_used}/{r.n_total} obs"
                    + (f" - WARNING: {len(bad)} of this entry's positions rejected by the fit" if bad else ""))
    st = candidate_status(db)
    for cid in sorted(cids):
        if cid in st:
            n = len(st[cid]["nights"])
            msgs.append(f"{cid} is now '{st[cid]['status']}' ({n} night{'s' if n != 1 else ''} observed)")
    return msgs


def edit_log_entry(db, uid, fields=None, tracklet=None, refit=True, dry_run=False):
    """Edit a log entry. fields: night, station, observer, status, mag, lim_mag, notes, cand ('' clears a value).
    tracklet: new tracklet text (replaces the positions it added; '' removes them); None leaves it unchanged."""
    L = db.log_get(uid)
    fields = {k: v for k, v in (fields or {}).items() if v is not None}
    new_cid = L["cand_id"]
    if fields.get("cand"):
        new_cid = db.resolve_id(str(fields["cand"]))
        if not new_cid:
            raise ValueError(f"unknown candidate {fields['cand']}")
    fields.pop("cand", None)
    null = [k for k in ("observer", "mag", "lim_mag", "notes") if fields.get(k) == ""]
    for k in null:
        fields.pop(k)
    for k in ("mag", "lim_mag"):
        if k in fields:
            v = _f(fields[k])
            if v is None:
                raise ValueError(f"{k} must be a number")
            fields[k] = v
    if fields.get("night"):
        fields["night"] = dt.date.fromisoformat(str(fields["night"])[:10]).isoformat()
    groups, warn = [], []
    norm = lambda t: "\n".join(l.rstrip() for l in (t or "").splitlines() if l.strip())
    if tracklet is not None and norm(tracklet) == norm(L.get("tracklet")):
        tracklet = None                     # unchanged
    if tracklet is not None:
        if tracklet.strip():
            res = log_tracklets(db, tracklet, fields.get("observer") or L["observer"], cand=new_cid, force_cand=True, dry_run=True)
            groups = res["groups"]
            if not groups:
                raise ValueError("no astrometry lines recognised in the tracklet")
            keys = sorted({(g["stn"], g["night"]) for g in groups})
            if len(keys) > 1:
                raise ValueError("the tracklet covers several nights or stations (" + ", ".join(f"{a} {b}" for a, b in keys)
                                 + "): keep one night here and log the others with 'Log tracklet'")
            stn, night = keys[0]
            lines = [l for g in groups for l in g["lines"]]
            mags = [g["mag"] for g in groups if g.get("mag") is not None]
            merged = dict(groups[0], n=sum(g["n"] for g in groups), lines=lines)
            auto = dict(station=stn, night=night, tracklet="\n".join(lines), notes=tracklet_notes(merged))
            if mags:
                auto["mag"] = float(np.mean(mags))
            if "status" not in fields:
                auto["status"] = "reported"
            if res.get("observer") and not L["observer"] and "observer" not in fields:
                auto["observer"] = res["observer"]
            for k in ("station", "night"):
                if k in fields and fields[k].upper() != auto[k].upper():
                    warn.append(f"{k} taken from the tracklet ({auto[k]}) instead of {fields[k]}")
                fields[k] = auto.pop(k)
            for k, v in auto.items():
                if k not in null:
                    fields.setdefault(k, v)
            for g in groups:
                warn += g["warnings"]
        else:
            fields["tracklet"] = ""
    if new_cid != L["cand_id"]:
        fields["cand_id"] = new_cid
    if "mag" in fields:
        fields["mag"] = round(fields["mag"], 2)

    def same(k, v):
        old = L.get(k)
        if isinstance(v, float) and old is not None:
            return abs(v - old) < 1e-6
        return (old or "") == (v or "") if isinstance(v, str) or v is None else old == v
    fields = {k: v for k, v in fields.items() if not same(k, v)}
    null = [k for k in null if L.get(k) is not None]
    changes = dict(fields, **{k: None for k in null})
    if dry_run:
        return dict(entry=L, groups=groups, changes=changes, warnings=warn, messages=[])
    if not changes:
        return dict(entry=L, groups=groups, changes={}, warnings=warn, messages=["nothing to change"])
    db.log_update(L["uuid"], _null=null, **fields)
    L2 = db.log_get(L["uuid"])
    msgs = [f"updated log entry {L['uuid'][:8]} ({', '.join(sorted(changes))})"] + [f"note: {w}" for w in warn]
    if tracklet is not None or new_cid != L["cand_id"]:
        cids, n = sync_entry_obs(db, L2)
        cids.add(L["cand_id"])
        msgs.append(f"{n} position{'s' if n != 1 else ''} now linked to this entry")
        if refit:
            msgs += _refit_msgs(db, cids, L2["uuid"])
    return dict(entry=L2, groups=groups, changes=changes, warnings=warn, messages=msgs)


def delete_log_entry(db, uid, keep_obs=False, refit=True):
    """Delete a log entry and (unless keep_obs) the positions its tracklet added.  The deletion is kept as a
    marker so that it reaches collaborators through log export/import."""
    L = db.log_get(uid)
    n = len(db.linked_obs(L["uuid"]))
    if keep_obs:
        db.x("UPDATE observations SET log_uuid=NULL WHERE log_uuid=?", (L["uuid"],))
    db.log_update(L["uuid"], deleted=1)
    msgs = [f"deleted log entry {L['uuid'][:8]} ({L['cand_id']} {L['night']} {L['station']} {L['status']})"]
    cids = {L["cand_id"]}
    if not keep_obs and n:
        sync_entry_obs(db, dict(L, deleted=1))
        msgs.append(f"removed the {n} position{'s' if n != 1 else ''} it had added")
        if refit:
            msgs += _refit_msgs(db, cids)
    elif keep_obs and n:
        msgs.append(f"kept its {n} position{'s' if n != 1 else ''} (now unlinked)")
    db.commit()
    return dict(messages=msgs)


# ----------------------------------------------------------------------------
# MPC "Where Are My Observations?" (WAMO)
# ----------------------------------------------------------------------------
WAMO_URL = os.environ.get("TNOTRACK_WAMO_URL", "https://data.minorplanetcenter.net/api/wamo")   # override only for testing
WAMO_WEB = "https://minorplanetcenter.net/wamo/"
WAMO_STATES = {"published": "#10b981", "identified": "#14b8a6", "processing": "#3b82f6", "itf": "#f59e0b",
               "problem": "#dc2626", "not_found": "#8a8f98", "other": "#6b7280"}
_WAMO_PROBLEMS = ("rejected", "deleted", "near-duplicate", "not_mp", "artificial")
_WAMO_LABEL = {"itf": "in the Isolated Tracklet File (ITF)", "neocp": "on the NEOCP/PCCP", "near-duplicate": "flagged as near-duplicates",
               "rejected": "rejected", "deleted": "deleted", "not_mp": "not a minor planet", "artificial": "suspected artificial",
               "isolated": "unidentified isolated"}


def wamo_http(ids, timeout=120):
    """One WAMO API request: GET with a JSON list of identifiers in the body."""
    req = urllib.request.Request(WAMO_URL, data=json.dumps(ids).encode("utf-8"), method="GET",
                                 headers={"Content-Type": "application/json", "Accept": "application/json",
                                          "User-Agent": f"tnotrack/{__version__}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _wkey(s):
    return re.sub(r"\s+", " ", (s or "").strip())


def wamo_identifiers(L):
    """Identifiers for one tracklet log entry: each 80-column line as submitted, plus 'trkSub stn'."""
    lines = [l.rstrip() for l in (L.get("tracklet") or "").splitlines() if l.strip()]
    ids, trk = [], set()
    for l in lines:
        if len(l) >= 56:
            ids.append(l.ljust(80) if len(l) <= 80 else l)
        l80 = l.ljust(80)
        desig = l80[5:12].strip() or l80[0:5].strip()
        stn = l80[77:80].strip() or (L.get("station") or "")
        if desig and stn:
            trk.add(f"{desig} {stn}")
    return ids + sorted(trk), len(lines)


def wamo_classify(rec):
    """(category, detail) for one WAMO observation record."""
    t = (rec.get("status_decoded") or "").strip()
    tl = t.lower()
    m = re.search(r"in the (\S+) processing queue", t)
    if m:
        return "queue", m.group(1)
    if "publication is pending" in tl or ("identified" in tl and "pending" in tl):
        return "identified", ""
    if "published" in tl or (not tl and (rec.get("status") or "").strip().upper() == "P"):
        return "published", ""
    for key, cat in (("isolated tracklet file", "itf"), ("(itf)", "itf"), ("neocp", "neocp"), ("pccp", "neocp"),
                     ("near-duplicate", "near-duplicate"), ("rejected", "rejected"), ("deleted", "deleted"),
                     ("not a minor planet", "not_mp"), ("artificial", "artificial"), ("unidentified isolated", "isolated")):
        if key in tl:
            return cat, ""
    return "other", t or (rec.get("status") or "?")


def wamo_summarize(recs, n_lines):
    cats, desigs, refs = {}, set(), set()
    for r in recs:
        cat, detail = wamo_classify(r)
        cats.setdefault(cat, []).append(detail)
        if (r.get("iau_desig") or "").strip():
            desigs.add(r["iau_desig"].strip())
        if cat == "published" and (r.get("ref") or "").strip():
            refs.add(str(r["ref"]).strip())
    n = len(recs)
    if n == 0:
        state = "not_found"
    elif set(cats) == {"published"}:
        state = "published"
    elif any(c in cats for c in _WAMO_PROBLEMS):
        state = "problem"
    elif "identified" in cats or "published" in cats:
        state = "identified"
    elif "itf" in cats or "isolated" in cats:
        state = "itf"
    elif "queue" in cats or "neocp" in cats:
        state = "processing"
    else:
        state = "other"
    D = ", ".join(sorted(desigs))
    parts = []
    for cat in ("published", "identified", "queue", "neocp", "itf", "isolated") + _WAMO_PROBLEMS + ("other",):
        if cat not in cats:
            continue
        k = len(cats[cat])
        if cat == "published":
            parts.append(f"{k} published" + (f" as {D}" if D else "") + (f" ({', '.join(sorted(refs))})" if refs else ""))
        elif cat == "identified":
            parts.append(f"{k} identified" + (f" as {D}" if D else "") + ", publication pending")
        elif cat == "queue":
            parts.append(f"{k} in the {', '.join(sorted(set(cats[cat])))} processing queue")
        elif cat == "other":
            parts.append(f"{k}: {'; '.join(sorted(set(cats[cat])))}")
        else:
            parts.append(f"{k} {_WAMO_LABEL[cat]}")
    if n == 0:
        parts = ["not found at the MPC yet (new submissions can take a while to appear; check the lines match what was sent)"]
    elif n < n_lines:
        parts.append(f"{n_lines - n} not found")
    return dict(state=state, summary="; ".join(parts), n_found=n, desig=D, ref=", ".join(sorted(refs)))


def wamo_check(db, cand_ids=None, include_published=False, fetch=None, chunk=400):
    """Query WAMO for the tracklets in the log, store the results per log entry, return messages."""
    fetch = fetch or wamo_http
    done = {r[0] for r in db.q("SELECT log_uuid FROM wamo_checks WHERE state='published'")}
    entries = [L for L in db.log_entries() if (L.get("tracklet") or "").strip()
               and (not cand_ids or L["cand_id"] in cand_ids) and (include_published or L["uuid"] not in done)]
    if not entries:
        return dict(checked=0, messages=["Nothing to check: no logged tracklets" + ("" if include_published else
                                         " that are not already published (use 'include published' to recheck them)")])
    idmap, nlines = {}, {}
    for L in entries:
        ids, nlines[L["uuid"]] = wamo_identifiers(L)
        for i in ids:
            idmap.setdefault(_wkey(i), (i, []))[1].append(L["uuid"])
    keys = list(idmap)
    found, malformed, errors = {}, [], []
    for k in range(0, len(keys), chunk):
        part = [idmap[x][0] for x in keys[k:k + chunk]]
        try:
            resp = fetch(part)
        except Exception as ex:
            errors.append(f"{type(ex).__name__}: {ex}")
            break
        for item in (resp or {}).get("found") or []:
            if isinstance(item, dict):
                for inp, recs in item.items():
                    found.setdefault(_wkey(inp), []).extend(recs or [])
        malformed += (resp or {}).get("malformed") or []
        if k + chunk < len(keys):
            time.sleep(0.3)                     # MPC asks for at most 5 requests per second
    if errors:
        return dict(checked=0, error=errors[0], messages=[f"WAMO query failed ({errors[0]}). Nothing was changed; "
                                                         f"you can also paste the lines at {WAMO_WEB}"])
    now = utc_iso_now()
    per = {L["uuid"]: {} for L in entries}
    for key, recs in found.items():
        for uid in (idmap.get(key) or (None, []))[1]:
            for rec in recs:
                per[uid][rec.get("obsid") or _wkey(rec.get("obs80")) or json.dumps(rec, sort_keys=True)] = (key, rec)
    msgs, counts = [], {}
    for L in entries:
        uid = L["uuid"]
        db.x("DELETE FROM wamo_results WHERE log_uuid=?", (uid,))
        for key, rec in per[uid].values():
            db.x("""INSERT INTO wamo_results(log_uuid,cand_id,input,obsid,obs80,status,status_decoded,iau_desig,ref,
                    submission_id,submission_block_id,queried_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                 (uid, L["cand_id"], idmap[key][0], rec.get("obsid"), rec.get("obs80"), rec.get("status"),
                  rec.get("status_decoded"), rec.get("iau_desig"), str(rec.get("ref") or "") or None,
                  rec.get("submission_id"), rec.get("submission_block_id"), now))
        sm = wamo_summarize([r for _, r in per[uid].values()], nlines[uid])
        db.x("INSERT OR REPLACE INTO wamo_checks(log_uuid,cand_id,queried_at,state,summary,n_found,n_lines,desig,ref) "
             "VALUES (?,?,?,?,?,?,?,?,?)", (uid, L["cand_id"], now, sm["state"], sm["summary"], sm["n_found"],
                                           nlines[uid], sm["desig"], sm["ref"]))
        counts[sm["state"]] = counts.get(sm["state"], 0) + 1
        msgs.append(f"{L['cand_id']} {L['night']} {L['station']}: {sm['summary']}")
    db.commit()
    head = f"Checked {len(entries)} tracklet{'s' if len(entries) != 1 else ''}: " + \
        ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in sorted(counts.items()))
    if malformed:
        msgs.append(f"{len(malformed)} identifier(s) not understood by WAMO, e.g. {malformed[0]}")
    return dict(checked=len(entries), counts=counts, messages=[head] + msgs)


def wamo_designations(db):
    """{cand_id: designation} where every WAMO record naming a designation agrees on a single one."""
    out = {}
    for cid, d in db.q("SELECT cand_id, group_concat(DISTINCT trim(iau_desig)) FROM wamo_results "
                       "WHERE iau_desig IS NOT NULL AND trim(iau_desig)!='' GROUP BY cand_id"):
        ds = [x for x in (d or "").split(",") if x]
        if len(ds) == 1 and ds[0].upper() != cid.upper():
            out[cid] = ds[0]
    return out


def wamo_payload(db):
    """WAMO status grouped by candidate (for the interface and the static report)."""
    st = candidate_status(db)
    checks = {r["log_uuid"]: dict(r) for r in db.q("SELECT * FROM wamo_checks")}
    obs = {}
    for r in db.q("SELECT log_uuid, obs80, status, status_decoded, iau_desig, ref FROM wamo_results ORDER BY obs80"):
        obs.setdefault(r["log_uuid"], []).append(dict(obs80=(r["obs80"] or "").rstrip(), status=r["status"],
                                                      text=r["status_decoded"], desig=r["iau_desig"], ref=r["ref"]))
    sugg = wamo_designations(db)
    by = {}
    for L in db.log_entries():
        if not (L.get("tracklet") or "").strip():
            continue
        c = db.candidate(L["cand_id"]) or {}
        g = by.setdefault(L["cand_id"], dict(cid=L["cand_id"], status=st.get(L["cand_id"], {}).get("status", "open"),
                                             priority=bool(st.get(L["cand_id"], {}).get("priority")),
                                             designation=c.get("designation"), suggested=sugg.get(L["cand_id"]), entries=[]))
        g["entries"].append(dict(uuid=L["uuid"], night=L["night"], station=L["station"], observer=L["observer"],
                                 n_lines=len([l for l in L["tracklet"].splitlines() if l.strip()]), tracklet=L["tracklet"],
                                 check=checks.get(L["uuid"]), obs=obs.get(L["uuid"], [])))
    rows = sorted(by.values(), key=lambda g: g["cid"])
    for g in rows:
        g["entries"].sort(key=lambda e: e["night"] or "")
    last = db.q("SELECT max(queried_at) FROM wamo_checks")[0][0]
    return dict(candidates=rows, web=WAMO_WEB, last=last, colors=WAMO_STATES)


# ----------------------------------------------------------------------------
# Downloads
# ----------------------------------------------------------------------------
def http_get(url, timeout=90, retries=3):
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": f"tnotrack/{__version__}"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            last = e
        except Exception as e:  # network hiccup
            last = e
        time.sleep(1.5 * (k + 1))
    raise last


def parse_obscodes(text):
    out = []
    for line in html.unescape(re.sub(r"<[^>]+>", "", text)).splitlines():
        if len(line) < 30:
            continue
        code = line[0:3]
        if not re.fullmatch(r"[0-9A-Z]{3}", code):
            continue
        try:
            lon, rc, rs = float(line[4:13]), float(line[13:21]), float(line[21:30])
        except ValueError:
            continue
        out.append((code, lon, rc, rs, line[30:].strip()))
    return out


def sync_dataset(db, source=None, cache_dir=None, refresh=False, workers=8, log=print):
    src = source or HF_BASE
    local = os.path.isdir(src)
    cache_dir = Path(cache_dir) if cache_dir else db.path.parent / "dataset"

    def get(path):
        if local:
            p = Path(src) / path
            return p.read_bytes() if p.exists() else None
        lp = cache_dir / path
        if lp.exists() and not refresh:
            return lp.read_bytes()
        try:
            data = http_get(src.rstrip("/") + "/" + path)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_bytes(data)
        return data

    raw = get("candidates.csv")
    if raw is None:
        raise SystemExit(f"candidates.csv not found at {src}")
    cands = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    for c in cands:
        cid = (c.get("id") or "").strip()
        if not cid:
            continue
        vals = dict(H=_f(c.get("H")), d_low=_f(c.get("D_km_low")), d_high=_f(c.get("D_km_high")),
                    arc_years=_f(c.get("arc_years")), nights=_f(c.get("nights")), a=_f(c.get("a_au")),
                    e=_f(c.get("e")), i=_f(c.get("i_deg")), node=_f(c.get("node_deg")),
                    argperi=_f(c.get("argperi_deg")), nu=_f(c.get("true_anomaly_deg")),
                    epoch_tdb=_f(c.get("epoch_mjd_tdb")), evidence=c.get("evidence"),
                    chance_flag=c.get("chance_test_flag"), orbit_complete=c.get("orbit_complete"))
        if db.candidate(cid):
            db.x("UPDATE candidates SET " + ", ".join(f"{k}=?" for k in vals) + " WHERE id=?", list(vals.values()) + [cid])
        else:
            db.x("INSERT INTO candidates(id," + ",".join(vals) + ") VALUES (?" + ",?" * len(vals) + ")",
                 [cid] + list(vals.values()))
    ids = [c["id"].strip() for c in cands if c.get("id")]
    log(f"{len(ids)} candidates in candidates.csv; fetching per-object files ...")

    def fetch(cid):
        return cid, get(f"bodies/{cid}/positions.psv"), get(f"bodies/{cid}/orbit.json")

    added = total = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, (cid, psv, oj) in enumerate(ex.map(fetch, ids), 1):
            if oj:
                try:
                    db.x("INSERT OR REPLACE INTO ds_orbits(id,json) VALUES(?,?)", (cid, json.dumps(json.loads(oj))))
                except json.JSONDecodeError:
                    log(f"  {cid}: orbit.json unreadable")
            if psv:
                for o in map(_ades_to_obs, parse_ades_psv(psv.decode("utf-8", "replace"))):
                    if o:
                        total += 1
                        added += db.add_observation(cid, o, "dataset")
            if k % 20 == 0:
                log(f"  {k}/{len(ids)}")
    db.set_meta("dataset_source", src)
    db.set_meta("dataset_synced", utc_iso_now())
    db.commit()
    return dict(candidates=len(ids), observations=total, new_observations=added)


# ----------------------------------------------------------------------------
# Orbit fitting driver
# ----------------------------------------------------------------------------
def fit_candidate(db, cid, reject=True):
    rows = db.observations(cid)
    if len(rows) < 3:
        return None, "fewer than 3 observations"
    os_ = ObsSet(rows, db.site)
    guesses = []
    prev = db.orbit(cid)
    if prev is not None:
        guesses.append(("previous fit", prev["x"], prev["epoch"]))
    ds = db.ds_orbit(cid) or {}
    p, ep = ds.get("p"), _f(ds.get("epoch_tdb"))
    if p is not None and ep is not None and len(p) == 6:
        p = np.array(p, float)
        if ep > 2400000:
            ep -= 2400000.5
        guesses.append(("dataset orbit.json", p, ep))
        guesses.append(("dataset orbit.json (ecliptic axes)", np.r_[ecl_to_eq(p[:3]), ecl_to_eq(p[3:])], ep))
    c = db.candidate(cid) or {}
    if all(c.get(k) is not None for k in ("a", "e", "i", "node", "argperi", "nu", "epoch_tdb")) and 0 <= c["e"] < 1:
        try:
            guesses.append(("candidates.csv elements",
                            elements_to_state(c["a"], c["e"], c["i"], c["node"], c["argperi"], c["nu"]), c["epoch_tdb"]))
        except (ValueError, ZeroDivisionError):
            pass
    scored = [(quick_rms(os_, g[1], g[2]), g) for g in guesses]
    if not scored or min(s[0] for s in scored) > 30:
        scored += [(quick_rms(os_, g[1], g[2]), g) for g in ranging_guesses(os_)]
    if not scored:
        return None, "no initial orbit"
    rms0, (label, x0, ep0) = min(scored, key=lambda s: s[0])
    prior = None
    if os_.arc_days < 90 and label.startswith("dataset") and ds.get("cov") is not None:
        try:
            C = np.array(ds["cov"], float)
            if "ecliptic" in label:
                R = np.zeros((6, 6))
                R[:3, :3] = R[3:, 3:] = R_ECL2EQ
                C = R @ C @ R.T
            Lc = np.linalg.cholesky(np.linalg.inv(C))
            prior = (np.asarray(x0, float).copy(), Lc.T)
        except (np.linalg.LinAlgError, ValueError):
            prior = None
    try:
        res = fit_orbit(os_, x0, ep0, prior=prior, reject=reject)
    except RuntimeError as e:
        return None, f"fit failed: {e}"
    if not np.isfinite(res.rms) or res.rms > max(rms0, 1.0) * 1.5:
        return None, f"fit did not converge (rms {res.rms:.2f}\" from start {rms0:.2f}\")"
    db.save_orbit(cid, res, os_, label)
    db.commit()
    warn = f" (unknown station codes {sorted(os_.unknown_sites)} treated as geocentric; run `obscodes`)" if os_.unknown_sites else ""
    return res, label + warn


# ----------------------------------------------------------------------------
# Recovery status
# ----------------------------------------------------------------------------
# open: nothing yet; planned: someone plans it; attempted: looked for, not seen;
# reported: observed on exactly one night; recovered: observed on two or more nights.
STATUS_RANK = {"open": 0, "planned": 1, "attempted": 2, "reported": 3, "recovered": 4}
STATUS_COLORS = {"open": "#8a8f98", "planned": "#3b82f6", "attempted": "#f59e0b",
                 "reported": "#8b5cf6", "recovered": "#10b981"}
STATUS_HELP = {"open": "no activity", "planned": "planned by a station", "attempted": "searched, not seen",
               "reported": "observed on 1 night", "recovered": "observed on ≥2 nights"}
OBSERVED_LOG = ("detected", "measured", "reported")


def candidate_status(db):
    """Recovery status from the log and the network astrometry.  A night counts as observed when a log entry
    says detected/measured/reported, or when network astrometry accepted by the orbit fit exists for it."""
    pri = db.priorities()
    asg = db.assignments()
    st = {cid: dict(status="open", observers=set(), stations=set(), nights=set(), last_net=None, last_log=None,
                    n_log=0, n_net_obs=0, priority=cid in pri, assigned=asg.get(cid, []), _act=0)
          for cid in db.candidate_ids()}
    for r in db.q("SELECT * FROM log WHERE COALESCE(deleted,0)=0 ORDER BY night"):
        s = st.get(r["cand_id"])
        if s is None:
            continue
        s["n_log"] += 1
        s["last_log"] = r["night"]
        if r["observer"]:
            s["observers"].add(r["observer"])
        if r["station"]:
            s["stations"].add(r["station"])
        s["_act"] = max(s["_act"], {"planned": 1, "attempted": 2, "not_found": 2}.get(r["status"], 0))
        if r["status"] in OBSERVED_LOG and r["night"]:
            s["nights"].add(r["night"][:10])
    rejected = set()
    for r in db.q("SELECT rejected FROM orbits"):
        rejected.update(json.loads(r[0] or "[]"))
    for r in db.q("SELECT oid, cand_id, mjd_utc, stn FROM observations WHERE source != 'dataset' AND excluded=0"):
        s = st.get(r["cand_id"])
        if s is None or r["oid"] in rejected:   # positions the orbit fit rejects don't count
            continue
        s["n_net_obs"] += 1
        s["nights"].add(night_of(db, r["mjd_utc"], r["stn"]))
        s["stations"].add(r["stn"])
        s["last_net"] = max(s["last_net"] or 0, r["mjd_utc"])
    for s in st.values():
        n = len(s["nights"])
        s["status"] = "recovered" if n >= 2 else "reported" if n == 1 else ["open", "planned", "attempted"][s.pop("_act")]
        s.pop("_act", None)
        if s["nights"]:
            s["last_net"] = max(s["last_net"] or 0, iso_to_mjd(max(s["nights"])) + 1.0)
    return st


# ----------------------------------------------------------------------------
# Night planner
# ----------------------------------------------------------------------------
def alt_series(site, vec, mjd_utc):
    """Altitude (deg) of J2000 direction vectors vec (g,3) at matching times (g,)."""
    vd = j2000_to_date(vec, utc_to_tt(mjd_utc))
    ra, dec = vec_to_radec(vd)
    H = site.lst(mjd_utc) - ra
    phi = math.radians(site.lat)
    return np.degrees(np.arcsin(np.clip(math.sin(phi) * np.sin(dec) + math.cos(phi) * np.cos(dec) * np.cos(H), -1, 1)))


def sun_moon(site, mjd_utc, ra_deg, dec_deg):
    """Sun and Moon altitude (deg), Moon-candidate separation (deg) and Moon illuminated fraction at the
    given UTC times for a candidate at ra/dec (deg, one value per time).  Moon position is topocentric."""
    t = np.atleast_1d(np.asarray(mjd_utc, float))
    tdb = utc_to_tdb(t)
    sun = -earth_helio(tdb)
    moon = moon_geo(tdb) - site.geo_pos(t)
    obj = radec_to_vec(np.radians(np.atleast_1d(ra_deg)), np.radians(np.atleast_1d(dec_deg)))
    mu = moon / np.linalg.norm(moon, axis=1)[:, None]
    su = sun / np.linalg.norm(sun, axis=1)[:, None]
    out = dict(moon_sep=np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", obj, mu), -1, 1))),
               moon_illum=(1 - np.einsum("ij,ij->i", su, mu)) / 2)
    if site.geocentric:
        out.update(sun_alt=np.full(len(t), np.nan), moon_alt=np.full(len(t), np.nan))
    else:
        out.update(sun_alt=alt_series(site, sun, t), moon_alt=alt_series(site, moon, t))
    return out


def moon_sky_brightening(moon_alt, obj_alt, sep_deg, illum, k_ext=0.20):
    """Sky brightening by the Moon at the target, V mag/arcsec^2 (>= 0), from Krisciunas & Schaefer (1991, PASP 103, 1033).
    moon_alt, obj_alt, sep_deg in degrees; illum = Moon illuminated fraction; k_ext = V extinction (mag/airmass)."""
    moon_alt, obj_alt = np.asarray(moon_alt, float), np.asarray(obj_alt, float)
    sep, illum = np.asarray(sep_deg, float), np.asarray(illum, float)
    alpha = np.degrees(np.arccos(np.clip(2 * illum - 1, -1, 1)))            # lunar phase angle, 0 = full
    istar = 10 ** (-0.4 * (3.84 + 0.026 * alpha + 4e-9 * alpha ** 4))
    f = 10 ** 5.36 * (1.06 + np.cos(np.radians(sep)) ** 2) + 10 ** (6.15 - sep / 40)
    X = lambda z: (1 - 0.96 * np.sin(np.radians(z)) ** 2) ** -0.5
    zm = 90 - np.clip(moon_alt, 0, 90)
    z = 90 - np.clip(obj_alt, 5, 90)                                       # target near the horizon: cap at 85 deg
    bm = np.where(moon_alt > 0, f * istar * 10 ** (-0.4 * k_ext * X(zm)) * (1 - 10 ** (-0.4 * k_ext * X(z))), 0.0)
    b0 = 79.0 * 10 ** (-0.4 * k_ext * (X(z) - 1)) * X(z)                   # dark sky, 21.6 mag/arcsec^2 at zenith (nL)
    return 2.5 * np.log10((bm + b0) / b0)


def resolve_night(site, date_arg):
    if not date_arg or date_arg in ("tonight", "today", "now"):
        loc = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=site.tz_hours)
        if loc.hour < 12:
            loc -= dt.timedelta(days=1)
        return loc.date()
    return dt.date.fromisoformat(date_arg[:10])


def night_info(site, date, sun_limit=-18.0, step_min=5):
    mjd_date = datetime_to_mjd(dt.datetime(date.year, date.month, date.day))
    start = mjd_date + 0.5 - site.lon_signed / 360.0          # local mean noon, UTC
    grid = start + np.arange(0, 1440 + step_min, step_min) / 1440.0
    tdb = utc_to_tdb(grid)
    sun = -earth_helio(tdb)
    moon = moon_geo(tdb)
    sun_alt = alt_series(site, sun, grid)
    moon_alt = alt_series(site, moon, grid)
    cosel = np.einsum("ij,ij->i", sun, moon) / np.linalg.norm(sun, axis=1) / np.linalg.norm(moon, axis=1)
    illum = (1 - cosel) / 2
    dark = sun_alt < sun_limit
    info = dict(grid=grid, dark=dark, sun_alt=sun_alt, moon_alt=moon_alt, moon_vec=moon, illum=illum,
                step_min=step_min, sun_limit=sun_limit, date=date.isoformat())
    if dark.any():
        di = np.where(dark)[0]
        info.update(dark_start=grid[di[0]], dark_end=grid[di[-1]], dark_hours=len(di) * step_min / 60.0,
                    tmid=float(grid[di].mean()), moon_illum=float(illum[di].mean()),
                    moon_up_hours=float((moon_alt[di] > 0).sum() * step_min / 60.0))
    else:
        info.update(dark_start=None, dark_end=None, dark_hours=0.0, tmid=float(grid[len(grid) // 2]),
                    moon_illum=float(illum[len(grid) // 2]), moon_up_hours=0.0)
    info["sun_vec_mid"] = -earth_helio(utc_to_tdb(np.array([info["tmid"]])))[0]
    info["moon_vec_mid"] = moon_geo(utc_to_tdb(np.array([info["tmid"]])))[0]
    return info


def plan_night(db, site, date, lim_mag=None, min_alt=None, fov=None, sun_limit=-18.0, status=None, ids=None):
    cfg = db.station_cfg(site.code)
    lim = lim_mag if lim_mag is not None else (cfg.get("lim_mag") or 22.0)
    min_alt = min_alt if min_alt is not None else (cfg.get("min_alt") or 25.0)
    fov = fov if fov is not None else (cfg.get("fov_arcmin") or 20.0)
    ni = night_info(site, date, sun_limit)
    meta = dict(site=site, date=date.isoformat(), lim=lim, min_alt=min_alt, fov=fov, night=ni)
    status = status if status is not None else candidate_status(db)
    grid, dark, step = ni["grid"], ni["dark"], ni["step_min"]
    rows = []
    for orb in db.orbits(ids):
        cid = orb["cand_id"]
        try:
            e = ephemeris(orb, site, [ni["tmid"]])
        except Exception as ex:  # pragma: no cover
            rows.append(dict(cid=cid, error=str(ex), observable=False, faint=False, score=-999, tags=[]))
            continue
        ra, dec = float(e["ra"][0]), float(e["dec"][0])
        alt = site.altitude([ra], [dec], grid)[0]
        altd = np.where(dark, alt, -90.0)
        above = altd >= min_alt
        hours = above.sum() * step / 60.0
        ib = int(np.argmax(altd))
        maxalt = float(altd[ib]) if dark.any() else float("nan")
        v = radec_to_vec(math.radians(ra), math.radians(dec))
        mv = ni["moon_vec"][ib]
        moon_sep = math.degrees(math.acos(np.clip(v @ mv / np.linalg.norm(mv), -1, 1)))
        V = float(e["V"][0])
        margin = lim - V if math.isfinite(V) else float("nan")
        smaj = float(e["smaj"][0])
        s = st = status.get(cid, {})
        c = db.candidate(cid) or {}
        b = float(galactic_latitude(ra, dec))
        score, tags = 0.0, []
        score += SCORE["visibility"] * min(hours / 3.0, 1.0)
        if math.isfinite(maxalt):
            score += SCORE["altitude"] * float(np.clip((maxalt - min_alt) / max(1.0, 60 - min_alt), 0, 1))
        if math.isfinite(margin):
            score += SCORE["magnitude"] * float(np.clip(margin / 1.5, 0, 1))
            if 0 <= margin < 0.3:
                tags.append("near limit")
        if (orb.get("arc_days") or 0) < 365 or (c.get("nights") or 99) < 6:
            score += SCORE["short_arc"]
            tags.append("short arc")
        if st.get("status", "open") in ("open", "planned", "attempted"):
            score += SCORE["never_recovered"]
            tags.append("not yet recovered")
        nn = len(st.get("nights", ()))
        since = ni["tmid"] - st["last_net"] if st.get("last_net") else None
        if nn == 1:
            score += SCORE["second_night"] * (1.0 if since is not None and since < 30 else 0.6)
            tags.append("needs 2nd night")
        if nn >= 2 and since is not None and since < 10:
            score += SCORE["recently_done"]
            tags.append("observed recently")
        if ni["moon_alt"][ib] > 0 and ni["illum"][ib] > 0.4 and moon_sep < 40:
            score += SCORE["moon"] * float(ni["illum"][ib])
            tags.append(f"Moon {moon_sep:.0f}°")
        if abs(b) < 10:
            score += SCORE["crowded"]
            tags.append(f"crowded |b|={abs(b):.0f}°")
        if math.isfinite(smaj) and 3 * smaj > fov * 60 / 2:
            score += SCORE["big_uncertainty"]
            tags.append(f"3σ={3 * smaj:.0f}\" > ½FOV")
        pri = bool(st.get("priority"))
        assigned = st.get("assigned", [])
        if pri:
            score += SCORE["priority"]
            tags.insert(0, "★ priority")
        if site.code in assigned:
            score += SCORE["assigned_here"]
            tags.insert(0, f"assigned to {site.code}")
        elif assigned:
            score += SCORE["assigned_elsewhere"]
            tags.append("assigned to " + ", ".join(assigned))
        win = (grid[np.where(above)[0][0]], grid[np.where(above)[0][-1]]) if above.any() else (None, None)
        rows.append(dict(cid=cid, score=score, tags=tags, ra=ra, dec=dec, V=V, margin=margin, maxalt=maxalt,
                         tbest=float(grid[ib]), hours=hours, win=win, rate=float(e["rate"][0]),
                         rate_pa=float(e["rate_pa"][0]), smaj=smaj, smin=float(e["smin"][0]),
                         unc_pa=float(e["unc_pa"][0]), moon_sep=moon_sep, b=b, elong=float(e["elong"][0]),
                         delta=float(e["delta"][0]), r=float(e["r"][0]), status=st.get("status", "open"),
                         nights=nn, last_net=st.get("last_net"), observable=hours > 0, priority=pri, assigned=assigned,
                         faint=bool(math.isfinite(margin) and margin < 0), orb=orb))
    rows.sort(key=lambda r: (not (r["observable"] and not r["faint"]), -r["score"]))
    return rows, meta


# ----------------------------------------------------------------------------
# Text output helpers
# ----------------------------------------------------------------------------
def fmt(v, f="{:.1f}", na="-"):
    if v is None:
        return na
    try:
        if isinstance(v, float) and not math.isfinite(v):
            return na
    except TypeError:
        pass
    return f.format(v)


def fsig(v):
    """Uncertainty in arcsec with sensible precision."""
    if v is None or not math.isfinite(v):
        return "-"
    return f"{v:.2f}" if v < 1 else (f"{v:.1f}" if v < 10 else f"{v:.0f}")


def hm(mjd, tz=0.0):
    """HH:MM, rounded to the nearest minute."""
    return "-" if mjd is None else mjd_to_datetime(round((mjd + tz / 24.0) * 1440) / 1440).strftime("%H:%M")


def print_table(headers, rows, out=sys.stdout):
    w = [len(h) for h in headers]
    for r in rows:
        for k, c in enumerate(r):
            w[k] = max(w[k], len(str(c)))
    out.write("  ".join(h.ljust(w[k]) for k, h in enumerate(headers)) + "\n")
    out.write("  ".join("-" * w[k] for k in range(len(headers))) + "\n")
    for r in rows:
        out.write("  ".join(str(c).ljust(w[k]) for k, c in enumerate(r)) + "\n")


def night_summary(meta):
    s, ni = meta["site"], meta["night"]
    tz = s.tz_hours
    if ni["dark_start"] is None:
        return f"{s.code} {s.name} - night of {meta['date']}: no darkness below {ni['sun_limit']}°"
    return (f"{s.code} {s.name} - night of {meta['date']} | dark (Sun<{ni['sun_limit']:.0f}°) "
            f"{hm(ni['dark_start'])}-{hm(ni['dark_end'])} UT, {ni['dark_hours']:.1f} h | Moon {ni['moon_illum'] * 100:.0f}% lit, up {ni['moon_up_hours']:.1f} h of dark "
            f"| limit V={meta['lim']:.1f}, min alt {meta['min_alt']:.0f}°, FOV {meta['fov']:.0f}'")


# ----------------------------------------------------------------------------
# HTML
# ----------------------------------------------------------------------------
_A_GAL = np.array([[-0.0548755604, -0.8734370902, -0.4838350155],
                   [0.4941094279, -0.4448296300, 0.7469822445],
                   [-0.8676661490, -0.1980763734, 0.4559837762]])

CSS = """
:root{--bg:#fbfbfa;--fg:#1d1f23;--mut:#6b7079;--line:#e3e4e6;--card:#fff;--acc:#2563eb;--hl:#f3f6fd}
@media (prefers-color-scheme:dark){:root{--bg:#15171a;--fg:#e6e7e9;--mut:#9aa0a8;--line:#2b2f35;--card:#1c1f23;--acc:#7aa2ff;--hl:#1f2632}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1400px;margin:0 auto;padding:24px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 8px}h3{font-size:15px;margin:16px 0 6px}
.mut{color:var(--mut)}.small{font-size:12px}a{color:var(--acc);text-decoration:none}a:hover{text-decoration:underline}
.cards{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:120px}
.card b{display:block;font-size:22px;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;background:var(--card);font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:5px 7px;text-align:left;vertical-align:top;white-space:nowrap}
th{font-weight:600;font-size:12px;color:var(--mut);position:sticky;top:0;background:var(--card);cursor:pointer;user-select:none}
tr:hover td{background:var(--hl)}td.wrap{white-space:normal;min-width:230px}.num{text-align:right}
.pill{display:inline-block;border-radius:999px;padding:0 8px;font-size:12px;color:#fff}
.tag{display:inline-block;border:1px solid var(--line);border-radius:6px;padding:0 5px;margin:1px 2px 1px 0;font-size:11px;color:var(--mut)}
.dim td{opacity:.5}.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:10px}
details{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:6px 0;padding:6px 12px}
details summary{cursor:pointer}pre{font:12px/1.4 ui-monospace,Menlo,Consolas,monospace;overflow-x:auto;margin:6px 0}
form.inline{display:flex;flex-wrap:wrap;gap:8px;align-items:end;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin:8px 0}
form.inline label{display:flex;flex-direction:column;font-size:12px;color:var(--mut)}
input,select,textarea,button{font:inherit;color:var(--fg);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:4px 6px}
button{background:var(--acc);color:#fff;border:0;cursor:pointer}button.sec{background:transparent;color:var(--acc);border:1px solid var(--line)}
svg text{fill:var(--mut);font-size:10px}.filter{margin:8px 0;width:260px}
table.asgtab th{position:static;cursor:default;white-space:normal}table.asgtab .pill{margin:1px 2px}
"""

JS = """
document.querySelectorAll('table.sortable').forEach(t=>{t.querySelectorAll('th').forEach((th,i)=>{th.addEventListener('click',()=>{
 const tb=t.tBodies[0];const rows=[...tb.rows];const asc=th.dataset.asc!=='1';th.dataset.asc=asc?'1':'0';
 const val=r=>{const c=r.cells[i];const v=c.dataset.v!==undefined?c.dataset.v:c.textContent.trim();const n=parseFloat(v);return isNaN(n)?v.toLowerCase():n};
 rows.sort((a,b)=>{const x=val(a),y=val(b);return (x>y?1:x<y?-1:0)*(asc?1:-1)});rows.forEach(r=>tb.appendChild(r));});});});
document.querySelectorAll('input.filter').forEach(inp=>{inp.addEventListener('input',()=>{const q=inp.value.toLowerCase();
 document.querySelectorAll(inp.dataset.target+' tbody tr').forEach(r=>{r.style.display=r.textContent.toLowerCase().includes(q)?'':'none'});});});
function logFor(cid){const s=document.getElementById('log-cand');if(!s)return;s.value=cid;document.getElementById('logform').scrollIntoView({behavior:'smooth'});}
"""


def _e(s):
    return html.escape("" if s is None else str(s))


def pill(status):
    return f'<span class="pill" style="background:{STATUS_COLORS.get(status, "#888")}">{_e(status)}</span>'


def sky_svg(points, plans):
    W, H = 720, 360
    X = lambda ra: (360 - ra) * 2
    Y = lambda dec: (90 - dec) * 2
    out = [f'<svg viewBox="-30 -8 {W + 40} {H + 28}" style="width:100%;max-width:900px" xmlns="http://www.w3.org/2000/svg">',
           f'<rect x="0" y="0" width="{W}" height="{H}" fill="none" stroke="currentColor" stroke-opacity=".2"/>']
    for d in range(-60, 61, 30):
        out.append(f'<line x1="0" x2="{W}" y1="{Y(d)}" y2="{Y(d)}" stroke="currentColor" stroke-opacity=".12"/>'
                   f'<text x="-4" y="{Y(d) + 3}" text-anchor="end">{d:+d}°</text>')
    for h in range(0, 24, 2):
        out.append(f'<line y1="0" y2="{H}" x1="{X(h * 15)}" x2="{X(h * 15)}" stroke="currentColor" stroke-opacity=".12"/>'
                   f'<text x="{X(h * 15)}" y="{H + 12}" text-anchor="middle">{h}h</text>')

    def curve(vecs, color, label, dash=""):
        ra, dec = vec_to_radec(vecs)
        ra, dec = np.degrees(ra), np.degrees(dec)
        segs, cur = [], []
        for k in range(len(ra)):
            if cur and abs(ra[k] - ra[k - 1]) > 180:
                segs.append(cur)
                cur = []
            cur.append(f"{X(ra[k]):.1f},{Y(dec[k]):.1f}")
        segs.append(cur)
        s = "".join(f'<polyline points="{" ".join(c)}" fill="none" stroke="{color}" stroke-width="1" stroke-dasharray="{dash}"><title>{label}</title></polyline>' for c in segs if len(c) > 1)
        return s

    lam = np.radians(np.linspace(0, 360, 361))
    out.append(curve(ecl_to_eq(np.stack([np.cos(lam), np.sin(lam), 0 * lam], -1)), "#d4a017", "ecliptic"))
    out.append(curve(np.stack([np.cos(lam), np.sin(lam), 0 * lam], -1) @ _A_GAL, "#9b59b6", "galactic plane", "3 3"))
    for k_site, (site, meta) in enumerate(plans):
        dmin = site.lat - 90 + meta["min_alt"]
        out.append(f'<line x1="0" x2="{W}" y1="{Y(dmin)}" y2="{Y(dmin)}" stroke="#e11d48" stroke-dasharray="5 4" stroke-opacity=".6"/>'
                   f'<text x="{W - 4 - 150 * k_site}" y="{Y(dmin) - 3}" text-anchor="end">{_e(site.code)}: transit alt {meta["min_alt"]:.0f}°</text>')
    if plans:
        ni = plans[0][1]["night"]
        for vec, name, col in ((ni["sun_vec_mid"], "Sun", "#f59e0b"), (ni["moon_vec_mid"], "Moon", "#94a3b8")):
            ra, dec = vec_to_radec(vec)
            out.append(f'<circle cx="{X(math.degrees(ra)):.1f}" cy="{Y(math.degrees(dec)):.1f}" r="7" fill="{col}" fill-opacity=".7"><title>{name}</title></circle>')
    for p in points:
        out.append(f'<a href="#cand-{_e(p["cid"])}"><circle cx="{X(p["ra"]):.1f}" cy="{Y(p["dec"]):.1f}" r="3.6" '
                   f'fill="{STATUS_COLORS.get(p["status"], "#888")}" stroke="#000" stroke-opacity=".25">'
                   f'<title>{_e(p["cid"])} V={fmt(p.get("V"), "{:.1f}")} {_e(p["status"])}</title></circle></a>')
    out.append("</svg>")
    return "".join(out)


def plan_table_html(rows, meta, interactive=False, show_all=False):
    s = meta["site"]
    tz = s.tz_hours
    fov = meta["fov"]
    hdr = ["#", "ID", "Score", "V", "Margin", "Best UT", "Max alt", "Hours", "Window UT", "Hrs next n", "Nights ≥1h", "RA (J2000)", "Dec",
           "Rate \"/h", "PA", "1σ unc \" (maj×min@PA)", "3σ/½FOV", "Moon°", "Status", "Nights", "Notes"]
    if interactive:
        hdr.append("")
    notes_i = hdr.index("Notes")
    days = next((r.get("window_days") for r in rows if r.get("window_days")), None)
    hdr = [f"Hrs next {days} n" if (x == "Hrs next n" and days) else x for x in hdr]
    h = ['<div class="scroll"><table class="sortable"><thead><tr>' + "".join(f"<th>{_e(x)}</th>" for x in hdr) + "</tr></thead><tbody>"]
    k = 0
    for r in rows:
        if r.get("error"):
            continue
        ok = r["observable"] and not r["faint"]
        if not ok and not show_all:
            continue
        k += 1
        frac = 3 * r["smaj"] / (fov * 60 / 2) if math.isfinite(r["smaj"]) else float("nan")
        cells = [
            (k, k), (f'<a href="#cand-{_e(r["cid"])}">{_e(r["cid"])}</a>', r["cid"]), (fmt(r["score"], "{:.0f}"), r["score"]),
            (fmt(r["V"], "{:.1f}"), r["V"]), (fmt(r["margin"], "{:+.1f}"), r["margin"]),
            (hm(r["tbest"]), r["tbest"]), (fmt(r["maxalt"], "{:.0f}°"), r["maxalt"]),
            (fmt(r["hours"], "{:.1f}"), r["hours"]),
            (f'{hm(r["win"][0])}–{hm(r["win"][1])}' if r["win"][0] else "–", r["win"][0] or 0),
            (fmt(r.get("hours_win"), "{:.0f}"), r.get("hours_win")), (r.get("nights_win", "–"), r.get("nights_win")),
            (ra_hms(r["ra"], 1), r["ra"]), (dec_dms(r["dec"], 0), r["dec"]), (fmt(r["rate"], "{:.2f}"), r["rate"]),
            (fmt(r["rate_pa"], "{:.0f}"), r["rate_pa"]),
            (f'{fsig(r["smaj"])}×{fsig(r["smin"])}@{fmt(r["unc_pa"], "{:.0f}")}', r["smaj"]),
            (fmt(frac, "{:.2f}"), frac), (fmt(r["moon_sep"], "{:.0f}"), r["moon_sep"]),
            (pill(r["status"]), STATUS_RANK.get(r["status"], 0)), (r["nights"], r["nights"]),
            ("".join(f'<span class="tag">{_e(t)}</span>' for t in r["tags"]), len(r["tags"])),
        ]
        if interactive:
            cells.append((f'<button class="sec" onclick="logFor(\'{_e(r["cid"])}\')">log</button>', ""))
        cls = "" if ok else ' class="dim"'
        h.append(f"<tr{cls}>" + "".join(f'<td data-v="{_e(v)}"' + (' class="wrap"' if i == notes_i else "") + f">{c}</td>"
                                        for i, (c, v) in enumerate(cells)) + "</tr>")
    h.append("</tbody></table></div>")
    if k == 0:
        return '<p class="mut">No candidate passes the visibility and magnitude limits for this night.</p>'
    return "".join(h)


def candidate_section(db, cid, orb, st, eph_row, interactive):
    c = db.candidate(cid) or {}
    obs = db.observations(cid)
    log = db.log_entries(cid)
    n_ds = sum(1 for o in obs if o["source"] == "dataset")
    parts = [f'<details id="cand-{_e(cid)}"><summary><b>{_e(cid)}</b>{" ★" if st.get("priority") else ""} {pill(st.get("status", "open"))} '
             + (f'<span class="tag">assigned: {_e(", ".join(st["assigned"]))}</span> ' if st.get("assigned") else "")
             + f'<span class="mut">H={fmt(c.get("H"), "{:.2f}")} · {len(obs)} obs ({n_ds} dataset, {len(obs) - n_ds} network)'
             + (f' · V≈{eph_row["V"]:.1f}' if eph_row and math.isfinite(eph_row["V"]) else "")
             + (f' · {_e(c["designation"])}' if c.get("designation") else "") + "</span></summary>"]
    if orb is not None:
        el = state_to_elements(orb["x"])
        parts.append(f'<p class="small">Fit ({_e(orb["guess"])}; {_e(orb["fitted_at"])}): rms {fmt(orb["rms"], "{:.3f}")}" '
                     f'from {orb["n_used"]}/{orb["n_total"]} obs, arc {orb["arc_days"] / 365.25:.2f} yr '
                     f'({mjd_to_iso(orb["first_mjd"], 0)[:10]} → {mjd_to_iso(orb["last_mjd"], 0)[:10]}). '
                     f'Heliocentric osculating at MJD {orb["epoch"]:.1f} TDB: a={fmt(el["a"], "{:.2f}")} au, e={el["e"]:.3f}, '
                     f'i={el["i"]:.2f}°, Ω={el["node"]:.2f}°, ω={el["argperi"]:.2f}°, q={fmt(el["q"], "{:.2f}")} au, r={el["r"]:.2f} au.</p>')
    else:
        parts.append('<p class="small mut">No orbit fitted yet (run <code>fit</code>).</p>')
    extra = [f"evidence: {c['evidence']}" if c.get("evidence") else "", f"D≈{fmt(c.get('d_low'), '{:.0f}')}–{fmt(c.get('d_high'), '{:.0f}')} km",
             f"notes: {c['notes']}" if c.get("notes") else ""]
    parts.append('<p class="small mut">' + _e(" · ".join(x for x in extra if x)) + "</p>")
    if log:
        parts.append('<h3>Recovery log</h3><table><thead><tr><th>Night</th><th>Station</th><th>Observer</th><th>Status</th>'
                     '<th>Mag</th><th>Lim</th><th>Notes</th>' + ("<th></th>" if interactive else "") + '<th class="mut">id</th></tr></thead><tbody>')
        for L in log:
            dele = (f'<td><form method="post" action="/logdel" onsubmit="return confirm(\'Delete this entry?\')">'
                    f'<input type="hidden" name="uuid" value="{_e(L["uuid"])}"><button class="sec">delete</button></form></td>') if interactive else ""
            parts.append(f'<tr><td>{_e(L["night"])}</td><td>{_e(L["station"])}</td><td>{_e(L["observer"])}</td><td>{_e(L["status"])}</td>'
                         f'<td>{fmt(L["mag"], "{:.2f}")}</td><td>{fmt(L["lim_mag"], "{:.1f}")}</td><td class="wrap">{_e(L["notes"])}'
                         + (f'<details><summary class="small">MPC tracklet</summary><pre>{_e(L.get("tracklet"))}</pre></details>' if L.get("tracklet") else "")
                         + '</td>'
                         f'{dele}<td class="mut small">{_e(L["uuid"][:8])}</td></tr>')
        parts.append("</tbody></table>")
    net = [o for o in obs if o["source"] != "dataset"]
    rej = set(orb["rejected"]) if orb else set()
    if net:
        parts.append("<h3>Network astrometry</h3><table><thead><tr><th>obsTime (UTC)</th><th>Stn</th><th>RA</th><th>Dec</th>"
                     "<th>mag</th><th>source</th><th>fit</th></tr></thead><tbody>")
        for o in net:
            flag = "excluded" if o["excluded"] else ("rejected" if o["oid"] in rej else "used")
            parts.append(f'<tr><td>{_e(o["obs_time"])}</td><td>{_e(o["stn"])}</td><td>{ra_hms(o["ra"], 3)}</td><td>{dec_dms(o["dec"], 2)}</td>'
                         f'<td>{fmt(o["mag"], "{:.2f}")}{_e(o["band"] or "")}</td><td>{_e(o["source"])}</td><td>{flag}</td></tr>')
        parts.append("</tbody></table>")
    if interactive:
        parts.append(f'<p class="small">Download astrometry: <a href="/obs/{_e(cid)}.psv">ADES PSV</a> · <a href="/obs/{_e(cid)}.mpc">MPC 80-col</a> · '
                     f'<a href="/ephem?cand={_e(cid)}">ephemeris</a></p>')
    parts.append(f'<details><summary class="small">All {len(obs)} observations (ADES PSV)</summary><pre>{_e(export_psv(obs, cid))}</pre></details>')
    parts.append("</details>")
    return "".join(parts)


def build_report(db, plans, interactive=False, show_all=False, form_defaults=None, promising=None):
    status = candidate_status(db)
    orbits = {o["cand_id"]: o for o in db.orbits()}
    ids = db.candidate_ids()
    # current positions: from the first plan if any, otherwise geocentric now
    eph = {}
    if plans:
        for r in plans[0][1]:
            if not r.get("error"):
                eph[r["cid"]] = r
        eph_when = f"at mid-night {mjd_to_iso(plans[0][2]['night']['tmid'], 0)[:16]} UT from {plans[0][0].code}"
    else:
        t = now_mjd()
        g = Site("500", "Geocentric", 0, 0, 0)
        for cid, o in orbits.items():
            try:
                e = ephemeris(o, g, [t])
                eph[cid] = dict(cid=cid, ra=float(e["ra"][0]), dec=float(e["dec"][0]), V=float(e["V"][0]),
                                smaj=float(e["smaj"][0]), elong=float(e["elong"][0]))
            except Exception:
                pass
        eph_when = f"now ({mjd_to_iso(t, 0)[:16]} UT, geocentric)"
    counts = {k: 0 for k in STATUS_RANK}
    for cid in ids:
        counts[status[cid]["status"]] += 1
    n_obs = db.q("SELECT count(*), sum(source!='dataset') FROM observations")[0]
    n_log = db.q("SELECT count(*) FROM log WHERE COALESCE(deleted,0)=0")[0][0]
    h = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>TNO candidate recovery</title><style>{CSS}</style></head><body><main>"]
    h.append(f"<h1>DECam TNO candidate recovery</h1><div class='mut small'>Generated {utc_iso_now()} by tnotrack {__version__} · "
             f"ephemeris: {_e(ephemeris_backend())} · dataset synced {_e(db.get_meta('dataset_synced', 'never'))}</div>")
    if promising is not None:
        h.append(promising_html(promising, status))
    h.append(assignments_html(db, status))
    h.append("<h2>Progress</h2>" if promising is not None else "")
    h.append("<div class='cards'>" + f"<div class='card'><b>{len(ids)}</b>candidates</div>"
             + "".join(f"<div class='card'><b style='color:{STATUS_COLORS[k]}'>{v}</b>{k}</div>" for k, v in counts.items())
             + f"<div class='card'><b>{n_obs[1] or 0}</b>network obs</div><div class='card'><b>{n_log}</b>log entries</div></div>")
    if interactive:
        fd = form_defaults or {}
        st_codes = [r[0] for r in db.q("SELECT code FROM stations ORDER BY code")]
        h.append("<form class='inline' method='get' action='/'><label>Sites (comma-separated MPC codes)"
                 f"<input name='site' value='{_e(fd.get('site', ','.join(st_codes)))}' size='18'></label>"
                 f"<label>Night (local evening date)<input type='date' name='date' value='{_e(fd.get('date', ''))}'></label>"
                 f"<label>Limit V (blank = station)<input name='lim' value='{_e(fd.get('lim', ''))}' size='5'></label>"
                 f"<label>Min alt<input name='minalt' value='{_e(fd.get('minalt', ''))}' size='4'></label>"
                 f"<label><span>Show unobservable</span><input type='checkbox' name='all' value='1' {'checked' if show_all else ''}></label>"
                 "<button>Plan</button> <a class='small' href='/report.html' download='tno_progress.html'>download static report</a>"
                 " · <a class='small' href='/log.json' download='tnotrack_log.json'>export log (JSON)</a></form>")
    for site, rows, meta in plans:
        h.append(f"<h2>Plan · {_e(site.code)} {_e(site.name)} · night of {_e(meta['date'])}</h2>"
                 f"<div class='mut small'>{_e(night_summary(meta))}</div>")
        h.append(plan_table_html(rows, meta, interactive, show_all))
        n_faint = sum(1 for r in rows if r.get("observable") and r.get("faint"))
        n_set = sum(1 for r in rows if not r.get("observable"))
        h.append(f"<div class='mut small'>Not shown: {n_faint} observable but fainter than V={meta['lim']:.1f}; "
                 f"{n_set} not above {meta['min_alt']:.0f}° in darkness. Positions are for mid-night; uncertainties are formal 1σ "
                 f"(scaled by the fit χ²). 3σ/½FOV &gt; 1 means the 3σ region may not fit in one field.</div>")
    if interactive:
        opts = "".join(f"<option>{_e(c)}</option>" for c in ids)
        stopts = "".join(f"<option>{_e(c)}</option>" for c in [r[0] for r in db.q('SELECT code FROM stations ORDER BY code')])
        today = (plans[0][2]["date"] if plans else dt.date.today().isoformat())
        h.append("<h2 id='logform'>Add a log entry</h2><form class='inline' method='post' action='/log'>"
                 f"<label>Candidate<select name='cand' id='log-cand'>{opts}</select></label>"
                 f"<label>Night<input type='date' name='night' value='{_e(today)}'></label>"
                 f"<label>Station<input name='station' list='stlist' size='5'><datalist id='stlist'>{stopts}</datalist></label>"
                 "<label>Observer<input name='observer' size='14'></label>"
                 "<label>Status<select name='status'>" + "".join(f"<option>{s}</option>" for s in LOG_STATUSES) + "</select></label>"
                 "<label>Mag<input name='mag' size='5'></label><label>Limiting mag<input name='lim' size='5'></label>"
                 "<label>Notes<input name='notes' size='30'></label><button>Add</button></form>")
        h.append("<h2>Import astrometry</h2><form method='post' action='/import' class='inline' style='display:block'>"
                 "<label>Paste ADES PSV, ADES XML or MPC 80-column lines. Lines are matched to candidates by trkSub/designation "
                 "(e.g. C504); otherwise choose a candidate:</label>"
                 "<textarea name='text' rows='6' style='width:100%;font-family:ui-monospace,monospace;font-size:12px'></textarea>"
                 f"<div style='display:flex;gap:8px;align-items:end;margin-top:6px'><label>Candidate (if not in the lines)<select name='cand'><option value=''>auto</option>{opts}</select></label>"
                 "<label>Source label<input name='source' value='network' size='12'></label>"
                 "<label><span>Refit orbits</span><input type='checkbox' name='refit' value='1' checked></label><button>Import</button></div></form>")
    pts = []
    for cid in ids:
        e = eph.get(cid)
        if e:
            pts.append(dict(cid=cid, ra=e["ra"], dec=e["dec"], V=e.get("V"), status=status[cid]["status"]))
    h.append(f"<h2>Sky map</h2><div class='mut small'>Positions {eph_when}; colour = recovery status. "
             "Dashed red line: southern limit for a transit above the minimum altitude.</div>")
    h.append(sky_svg(pts, [(p[0], p[2]) for p in plans]))
    h.append("<h2>All candidates</h2><input class='filter' data-target='#cands' placeholder='filter (id, status, station…)'>"
             "<div class='scroll'><table id='cands' class='sortable'><thead><tr>"
             + "".join(f"<th>{x}</th>" for x in ["ID", "★", "Assigned", "H", "D km", "a", "e", "i", "q", "Arc yr", "Obs ds/net", "rms\"",
                                                 "V", "RA", "Dec", "1σ\"", "Elong", "Status", "Stations / observers", "Last log"])
             + "</tr></thead><tbody>")
    for cid in ids:
        c = db.candidate(cid) or {}
        o = orbits.get(cid)
        st = status[cid]
        e = eph.get(cid, {})
        el = state_to_elements(o["x"]) if o is not None else {}
        nds = db.q("SELECT count(*), sum(source!='dataset') FROM observations WHERE cand_id=?", (cid,))[0]
        who = ", ".join(sorted(st["stations"]) + sorted(st["observers"]))
        cells = [(f'<a href="#cand-{_e(cid)}">{_e(cid)}</a>', cid), ("★" if st["priority"] else "", 1 if st["priority"] else 0),
                 (_e(", ".join(st["assigned"])), ", ".join(st["assigned"])), (fmt(c.get("H"), "{:.2f}"), c.get("H")),
                 (f'{fmt(c.get("d_low"), "{:.0f}")}–{fmt(c.get("d_high"), "{:.0f}")}', c.get("d_low")),
                 (fmt(el.get("a"), "{:.1f}"), el.get("a")), (fmt(el.get("e"), "{:.3f}"), el.get("e")),
                 (fmt(el.get("i"), "{:.1f}"), el.get("i")), (fmt(el.get("q"), "{:.1f}"), el.get("q")),
                 (fmt(o["arc_days"] / 365.25 if o else c.get("arc_years"), "{:.2f}"), o["arc_days"] if o else 0),
                 (f"{nds[0] - (nds[1] or 0)}/{nds[1] or 0}", nds[0]), (fmt(o["rms"] if o else None, "{:.2f}"), o["rms"] if o else ""),
                 (fmt(e.get("V"), "{:.1f}"), e.get("V")), (ra_hms(e["ra"], 0) if e else "–", e.get("ra")),
                 (dec_dms(e["dec"], 0) if e else "–", e.get("dec")), (fsig(e.get("smaj")), e.get("smaj")),
                 (fmt(e.get("elong"), "{:.0f}"), e.get("elong")), (pill(st["status"]), STATUS_RANK[st["status"]]),
                 (_e(who), who), (_e(st["last_log"] or ""), st["last_log"] or "")]
        h.append("<tr>" + "".join(f'<td data-v="{_e(v if v is not None else "")}">{cc}</td>' for cc, v in cells) + "</tr>")
    h.append("</tbody></table></div>")
    h.append("<h2>Candidate details</h2>")
    for cid in ids:
        h.append(candidate_section(db, cid, orbits.get(cid), status[cid], eph.get(cid), interactive))
    h.append(f"<p class='mut small'>Candidate data: Hugging Face dataset huangzs/decam-tno-candidates. Orbits re-fitted locally "
             f"(Sun + Jupiter, Saturn, Uranus, Neptune; light-time; topocentric). Status colours: "
             + " ".join(pill(k) for k in STATUS_RANK) + "</p>")
    h.append(f"<script>{JS}</script></main></body></html>")
    return "".join(h)


# ----------------------------------------------------------------------------
# Visibility over the coming nights, "most promising" ranking
# ----------------------------------------------------------------------------
def season_visibility(db, site, date, days=30, min_alt=None, sun_limit=-18.0, step_min=10):
    """Hours each candidate spends above min_alt in darkness on each of the next `days` nights."""
    cfg = db.station_cfg(site.code)
    min_alt = min_alt if min_alt is not None else (cfg.get("min_alt") or 25.0)
    D, G = int(days), int(1440 // step_min) + 1
    d0 = datetime_to_mjd(dt.datetime(date.year, date.month, date.day))
    starts = d0 + np.arange(D) + 0.5 - site.lon_signed / 360.0
    grid = starts[:, None] + np.arange(G)[None, :] * step_min / 1440.0
    flat = grid.ravel()
    dark = (alt_series(site, -earth_helio(utc_to_tdb(flat)), flat).reshape(D, G)) < sun_limit
    nd = dark.sum(1)
    tmid = np.where(nd > 0, (grid * dark).sum(1) / np.maximum(nd, 1), grid[:, G // 2])
    lst = site.lst(flat).reshape(D, G)
    phi = math.radians(site.lat)
    out = {}
    for orb in db.orbits():
        try:
            e = ephemeris(orb, site, tmid, with_unc=False)
        except Exception:
            continue
        vd = j2000_to_date(radec_to_vec(np.radians(e["ra"]), np.radians(e["dec"])), utc_to_tt(tmid))
        rad, decd = vec_to_radec(vd)
        alt = np.degrees(np.arcsin(np.clip(math.sin(phi) * np.sin(decd)[:, None]
                                           + math.cos(phi) * np.cos(decd)[:, None] * np.cos(lst - rad[:, None]), -1, 1)))
        hrs = (dark & (alt >= min_alt)).sum(1) * step_min / 60.0
        out[orb["cand_id"]] = dict(hours=hrs, total=float(hrs.sum()), nights=int((hrs >= 1).sum()), V=e["V"])
    return dict(days=D, min_alt=min_alt, start=date.isoformat(), data=out)


def promise_score(margin, hours_window, days):
    """0-100: half from magnitude margin (capped at 1.5 mag), half from observable hours over the
    window (capped at 3 h per night on average).  Zero if too faint or never observable."""
    if margin is None or not math.isfinite(margin) or margin < 0 or not hours_window:
        return 0.0
    return 50.0 * min(margin / 1.5, 1.0) + 50.0 * min(hours_window / (3.0 * days), 1.0)


def promising_list(plans, seasons):
    """Annotate plan rows with window hours and promise; return per-candidate best entries."""
    best, per_site = {}, {}
    for site, rows, meta in plans:
        se = seasons.get(site.code) or {}
        days = se.get("days", 1)
        data = se.get("data", {})
        for r in rows:
            if r.get("error"):
                continue
            s = data.get(r["cid"])
            if not se and r.get("hours_win") is not None:      # rows already annotated (cached plan)
                days = r.get("window_days", days)
            hw = s["total"] if s else r.get("hours_win", r["hours"])
            nw = s["nights"] if s else r.get("nights_win", int(r["hours"] >= 1))
            p = promise_score(r["margin"], hw, days)
            r.update(hours_win=hw, nights_win=nw, promise=p, window_days=days)
            per_site.setdefault(r["cid"], []).append((site.code, r["hours"], hw, r["margin"],
                                                      r["tbest"] if r["observable"] else None,
                                                      r["maxalt"] if r["observable"] else None, nw))
            if r["cid"] not in best or p > best[r["cid"]]["promise"]:
                best[r["cid"]] = dict(cid=r["cid"], site=site, meta=meta, row=r, promise=p, days=days)
    out = []
    for cid, b in best.items():
        b["per_site"] = per_site.get(cid, [])
        if b["promise"] > 0:
            out.append(b)
    out.sort(key=lambda b: -b["promise"])
    return out


def hex_rgba(hexcol, a):
    n = int(hexcol.lstrip("#"), 16)
    return f"rgba({n >> 16 & 255},{n >> 8 & 255},{n & 255},{a})"


def promising_html(entries, status, top=25):
    if not entries:
        return ("<h2>Most promising candidates</h2><p class='mut'>No candidate is both bright enough and observable from the "
                "configured stations in this period (or no station is configured: <code>station add W05 --lim-mag 22.5</code>).</p>")
    days = entries[0]["days"]
    h = [f"<h2>Most promising candidates</h2><div class='mut small'>Ranked by magnitude margin (station limit − V, capped at 1.5 mag) "
         f"and hours above the minimum altitude in darkness over the next {days} nights (capped at 3 h/night on average), "
         f"each counting for half; best station shown. ★ = priority target. Row colour = recovery status: "
         + " ".join(f'{pill(k)} {_e(STATUS_HELP[k])}' for k in STATUS_RANK) + "</div>"]
    hdr = ["#", "ID", "Status", "Assigned", "Promise", "V", "Δmag", "Best station", "Hours tonight", f"Hours next {days} n", "Nights ≥1 h",
           "Best UT tonight", "Max alt", "1σ\"", f"All stations (h tonight / h next {days} n)", "Last activity"]
    h.append('<div class="scroll"><table class="sortable promising"><thead><tr>' + "".join(f"<th>{_e(x)}</th>" for x in hdr)
             + "</tr></thead><tbody>")
    for k, b in enumerate(entries[:top], 1):
        r, site = b["row"], b["site"]
        st = status.get(b["cid"], {})
        col = STATUS_COLORS.get(st.get("status", "open"), "#888")
        sites = " · ".join(f"{c}: {t:.1f}/{w:.0f}" + ("" if m is not None and math.isfinite(m) and m >= 0 else " (faint)")
                           for c, t, w, m, *_ in b["per_site"])
        last = st.get("last_log") or ""
        cells = [(k, k), (f'<a href="#cand-{_e(b["cid"])}"><b>{_e(b["cid"])}</b></a>' + (" ★" if st.get("priority") else ""), b["cid"]),
                 (pill(st.get("status", "open")), STATUS_RANK.get(st.get("status", "open"), 0)),
                 (_e(", ".join(st.get("assigned", []))), ", ".join(st.get("assigned", []))),
                 (f'{b["promise"]:.0f}', b["promise"]), (fmt(r["V"], "{:.1f}"), r["V"]), (fmt(r["margin"], "{:+.1f}"), r["margin"]),
                 (_e(site.code), site.code), (fmt(r["hours"], "{:.1f}"), r["hours"]), (fmt(r["hours_win"], "{:.0f}"), r["hours_win"]),
                 (r["nights_win"], r["nights_win"]), (hm(r["tbest"]) if r["observable"] else "–", r["tbest"]),
                 (fmt(r["maxalt"], "{:.0f}°") if r["observable"] else "–", r["maxalt"]), (fsig(r["smaj"]), r["smaj"]),
                 (_e(sites), ""), (_e(last), last)]
        h.append(f'<tr style="background:{hex_rgba(col, .13)};box-shadow:inset 4px 0 0 {col}">'
                 + "".join(f'<td data-v="{_e(v)}">{c}</td>' for c, v in cells) + "</tr>")
    h.append("</tbody></table></div>")
    if len(entries) > top:
        h.append(f"<div class='mut small'>{len(entries) - top} more candidates have a non-zero score.</div>")
    return "".join(h)


def assignments_html(db, status):
    """Priority targets and per-station assignments."""
    pri = [cid for cid, s in status.items() if s.get("priority")]
    by_st = {}
    for cid, s in status.items():
        for code in s.get("assigned", []):
            by_st.setdefault(code, []).append(cid)
    if not pri and not by_st:
        return ""
    chip = lambda cid: (f'<a href="#cand-{_e(cid)}" class="pill" style="background:{STATUS_COLORS[status[cid]["status"]]}" '
                        f'title="{_e(status[cid]["status"])}">{_e(cid)}{" ★" if status[cid].get("priority") else ""}</a>')
    h = ["<h2>Priority targets and assignments</h2><table class='asgtab'><colgroup><col style='width:260px'><col></colgroup><tbody>"]
    if pri:
        unassigned = [c for c in pri if not status[c].get("assigned")]
        h.append(f"<tr><th>★ Priority ({len(pri)})</th><td class='wrap'>{' '.join(chip(c) for c in sorted(pri))}"
                 + (f"<div class='small mut'>not assigned to any station: {_e(', '.join(sorted(unassigned)))}</div>" if unassigned else "")
                 + "</td></tr>")
    for code in sorted(by_st):
        site = db.site(code)
        cids = sorted(by_st[code], key=lambda c: (-STATUS_RANK[status[c]["status"]], c))
        done = sum(1 for c in cids if status[c]["status"] == "recovered")
        h.append(f"<tr><th>{_e(code)} <span class='mut small'>{_e(site.name if site else '')}</span><br>"
                 f"<span class='small mut'>{done}/{len(cids)} recovered</span></th><td class='wrap'>{' '.join(chip(c) for c in cids)}</td></tr>")
    h.append("</tbody></table>")
    return "".join(h)


def report_bundle(db, codes, date_arg=None, window=30, status=None):
    """Plans + 30-night visibility + promising list for a set of station codes."""
    status = status if status is not None else candidate_status(db)
    plans, seasons = [], {}
    for code in codes:
        site = db.site(code)
        if site is None or site.geocentric:
            print(f"skipping unknown site {code}", file=sys.stderr)
            continue
        date = resolve_night(site, date_arg)
        rows, meta = plan_night(db, site, date, status=status)
        plans.append((site, rows, meta))
        seasons[code] = season_visibility(db, site, date, window)
    return plans, promising_list(plans, seasons), status


def save_station(db, code, **vals):
    code = code.strip().upper()
    if not re.fullmatch(r"[0-9A-Z]{3,4}", code):
        raise ValueError("station code must be 3-4 letters/digits (MPC code)")
    cur = db.station_cfg(code)
    keys = ["name", "lat", "lon", "alt", "lim_mag", "fov_arcmin", "min_alt", "sigma", "tz", "notes"]
    merged = {k: (vals[k] if vals.get(k) not in (None, "") else (None if k in vals and vals[k] == "" else cur.get(k)))
              for k in keys}
    for k in keys:
        if k != "name" and k != "notes" and merged[k] is not None:
            merged[k] = float(merged[k])
    db.x("INSERT OR REPLACE INTO stations(code," + ",".join(keys) + ") VALUES (?" + ",?" * len(keys) + ")",
         [code] + [merged[k] for k in keys])
    db.commit()
    db.clear_site_cache()
    return db.site(code)


# ----------------------------------------------------------------------------
# Graphical interface (local web app) and API
# ----------------------------------------------------------------------------
def _clean(o):
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [_clean(v) for v in (o.tolist() if isinstance(o, np.ndarray) else o)]
    if isinstance(o, set):
        return sorted(_clean(v) for v in o)
    return o


def plan_row_api(r, tz):
    if r.get("error"):
        return dict(cid=r["cid"], error=r["error"])
    return dict(cid=r["cid"], score=r["score"], promise=r.get("promise", 0.0), V=r["V"], margin=r["margin"],
                maxalt=r["maxalt"], hours=r["hours"], hours_win=r.get("hours_win"), nights_win=r.get("nights_win"),
                best_ut=hm(r["tbest"]), win_ut=(f"{hm(r['win'][0])}–{hm(r['win'][1])}" if r["win"][0] else ""),
                ra=ra_hms(r["ra"], 1), dec=dec_dms(r["dec"], 0), ra_deg=r["ra"], dec_deg=r["dec"], rate=r["rate"],
                rate_pa=r["rate_pa"], smaj=r["smaj"], smin=r["smin"], unc_pa=r["unc_pa"], moon_sep=r["moon_sep"],
                elong=r["elong"], status=r["status"], nights=r["nights"], tags=r["tags"], observable=r["observable"],
                faint=r["faint"], priority=r.get("priority", False), assigned=r.get("assigned", []))


def _log_with_counts(db, cid):
    counts = {r[0]: r[1] for r in db.q("SELECT log_uuid, count(*) FROM observations WHERE cand_id=? AND log_uuid IS NOT NULL "
                                        "GROUP BY log_uuid", (cid,))}
    out = db.log_entries(cid)
    checks = {r["log_uuid"]: dict(r) for r in db.q("SELECT * FROM wamo_checks WHERE cand_id=?", (cid,))}
    for L in out:
        L["n_obs"] = counts.get(L["uuid"], 0)
        L["wamo"] = checks.get(L["uuid"])
    return out


def cand_static(db, cid, st=None):
    """Candidate information that does not depend on the station or night."""
    c = db.candidate(cid) or {}
    orb = db.orbit(cid)
    st = st if st is not None else candidate_status(db).get(cid, {})
    obs = db.observations(cid)
    rej = set(orb["rejected"]) if orb else set()
    out = dict(cid=cid, H=c.get("H"), d_low=c.get("d_low"), d_high=c.get("d_high"), evidence=c.get("evidence"),
               designation=c.get("designation"), notes=c.get("notes"),
               status=st.get("status", "open"), nights=sorted(st.get("nights", ())), stations=sorted(st.get("stations", ())),
               priority_flag=bool(st.get("priority")), assigned=st.get("assigned", []),
               observers=sorted(st.get("observers", ())), log=_log_with_counts(db, cid), n_obs=len(obs),
               n_net=sum(1 for o in obs if o["source"] != "dataset"),
               net_obs=[dict(oid=o["oid"], obs_time=o["obs_time"], stn=o["stn"], ra=ra_hms(o["ra"], 3), dec=dec_dms(o["dec"], 2),
                             mag=o["mag"], band=o["band"], source=o["source"],
                             fit="excluded" if o["excluded"] else ("rejected" if o["oid"] in rej else "used"))
                        for o in obs if o["source"] != "dataset"])
    if orb is not None:
        el = state_to_elements(orb["x"])
        out["orbit"] = dict(rms=orb["rms"], n_used=orb["n_used"], n_total=orb["n_total"], arc_yr=orb["arc_days"] / 365.25,
                            first=mjd_to_iso(orb["first_mjd"], 0)[:10], last=mjd_to_iso(orb["last_mjd"], 0)[:10],
                            a=el["a"], e=el["e"], i=el["i"], q=el["q"], r=el["r"], fitted_at=orb["fitted_at"], start=orb["guess"],
                            node=el["node"], argperi=el["argperi"], M=el.get("M"), Q=el.get("Q"), epoch=orb["epoch"])
    return out


def cand_night(db, orb, site, date, ni=None):
    """Altitude curve and hourly ephemeris of one candidate for a station and night."""
    ni = ni or night_info(site, date)
    tz = site.tz_hours
    cfg = db.station_cfg(site.code)
    idx = np.where(ni["sun_alt"] < 6)[0]                 # from a little before sunset to a little after sunrise
    if len(idx) == 0:
        idx = np.arange(len(ni["grid"]))
    e_mid = ephemeris(orb, site, [ni["tmid"]])
    alt = site.altitude(e_mid["ra"], e_mid["dec"], ni["grid"][idx])[0]
    ov = radec_to_vec(math.radians(e_mid["ra"][0]), math.radians(e_mid["dec"][0]))
    mv = ni["moon_vec"][idx]
    sep = np.degrees(np.arccos(np.clip(mv @ ov / np.linalg.norm(mv, axis=1), -1, 1)))
    dm = moon_sky_brightening(ni["moon_alt"][idx], alt, sep, ni["illum"][idx])
    out = dict(chart=dict(t=[hm(t) for t in ni["grid"][idx]], alt=np.round(alt, 1), sun=np.round(ni["sun_alt"][idx], 1),
                          moon=np.round(ni["moon_alt"][idx], 1), min_alt=cfg.get("min_alt") or 25.0,
                          dm=np.round(dm, 2), illum=round(float(np.mean(ni["illum"][idx])), 3)))
    out["night"] = dict(date=date.isoformat(), site=site.code, tz=tz, summary=night_summary(
        dict(site=site, date=date.isoformat(), lim=cfg.get("lim_mag") or 22.0, min_alt=cfg.get("min_alt") or 25.0,
             fov=cfg.get("fov_arcmin") or 20.0, night=ni)))
    if ni["dark_start"] is not None:
        t0 = math.ceil(ni["dark_start"] * 48) / 48
        ts = np.arange(t0, ni["dark_end"] + 1e-6, 1 / 24)
        if len(ts):
            e = ephemeris(orb, site, ts)
            alts = [site.altitude([e["ra"][k]], [e["dec"][k]], [ts[k]])[0, 0] for k in range(len(ts))]
            sm = sun_moon(site, ts, e["ra"], e["dec"])
            out["eph"] = [dict(ut=hm(ts[k]), ra=ra_hms(e["ra"][k], 1), dec=dec_dms(e["dec"][k], 0),
                               ra_deg=round(float(e["ra"][k]), 6), dec_deg=round(float(e["dec"][k]), 6),
                               alt=round(float(alts[k]), 1), V=e["V"][k], rate=e["rate"][k], pa=e["rate_pa"][k],
                               smaj=e["smaj"][k], smin=e["smin"][k], unc_pa=e["unc_pa"][k],
                               sun_alt=round(float(sm["sun_alt"][k]), 1), elong=round(float(e["elong"][k]), 1),
                               moon_alt=round(float(sm["moon_alt"][k]), 1), moon_sep=round(float(sm["moon_sep"][k]), 1),
                               moon_illum=round(float(sm["moon_illum"][k]), 3)) for k in range(len(ts))]
    return out


def cand_detail(db, cid, code=None, date_arg=None):
    out = cand_static(db, cid)
    orb = db.orbit(cid)
    site = db.site(code) if code else None
    if orb is not None and site is not None and not site.geocentric:
        out.update(cand_night(db, orb, site, resolve_night(site, date_arg)))
    return out


def init_payload(db, window_days, read_only=False):
    st = []
    for r in db.q("SELECT * FROM stations ORDER BY code"):
        d = dict(r)
        s = db.site(r["code"])
        d["name"] = d.get("name") or (s.name if s else "")
        d["tz_hours"] = s.tz_hours if s else None
        d["known"] = s is not None
        st.append(d)
    return dict(version=__version__, stations=st, statuses=list(STATUS_RANK), colors=STATUS_COLORS,
                log_statuses=LOG_STATUSES, candidates=db.candidate_ids(), backend=ephemeris_backend(),
                n_orbits=len(db.q("SELECT 1 FROM orbits")), window_days=window_days, status_help=STATUS_HELP,
                read_only=read_only,
                planets={k: _STANDISH[k] for k in ("emb", "jupiter", "saturn", "uranus", "neptune")})


def plan_payload(site, rows, meta, window_days):
    tz = site.tz_hours
    ni = meta["night"]
    m = dict(site=site.code, name=site.name, date=meta["date"], lim=meta["lim"], min_alt=meta["min_alt"],
             fov=meta["fov"], tz=tz, summary=night_summary(meta), dark_hours=ni["dark_hours"],
             moon_illum=ni["moon_illum"], window_days=window_days)
    counts = dict(faint=sum(1 for r in rows if r.get("observable") and r.get("faint")),
                  unobservable=sum(1 for r in rows if not r.get("observable")))
    return dict(meta=m, rows=[plan_row_api(r, tz) for r in rows], counts=counts)


def promising_payload(entries, status, date, window_days):
    rows = []
    for b in entries:
        r, site = b["row"], b["site"]
        st = status.get(b["cid"], {})
        rows.append(dict(cid=b["cid"], status=st.get("status", "open"), priority=bool(st.get("priority")),
                         assigned=st.get("assigned", []), promise=b["promise"], V=r["V"], margin=r["margin"], site=site.code,
                         hours=r["hours"], hours_win=r.get("hours_win"), nights_win=r.get("nights_win"),
                         best_ut=hm(r["tbest"]) if r["observable"] else "",
                         maxalt=r["maxalt"] if r["observable"] else None, smaj=r["smaj"],
                         per_site=[dict(code=c, tonight=t, win=w, margin=m, nights=nw, best_ut=hm(tb) if tb is not None else "",
                                        maxalt=ma, faint=not (m is not None and math.isfinite(m) and m >= 0))
                                   for c, t, w, m, tb, ma, nw in b["per_site"]], last=st.get("last_log")))
    return dict(date=date, days=entries[0]["days"] if entries else window_days, rows=rows)


def sky_payload(site, rows, meta, status):
    pts = [dict(cid=r["cid"], ra=r["ra"], dec=r["dec"], V=r["V"], status=status.get(r["cid"], {}).get("status", "open"))
           for r in rows if not r.get("error")]
    return sky_svg(pts, [(site, meta)])


def _round_floats(o, nd=4):
    if isinstance(o, float):
        return round(o, nd)
    if isinstance(o, dict):
        return {k: _round_floats(v, nd) for k, v in o.items()}
    if isinstance(o, list):
        return [_round_floats(v, nd) for v in o]
    return o


REPORT_FILTERS = dict(vmax=22.7, hmin=1.5, smax=600.0, hmode="tonight")   # slider defaults of the static report


def parse_angle_arcsec(s):
    """'10\'' -> 600, '30"' -> 30, '1.5d' -> 5400, '600' -> 600 (arcsec); None/'any' -> None."""
    if s is None or str(s).strip().lower() in ("", "any", "none"):
        return None
    t = str(s).strip().replace("′", "'").replace("″", '"')
    m = re.fullmatch(r"([\d.]+)\s*('|\"|d|deg|arcmin|arcsec|m|s)?", t)
    if not m:
        raise ValueError(f"cannot read angle '{s}' (examples: 10' , 30\" , 600)")
    v, u = float(m.group(1)), m.group(2) or '"'
    return v * {"'": 60, "arcmin": 60, "m": 60, '"': 1, "arcsec": 1, "s": 1, "d": 3600, "deg": 3600}[u]


def build_static_app(db, codes, date_arg=None, nights=1, window=30, plan_fn=None, progress=print, filters=None):
    """The graphical interface as one self-contained, read-only HTML file: all data for the chosen
    stations and nights is embedded, so it works offline with the same filters, tabs and panels."""
    status = candidate_status(db)
    sites = [(c, db.site(c)) for c in codes]
    sites = [(c, s) for c, s in sites if s is not None and not s.geocentric]
    if not sites:
        raise ValueError("no known station to include: configure one with `station add`")
    base = resolve_night(sites[0][1], date_arg)
    dates = [base + dt.timedelta(days=k) for k in range(max(1, int(nights)))]
    init = init_payload(db, window, read_only=True)
    keep = {c for c, _ in sites}
    init["stations"] = [s for s in init["stations"] if s["code"] in keep]
    data = dict(generated=utc_iso_now(), dates=[d.isoformat() for d in dates], default_date=dates[0].isoformat(),
                filters=dict(REPORT_FILTERS, **(filters or {})),
                init=init, progress=progress_api(db), plans={}, promising={}, sky={}, nightdata={}, cands={}, psv={})
    orbits = {o["cand_id"]: o for o in db.orbits()}
    for d in dates:
        D = d.isoformat()
        plans, seasons = [], {}
        for code, site in sites:
            if progress:
                progress(f"  {code} night of {D} ...")
            if plan_fn is not None:
                site, rows, meta = plan_fn(code, D)
            else:
                rows, meta = plan_night(db, site, d, status=status)
                seasons[code] = season_visibility(db, site, d, window)
                promising_list([(site, rows, meta)], {code: seasons[code]})
            plans.append((site, rows, meta))
            data["plans"].setdefault(code, {})[D] = plan_payload(site, rows, meta, window)
            data["sky"].setdefault(code, {})[D] = sky_payload(site, rows, meta, status)
            nd = {}
            for cid, orb in orbits.items():
                x = cand_night(db, orb, site, d, meta["night"])
                if "_base" not in nd:
                    nd["_base"] = dict(chart={k: v for k, v in x["chart"].items() if k not in ("alt", "dm")}, night=x["night"])
                nd[cid] = dict(alt=x["chart"]["alt"], dm=x["chart"]["dm"], eph=x.get("eph"))
            data["nightdata"].setdefault(code, {})[D] = nd
        data["promising"][D] = promising_payload(promising_list(plans, seasons), status, D, window)
    data["wamo"] = wamo_payload(db)
    for cid in db.candidate_ids():
        data["cands"][cid] = cand_static(db, cid, status.get(cid))
        data["psv"][cid] = export_psv(db.observations(cid), cid)
    js = json.dumps(_round_floats(_clean(data)), separators=(",", ":")).replace("</", "<\\/")
    page = GUI_HTML.replace("<title>tnotrack</title>", f"<title>TNO recovery report {base.isoformat()}</title>", 1)
    return page.replace("<script>\nconst $=", "<script>window.STATIC=" + js + ";</script>\n<script>\nconst $=", 1)


def progress_api(db):
    st = candidate_status(db)
    counts = {k: 0 for k in STATUS_RANK}
    for s in st.values():
        counts[s["status"]] += 1
    by = {}
    for r in db.q("SELECT station, status, count(*) n, count(DISTINCT cand_id) c FROM log WHERE COALESCE(deleted,0)=0 GROUP BY station, status"):
        d = by.setdefault(r["station"] or "?", dict(station=r["station"] or "?", total=0))
        d[r["status"]] = r["n"]
        d["total"] += r["n"]
    for r in db.q("SELECT station, count(DISTINCT cand_id) c FROM log WHERE COALESCE(deleted,0)=0 GROUP BY station"):
        by.setdefault(r["station"] or "?", dict(station=r["station"] or "?", total=0))["candidates"] = r["c"]
    recent = [dict(L) for L in db.q("SELECT * FROM log WHERE COALESCE(deleted,0)=0 ORDER BY updated_at DESC LIMIT 15")]
    n_net = db.q("SELECT count(*) FROM observations WHERE source!='dataset'")[0][0]
    return dict(counts=counts, total=len(st), by_station=sorted(by.values(), key=lambda d: d["station"]), recent=recent,
                n_net_obs=n_net, recovered=sorted(cid for cid, s in st.items() if s["status"] == "recovered"),
                reported=sorted(cid for cid, s in st.items() if s["status"] == "reported"),
                priority=[dict(cid=cid, status=s["status"], assigned=s["assigned"]) for cid, s in sorted(st.items()) if s["priority"]],
                assigned={code: sorted(c for c, s in st.items() if code in s["assigned"])
                          for code in sorted({a for s in st.values() for a in s["assigned"]})})


GUI_HTML = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>tnotrack</title><style>
:root{--bg:#f6f7f8;--fg:#1c1e21;--mut:#69707a;--line:#e1e3e6;--card:#fff;--acc:#2563eb;--hl:#eef3fd;--shadow:0 8px 30px rgba(0,0,0,.18)}
@media (prefers-color-scheme:dark){:root{--bg:#131518;--fg:#e7e8ea;--mut:#9aa1aa;--line:#2a2e34;--card:#1b1e22;--acc:#7aa2ff;--hl:#1e2633;--shadow:0 8px 30px rgba(0,0,0,.6)}}
*{box-sizing:border-box}html,body{margin:0;height:100%;overflow-x:hidden}body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{position:sticky;top:0;z-index:5;display:flex;flex-wrap:wrap;gap:10px;align-items:end;padding:10px 18px;background:var(--card);border-bottom:1px solid var(--line)}
.brand{font-weight:700;font-size:17px;margin-right:8px;align-self:center}.brand span{color:var(--mut);font-weight:400;font-size:12px;margin-left:6px}
label{display:flex;flex-direction:column;font-size:11px;color:var(--mut);gap:2px}
input,select,textarea,button{font:inherit;color:var(--fg);background:var(--bg);border:1px solid var(--line);border-radius:7px;padding:5px 8px}
select#station{font-weight:600;min-width:230px}button{cursor:pointer}button.pri{background:var(--acc);border-color:var(--acc);color:#fff}
button.ghost,a.ghost{background:transparent;color:var(--acc);border:1px solid var(--line);border-radius:7px;padding:5px 10px;text-decoration:none;display:inline-block}
.datebox{display:flex;gap:4px;align-items:end}.spacer{flex:1}
aside{min-width:0}.panel table{width:100%}main{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:16px;padding:14px 18px;max-width:1700px;margin:0 auto}
@media (max-width:1100px){main{grid-template-columns:1fr}}
.panel{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px;margin-bottom:14px}
h3{margin:0 0 8px;font-size:15px}h4{margin:14px 0 6px;font-size:12px;color:var(--mut);text-transform:uppercase;letter-spacing:.04em}
.mut{color:var(--mut)}.small{font-size:12px}
#summary{font-size:12px;margin:0 2px 8px}
.toolbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px}
.chip{border-radius:999px;padding:2px 4px;background:transparent;border:1px solid transparent}.chip.on{border-color:var(--acc);background:var(--hl)}
.chip .pill{cursor:pointer}.chip.all{padding:2px 10px;font-size:12px}
.tablewrap{overflow:auto;background:var(--card);border:1px solid var(--line);border-radius:12px;max-height:calc(100vh - 210px)}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:5px 6px;text-align:left;white-space:nowrap;border-bottom:1px solid var(--line)}#tbl{font-size:13px}
th{position:sticky;top:0;background:var(--card);font-size:11px;color:var(--mut);font-weight:600;z-index:1;cursor:pointer}
#tbl tbody tr{cursor:pointer}#tbl tbody tr:hover td{filter:brightness(.97)}
#tbl tr.sel td{box-shadow:inset 0 2px 0 var(--acc),inset 0 -2px 0 var(--acc)}
td.num,th.num{text-align:right}td.notes{white-space:normal;min-width:190px}
.pill{display:inline-block;border-radius:999px;padding:0 8px;font-size:11.5px;color:#fff;line-height:19px}
.tag{display:inline-block;border:1px solid var(--line);border-radius:6px;padding:0 5px;margin:1px 2px 1px 0;font-size:11px;color:var(--mut);background:var(--card)}
.bar{display:flex;height:16px;border-radius:8px;overflow:hidden;margin:6px 0 8px;background:var(--line)}
.bar div{height:100%}.legend{display:flex;flex-wrap:wrap;gap:6px 12px;font-size:12px}.legend b{font-variant-numeric:tabular-nums}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px;vertical-align:baseline}
ul.recent{list-style:none;padding:0;margin:0;font-size:12px}ul.recent li{padding:4px 0;border-bottom:1px solid var(--line)}
ul.recent a{cursor:pointer;color:var(--acc)}
.drawer{position:fixed;top:0;right:0;width:min(680px,100vw);height:100vh;background:var(--card);box-shadow:var(--shadow);z-index:20;overflow:auto;padding:16px 18px;transform:translateX(105%);transition:transform .18s ease}
.drawer.open{transform:none}.drawer h2{margin:0;font-size:20px}.close{position:absolute;top:10px;right:12px;font-size:20px;background:none;border:0;color:var(--mut)}
.kv{display:grid;grid-template-columns:repeat(3,1fr);gap:6px 12px;font-size:12px;margin:10px 0}.kv div b{display:block;font-size:14px;color:var(--fg)}
form.log{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;background:var(--bg);padding:10px;border-radius:10px;border:1px solid var(--line)}
form.log .wide{grid-column:span 3}form.log button{grid-column:span 3}
.modalbg{position:fixed;inset:0;background:rgba(0,0,0,.35);z-index:30;display:none;align-items:center;justify-content:center}
.modalbg.open{display:flex}.modal{background:var(--card);border-radius:14px;box-shadow:var(--shadow);padding:16px 18px;width:min(980px,96vw);max-height:90vh;overflow:auto}
.modal table input{width:100%;min-width:52px;padding:3px 5px}
#toast{position:fixed;bottom:18px;left:50%;transform:translateX(-50%);background:#111;color:#fff;padding:8px 14px;border-radius:8px;font-size:13px;opacity:0;transition:opacity .2s;z-index:40;pointer-events:none}
#toast.show{opacity:.92}#toast.err{background:#b91c1c}
#dcontent table.small th,#dcontent table.small td{padding:4px 5px}
svg text{fill:var(--mut);font-size:10px}pre{font:12px/1.4 ui-monospace,Menlo,Consolas,monospace;white-space:pre-wrap}
.empty{padding:30px;text-align:center;color:var(--mut)}
.star{cursor:pointer;font-size:16px;color:var(--line);user-select:none;text-align:center}.star.on{color:#f5b301}
.asg{display:inline-block;border-radius:5px;padding:0 5px;font-size:11px;border:1px solid var(--line);margin-right:2px;background:var(--card)}
.asg.here{background:var(--acc);color:#fff;border-color:var(--acc)}
.chk{display:flex;flex-direction:row;align-items:center;gap:5px;font-size:12px}
.btnrow{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:8px 0}.btnrow label.chk{padding:3px 8px;border:1px solid var(--line);border-radius:7px}
.warn{color:#b45309}.okc{color:#059669}
table.trk td{white-space:normal}
.tabs{display:flex;gap:4px;margin:0 0 10px;border-bottom:1px solid var(--line)}
.tab{border:0;border-bottom:2px solid transparent;border-radius:0;background:none;padding:6px 12px;color:var(--mut);font-weight:600}
.tab.on{color:var(--fg);border-bottom-color:var(--acc)}
#robanner{display:none;background:var(--hl);border-bottom:1px solid var(--line);padding:6px 18px;font-size:12px;color:var(--mut)}
.ro #robanner{display:block}.ro .rw{display:none!important}.ro .star{cursor:default}
.orb3 canvas{display:block;width:100%;height:380px;background:var(--card);border:1px solid var(--line);border-radius:10px;cursor:grab;touch-action:none}
.orb3 canvas:active{cursor:grabbing}.orbbar{display:flex;gap:4px;align-items:center;margin-bottom:6px}.orbbar .zb{padding:1px 9px}.orbbar .sep{width:8px}
.orbtime{display:flex;gap:6px;align-items:center;margin:6px 0}.orbtime input[type=range]{flex:1;accent-color:var(--acc)}.orbtime input[type=date]{padding:2px 6px;font-size:12px}
.orb3:fullscreen{background:var(--bg);padding:16px;display:flex;flex-direction:column;height:100vh;box-sizing:border-box}
.orb3:fullscreen canvas{flex:1 1 0;min-height:0;height:0}.orb3:fullscreen .orbtime,.orb3:fullscreen .orbbar,.orb3:fullscreen #orbpos,.orb3:fullscreen .orbhint{flex:none}
.orb3:-webkit-full-screen{background:var(--bg);padding:16px;display:flex;flex-direction:column;height:100vh;box-sizing:border-box}
.orb3:-webkit-full-screen canvas{flex:1 1 0;min-height:0;height:0}
.fbar{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin:0 0 10px;padding:7px 12px;background:var(--card);border:1px solid var(--line);border-radius:10px}
.sl{flex-direction:row;align-items:center;gap:8px;font-size:12px;color:var(--fg)}.sl input[type=range]{width:170px;accent-color:var(--acc);padding:0}
.sl b{min-width:52px;display:inline-block;font-variant-numeric:tabular-nums}.fbar select{padding:2px 6px;font-size:12px}
#sky svg{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:8px}
.spin{display:inline-block;width:12px;height:12px;border:2px solid var(--line);border-top-color:var(--acc);border-radius:50%;animation:sp 0.8s linear infinite;vertical-align:-2px;margin-right:6px}@keyframes sp{to{transform:rotate(360deg)}}
</style></head><body>
<header>
  <div class="brand">tnotrack<span id="ver"></span></div>
  <label>Station<select id="station"></select></label>
  <button class="ghost rw" id="stbtn" title="Configure stations">Stations…</button>
  <div class="datebox"><label>Night<input type="date" id="date" title="local evening date"></label>
    <button class="ghost" id="prev" title="Previous night">‹</button><button class="ghost" id="next" title="Next night">›</button>
    <button class="ghost rw" id="tonight">Tonight</button></div>
  <label>Limit V<input id="lim" size="4"></label>
  <label>Min alt °<input id="minalt" size="3"></label>
  <label>Rank by<select id="rank"><option value="score">Planner score</option><option value="promise">Magnitude + time</option></select></label>
  <span class="spacer"></span>
  <button class="pri rw" id="trkbtn" title="Paste the MPC80 lines you sent to the MPC">Log tracklet…</button>
  <button class="ghost rw" id="impbtn" title="Import astrometry (ADES or MPC80) without logging">Import…</button>
  <a class="ghost rw" href="/report.html" download="tno_progress.html" id="replink" title="Download the static HTML report">Report</a>
</header>
<div id="robanner"></div>
<main>
  <section>
    <div class="tabs"><button class="tab" data-v="station">Station plan</button><button class="tab" data-v="promising">Most promising · all stations</button><button class="tab" data-v="sky">Sky map</button><button class="tab" data-v="mpc">MPC status</button></div>
    <div id="summary" class="mut"></div>
    <div class="fbar" id="fbar">
      <label class="sl" title="Show only candidates at least this bright">V ≤ <b id="vval">any</b><input type="range" id="vmax" step="0.1" min="18" max="26" value="26"></label>
      <label class="sl" title="Show only candidates observable at least this long">Hours ≥ <b id="hval">0 h</b><input type="range" id="hmin" step="0.25" min="0" max="12" value="0"></label>
      <select id="hmode" title="Which hours the slider counts"><option value="tonight">tonight</option><option value="win">next 30 nights</option></select>
      <label class="sl" title="Show only candidates whose 1σ position uncertainty (error-ellipse semi-major axis) is at most this">σ ≤ <b id="sval">any</b><input type="range" id="smax" step="1" min="0" max="1000" value="1000"></label>
      <button class="ghost" id="freset" style="padding:2px 10px;font-size:12px">reset</button>
      <span class="small mut" id="fnote"></span>
    </div>
    <div id="v-station">
    <div class="toolbar"><span id="chips"></span>
      <label class="chk"><input type="checkbox" id="onlypri"> ★ only</label>
      <label class="chk"><input type="checkbox" id="onlymine"> assigned to this station</label>
      <label class="chk"><input type="checkbox" id="showall"> include too faint / not observable</label>
      <input id="filter" placeholder="filter…" style="width:150px"><span id="count" class="mut small"></span></div>
    <div class="tablewrap"><table id="tbl"><thead></thead><tbody></tbody></table></div>
    </div>
    <div id="v-promising" hidden><div id="pnote" class="mut small" style="margin-bottom:8px"></div>
      <div class="tablewrap"><table id="ptbl"><thead></thead><tbody></tbody></table></div></div>
    <div id="v-sky" hidden><div id="sky"></div></div>
    <div id="v-mpc" hidden><div class="toolbar"><button class="pri rw" id="wamobtn" title="Ask the MPC (WAMO API) about every logged tracklet">Check with WAMO</button>
      <label class="chk rw"><input type="checkbox" id="wamoall"> include published</label>
      <a class="ghost" href="https://minorplanetcenter.net/wamo/" target="_blank" rel="noopener">WAMO web page ↗</a><span id="wamonote" class="small mut"></span></div>
      <div class="tablewrap"><table id="mtbl"><thead></thead><tbody></tbody></table></div></div>
  </section>
  <aside>
    <div class="panel"><h3>Progress</h3><div id="bar" class="bar"></div><div id="legend" class="legend"></div>
      <div class="small mut" id="netobs" style="margin-top:6px"></div>
      <h4>★ Priority targets</h4><div id="prilist"></div>
      <h4>Assignments</h4><div id="asglist"></div>
      <h4>By station (log entries)</h4><div id="bystation"></div>
      <h4>Recent activity</h4><ul class="recent" id="recent"></ul></div>
  </aside>
</main>
<div class="drawer" id="drawer"><button class="close" onclick="closeDrawer()">✕</button><div id="dcontent"></div></div>
<div class="modalbg" id="modalbg"><div class="modal" id="modal"></div></div>
<div id="toast"></div>
<script>
const $=s=>document.querySelector(s);
let SEQ={plan:0,prom:0,sky:0,cand:0},DETAIL=null,EDIT=null,INIT=null,PLAN=null,PROM=null,statusFilter='all',COLORS={},SEL=null,sortKey=null,sortAsc=false,VIEW='station';
const S=window.STATIC||null,RO=!!S;
const LS={get:k=>{try{return localStorage.getItem(k)}catch(e){return null}},set:(k,v)=>{try{localStorage.setItem(k,v)}catch(e){}}};
function staticApi(p,body){
 if(body!==undefined)throw new Error('This report is a read-only snapshot: use the program to make changes.');
 const u=new URL(p,'http://x/'),q=Object.fromEntries(u.searchParams),site=q.site,date=q.date||S.default_date;
 const need=(o,what)=>{if(!o)throw new Error(`${what} is not in this snapshot (nights included: ${S.dates.join(', ')})`);return o};
 switch(u.pathname){
  case '/api/init':return S.init;
  case '/api/progress':return S.progress;
  case '/api/wamo':return S.wamo||{candidates:[],colors:{},last:null};
  case '/api/plan':return need((S.plans[site]||{})[date],`The night of ${date} at ${site}`);
  case '/api/promising':return need(S.promising[date],`The night of ${date}`);
  case '/api/skymap':return {svg:need((S.sky[site]||{})[date],`The sky map for ${date}`)};
  case '/api/cand':{const c=need(S.cands[q.id],'Candidate '+q.id);const nd=((S.nightdata[site]||{})[date])||{};const x=nd[q.id],b=nd._base;
   const out=Object.assign({},c);if(x&&b){out.chart=Object.assign({},b.chart,{alt:x.alt,dm:x.dm});out.night=b.night;out.eph=x.eph}return out}}
 throw new Error('not available in a static report')}
function dlPSV(cid){const b=new Blob([S.psv[cid]||''],{type:'text/plain'});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download=cid+'.psv';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),2000)}
async function api(p,body){if(S)return staticApi(p,body);const r=await fetch(p,body!==undefined?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
 let j;try{j=await r.json()}catch(e){throw new Error('bad response ('+r.status+')')} if(!r.ok||j.error)throw new Error(j.error||r.statusText);return j}
const esc=s=>(s??'').toString().replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const f=(v,d=1)=>v==null?'–':Number(v).toFixed(d);
const sg=v=>v==null?'–':(v<1?v.toFixed(2):v<10?v.toFixed(1):v.toFixed(0));
const sgn=(v,d=1)=>v==null?'–':(v>=0?'+':'')+Number(v).toFixed(d);
function tint(hex,a){const n=parseInt(hex.slice(1),16);return `rgba(${n>>16&255},${n>>8&255},${n&255},${a})`}
const pill=s=>`<span class="pill" style="background:${COLORS[s]||'#888'}">${esc(s)}</span>`;
function toast(m,err){const t=$('#toast');t.textContent=m;t.className='show'+(err?' err':'');clearTimeout(t._h);t._h=setTimeout(()=>t.className='',2600)}
function shiftDate(d,n){const x=new Date(d+'T12:00:00Z');x.setUTCDate(x.getUTCDate()+n);return x.toISOString().slice(0,10)}

async function init(){
 INIT=await api('/api/init');COLORS=INIT.colors;$('#ver').textContent='v'+INIT.version;
 fillStations();
 const saved=LS.get('tt_rank');if(saved)$('#rank').value=saved;
 $('#chips').innerHTML=['all',...INIT.statuses].map(s=>`<button class="chip${s=='all'?' all':''}${s==statusFilter?' on':''}" data-s="${s}">${s=='all'?'all':pill(s)}</button>`).join('');
 document.querySelectorAll('.chip .pill').forEach(p=>{const s=p.textContent;p.title=INIT.status_help[s]||''});
 document.querySelectorAll('.chip').forEach(b=>b.onclick=()=>{statusFilter=b.dataset.s;document.querySelectorAll('.chip').forEach(x=>x.classList.toggle('on',x===b));renderTable()});
 $('#station').onchange=()=>{$('#lim').value='';$('#minalt').value='';refresh()};
 $('#date').onchange=refresh;$('#lim').onchange=refresh;$('#minalt').onchange=refresh;
 const step=n=>{if(RO){const i=S.dates.indexOf($('#date').value)+n;if(i<0||i>=S.dates.length){toast('Only '+S.dates.join(', ')+' in this snapshot',true);return}$('#date').value=S.dates[i]}else $('#date').value=shiftDate($('#date').value,n);refresh()};
 $('#prev').onclick=()=>step(-1);$('#next').onclick=()=>step(1);
 document.querySelectorAll('.tab').forEach(t=>t.onclick=()=>setView(t.dataset.v));
 $('#hmode').options[1].text='next '+INIT.window_days+' nights';
 const repDefaults=()=>{const F=S.filters||{};FV=F.vmax??null;FH=F.hmin??0;FS=F.smax??null;$('#hmode').value=F.hmode||'tonight'};
 if(RO&&S.filters)repDefaults();   // a report always opens with its own slider settings
 else{const fv=LS.get('tt_fv'),fh=LS.get('tt_fh'),fs=LS.get('tt_fs'),hmd=LS.get('tt_hmode');if(fv)FV=+fv;if(fh)FH=+fh;if(fs)FS=+fs;if(hmd)$('#hmode').value=hmd}
 $('#vmax').oninput=onSlide;$('#hmin').oninput=onSlide;$('#smax').oninput=onSlide;
 $('#hmode').onchange=()=>{LS.set('tt_hmode',$('#hmode').value);FH=0;sliderRanges();onSlide()};
 $('#freset').onclick=()=>{if(RO&&S.filters)repDefaults();else{FV=null;FH=0;FS=null}sliderRanges();onSlide()};
 if(RO&&S.filters)$('#freset').title='back to the settings this report was made with';
 $('#showall').addEventListener('change',fLabels);
 if(RO){document.body.classList.add('ro');$('#robanner').innerHTML=`Read-only snapshot generated ${esc(S.generated.replace('T',' ').replace('Z',' UTC'))} · night${S.dates.length>1?'s':''} ${esc(S.dates[0])}${S.dates.length>1?' to '+esc(S.dates[S.dates.length-1]):''} · open <code>python tnotrack.py gui</code> to log observations or change assignments`;
  $('#date').min=S.dates[0];$('#date').max=S.dates[S.dates.length-1];$('#date').value=S.default_date;
  $('#lim').disabled=true;$('#minalt').disabled=true;$('#lim').title=$('#minalt').title='fixed in a snapshot';$('#ver').textContent='v'+INIT.version+' · report'}
 VIEW=LS.get(RO?'tt_view_ro':'tt_view')||(RO?'promising':'station');document.querySelectorAll('.tab').forEach(t=>t.classList.toggle('on',t.dataset.v==VIEW));
 ['station','promising','sky','mpc'].forEach(k=>$('#v-'+k).hidden=k!=VIEW);
 $('#tonight').onclick=()=>{$('#date').value='';refresh()};
 $('#rank').onchange=()=>{LS.set('tt_rank',$('#rank').value);sortKey=null;renderTable()};
 $('#showall').onchange=renderTable;$('#filter').oninput=renderTable;$('#onlypri').onchange=renderTable;$('#onlymine').onchange=renderTable;
 $('#wamobtn').onclick=wamoCheck;$('#stbtn').onclick=openStations;$('#impbtn').onclick=openImport;$('#trkbtn').onclick=openTracklet;
 $('#modalbg').onclick=e=>{if(e.target.id=='modalbg')closeModal()};
 document.addEventListener('keydown',e=>{if(e.key=='Escape'){closeModal();closeDrawer()}});
 if(!INIT.stations.length){$('#summary').innerHTML='No station configured yet — add one with <b>Stations…</b>.';openStations();loadProgress();return}
 if(!INIT.n_orbits){$('#summary').innerHTML='No orbits yet — run <code>python tnotrack.py sync</code> and <code>fit --all</code>.';loadProgress();return}
 refresh();
}
function fillStations(){const sel=$('#station');const cur=sel.value||LS.get('tt_station');
 sel.innerHTML=INIT.stations.map(s=>`<option value="${esc(s.code)}">${esc(s.code)} · ${esc(s.name||'')}</option>`).join('');
 if(cur&&INIT.stations.some(s=>s.code==cur))sel.value=cur;
 const r=$('#replink');r.href='/report.html?site='+encodeURIComponent(INIT.stations.map(s=>s.code).join(','))}
async function refresh(){await Promise.all([loadPlan(),loadProgress()]);await loadView();if(SEL&&$('#drawer').classList.contains('open'))openCand(SEL);
 if(!RO)$('#replink').href='/report.html?'+new URLSearchParams({site:INIT.stations.map(s=>s.code).join(','),date:$('#date').value})}
function fbarVis(){const m=VIEW==='mpc';$('#fbar').style.display=m?'none':'';$('#summary').style.display=m?'none':''}
function setView(v){VIEW=v;LS.set(RO?'tt_view_ro':'tt_view',v);document.querySelectorAll('.tab').forEach(t=>t.classList.toggle('on',t.dataset.v==v));
 ['station','promising','sky','mpc'].forEach(k=>$('#v-'+k).hidden=k!=v);loadView()}
async function loadView(){fbarVis();if(VIEW=='promising')await loadPromising();else if(VIEW=='sky')await loadSky();else if(VIEW=='mpc')await loadMPC()}
let WAMO=null;const WOPEN=new Set();
async function loadMPC(){try{WAMO=await api('/api/wamo')}catch(e){$('#wamonote').textContent='Error: '+e.message;return}renderMPC()}
function wbadge(ch){const st=ch?ch.state:'unchecked',c=(WAMO&&WAMO.colors[st])||'#9aa0a6';return `<span class="pill" style="background:${c}">${esc(st.replace('_',' '))}</span>`}
function renderMPC(){const W=WAMO;if(!W)return;const n=W.candidates.reduce((a,g)=>a+g.entries.length,0);
 $('#wamonote').innerHTML=n?`${n} logged tracklet${n==1?'':'s'} for ${W.candidates.length} candidate${W.candidates.length==1?'':'s'} · last WAMO check: ${W.last?esc(W.last.replace('T',' ').slice(0,16))+' UTC':'never'}`:'No tracklets logged yet: use “Log tracklet…” with the lines you sent to the MPC.';
 $('#mtbl thead').innerHTML='<tr>'+['Candidate','Night','Stn','Obs','MPC state','Summary','MPC designation','Reference','Checked (UTC)',''].map(h=>`<th>${h}</th>`).join('')+'</tr>';
 let h='';for(const g of W.candidates){const c=COLORS[g.status]||'#888';g.entries.forEach((e,i)=>{const ch=e.check||{};
  const des=i==0?`${g.designation?esc(g.designation):''}${g.suggested&&g.suggested!==g.designation?`<div class="small">MPC: <b>${esc(g.suggested)}</b> <button class="ghost rw" style="padding:0 6px" onclick="setDesig('${esc(g.cid)}','${esc(g.suggested)}')">record</button></div>`:''}`:'';
  h+=`<tr style="background:${tint(c,.10)};box-shadow:inset 4px 0 0 ${c}"><td>${i==0?`<a style="cursor:pointer" onclick="openCand('${esc(g.cid)}')"><b>${esc(g.cid)}</b></a>${g.priority?' ★':''} ${pill(g.status)}`:''}</td>
  <td>${esc(e.night)}</td><td>${esc(e.station)}</td><td class="num">${e.n_lines}</td><td>${wbadge(e.check)}</td><td style="white-space:normal;min-width:180px">${esc(ch.summary||'not checked yet')}</td>
  <td>${des}</td><td>${esc(ch.ref||'')}</td><td class="small">${esc((ch.queried_at||'').replace('T',' ').slice(0,16))}</td>
  <td style="white-space:nowrap"><button class="ghost small" style="padding:0 5px" onclick="toggleW('${e.uuid}')" title="per-observation WAMO messages">${WOPEN.has(e.uuid)?'▾':'▸'}</button><button class="ghost small" style="padding:0 5px;margin-left:3px" title="copy the tracklet lines (to paste in the WAMO web form)" onclick="copyLines('${e.uuid}')">⧉</button></td></tr>`;
  if(WOPEN.has(e.uuid))h+=`<tr><td></td><td colspan="9"><div style="overflow-x:auto;max-width:860px"><pre class="small" style="margin:4px 0">${e.obs.length?e.obs.map(o=>esc(o.obs80)+'\n    → '+esc(o.text||o.status||'')).join('\n'):esc(e.tracklet)+'\n    → no WAMO result stored'}</pre></div></td></tr>`})}
 $('#mtbl tbody').innerHTML=h||`<tr><td colspan="10" class="empty">No tracklets logged yet.</td></tr>`}
const WCOL={published:'#10b981',identified:'#14b8a6',processing:'#3b82f6',itf:'#f59e0b',problem:'#dc2626',not_found:'#8a8f98',other:'#6b7280'};
function wbadge2(ch){return `<span class="pill" style="background:${WCOL[ch.state]||'#888'}">${esc((ch.state||'').replace('_',' '))}</span>`}
function toggleW(u){WOPEN.has(u)?WOPEN.delete(u):WOPEN.add(u);renderMPC()}
function copyLines(u){let t='';for(const g of WAMO.candidates)for(const e of g.entries)if(e.uuid==u)t=e.tracklet;
 const ok=()=>toast('Tracklet lines copied: paste them in the WAMO web form'),fb=()=>{const a=document.createElement('textarea');a.value=t;document.body.appendChild(a);a.select();try{document.execCommand('copy');ok()}catch(e){toast('Copy failed',true)}a.remove()};
 if(navigator.clipboard&&navigator.clipboard.writeText)navigator.clipboard.writeText(t).then(ok,fb);else fb()}
async function wamoCheck(){const b=$('#wamobtn');b.disabled=true;$('#wamonote').innerHTML='<span class="spin"></span>Asking the MPC…';
 try{const r=await api('/api/wamo/check',{all:$('#wamoall').checked});toast(r.messages[0]||'Done')}catch(e){toast(e.message,true);$('#wamonote').textContent='WAMO: '+e.message}
 b.disabled=false;await loadMPC();loadProgress()}
async function setDesig(cid,d){try{await api('/api/setdesig',{cand:cid,designation:d});toast(cid+': designation '+d+' recorded');await loadMPC()}catch(e){toast(e.message,true)}}
async function loadPromising(){$('#pnote').innerHTML='<span class="spin"></span>Ranking candidates for all stations…';
 const my=++SEQ.prom;let res;try{res=await api('/api/promising?'+new URLSearchParams({date:$('#date').value}))}catch(e){if(my===SEQ.prom){$('#pnote').textContent='Error: '+e.message;$('#ptbl tbody').innerHTML=''}return}
 if(my!==SEQ.prom)return;PROM=res;
 renderPromising()}
let FV=null,FH=0,FS=null,VDMAX=null,SLO=0.01,SHI=100;const VCAP=25;
function hoursOf(r){return $('#hmode').value=='win'?(r.hours_win||0):(r.hours||0)}
function passF(r){if(FV!=null&&(r.V==null||r.V>FV+1e-9))return false;if(FS!=null&&(r.smaj==null||r.smaj>FS*(1+1e-9)))return false;return hoursOf(r)>=FH-1e-9}
const s2t=v=>Math.round(1000*(Math.log10(v)-Math.log10(SLO))/(Math.log10(SHI)-Math.log10(SLO)));
const t2s=t=>Math.pow(10,Math.log10(SLO)+(t/1000)*(Math.log10(SHI)-Math.log10(SLO)));
const fmtS=v=>v<1?v.toFixed(2)+'″':v<10?v.toFixed(1)+'″':v<60?v.toFixed(0)+'″':(v/60).toFixed(1)+'′';
function sliderRanges(){if(!PLAN)return;const rows=PLAN.rows.filter(r=>!r.error);
 const vs=rows.map(r=>r.V).filter(v=>v!=null);if(vs.length){const vm=$('#vmax');VDMAX=Math.ceil(Math.max(...vs)*10)/10;
  const hi=Math.min(VCAP,Math.max(VDMAX,FV??0)),lo=Math.min(Math.floor(Math.min(...vs)*10)/10,hi-0.1);vm.min=lo.toFixed(1);vm.max=hi.toFixed(1);
  if(FV!=null&&FV>hi)FV=hi;if(FV==null&&VDMAX>hi)FV=hi;vm.value=FV==null?vm.max:Math.max(lo,FV)}
 const ss=rows.map(r=>r.smaj).filter(v=>v!=null&&v>0);if(ss.length){SLO=Math.max(0.01,Math.min(...ss)*0.95);SHI=Math.max(SLO*1.5,Math.max(...ss)*1.05,FS!=null?FS*1.05:0);
  if(FS!=null&&FS>=SHI)FS=null;$('#smax').value=FS==null?1000:Math.max(0,s2t(FS))}
 const win=$('#hmode').value=='win',hm=$('#hmin');const hmax=Math.max(1,Math.ceil(Math.max(0,...rows.map(hoursOf))));
 hm.step=win?1:0.25;hm.max=hmax;if(FH>hmax)FH=hmax;hm.value=FH;fLabels()}
function fLabels(){$('#vval').textContent=FV==null?'any':FV.toFixed(1);$('#sval').textContent=FS==null?'any':fmtS(FS);$('#hval').textContent=(Number.isInteger(FH)?FH:FH.toFixed(2))+' h';
 const lim=PLAN&&PLAN.meta.lim;$('#fnote').innerHTML=(FV!=null&&lim!=null&&FV>lim&&!$('#showall').checked&&VIEW=='station')?`objects fainter than the station limit (V ${lim}) are still hidden: tick “include too faint”`:''}
function onSlide(){const vm=$('#vmax');FV=(+vm.value>=+vm.max&&(VDMAX==null||VDMAX<=+vm.max))?null:+vm.value;FH=+$('#hmin').value;
 const st=+$('#smax').value;FS=st>=1000?null:t2s(st);fLabels();
 LS.set('tt_fv',FV==null?'':String(FV));LS.set('tt_fh',String(FH));LS.set('tt_fs',FS==null?'':String(FS));renderAllViews()}
function renderAllViews(){renderTable();if(PROM&&VIEW=='promising')renderPromising();filterSky()}
function filterSky(){if(!PLAN)return;const by={};PLAN.rows.forEach(r=>by[r.cid]=r);
 document.querySelectorAll('#sky a').forEach(a=>{const r=by[(a.getAttribute('href')||'').replace('#cand-','')];a.style.display=(!r||passF(r))?'':'none'})}
function renderPromising(){const N=PROM.days,sel=$('#station').value;
 // the ranking is across all stations; the per-night columns show the station selected at the top
 const rowsAll=PROM.rows.map(r=>{const p=r.per_site.find(x=>x.code==sel);
   return Object.assign({},r,p?{margin:p.margin,hours:p.tonight,hours_win:p.win,nights_win:p.nights,best_ut:p.best_ut,maxalt:p.maxalt,faint_here:p.faint}:{margin:null,hours:0,hours_win:0,nights_win:null,best_ut:'',maxalt:null,faint_here:true})});
 const rows=rowsAll.filter(passF);
 $('#pnote').innerHTML=`Night of ${esc(PROM.date)}. Ranked across all stations by magnitude margin (station limit − V, up to 1.5 mag) and hours above the minimum altitude in darkness over the next ${N} nights (up to 3 h/night on average), half each, at each candidate's best station. Columns marked <b>${esc(sel)}</b> refer to the station selected at the top. ★ = priority.`;
 $('#ptbl thead').innerHTML='<tr>'+['#','★','ID','Status','Assigned','Promise','V','Best stn',`Δmag ${sel}`,`Hrs tonight ${sel}`,`Hrs next ${N} n ${sel}`,`Nights ≥1h ${sel}`,`Best UT ${sel}`,`Max alt ${sel}`,'1σ″','All stations (h tonight / next n)','Last activity'].map(h=>`<th>${esc(h)}</th>`).join('')+'</tr>';
 $('#ptbl tbody').innerHTML=rows.length?rows.map((r,i)=>{const c=COLORS[r.status]||'#888';return `<tr data-c="${esc(r.cid)}" style="cursor:pointer;background:${tint(c,.12)};box-shadow:inset 4px 0 0 ${c}">
 <td class="num">${i+1}</td><td class="star${r.priority?' on':''}">★</td><td><b>${esc(r.cid)}</b></td><td title="${esc(INIT.status_help[r.status]||'')}">${pill(r.status)}</td>
 <td>${r.assigned.map(a=>`<span class="asg">${esc(a)}</span>`).join('')}</td><td class="num"><b>${f(r.promise,0)}</b></td><td class="num">${f(r.V)}</td><td>${esc(r.site)}</td><td class="num${r.faint_here?' mut':''}" title="${r.faint_here?'fainter than the limit of '+esc(sel):''}">${sgn(r.margin)}</td>
 <td class="num">${f(r.hours)}</td><td class="num">${f(r.hours_win,0)}</td><td class="num">${r.nights_win??'–'}</td><td>${esc(r.best_ut||'–')}</td><td class="num">${r.maxalt!=null?f(r.maxalt,0)+'°':'–'}</td><td class="num">${sg(r.smaj)}</td>
 <td class="small">${r.per_site.map(p=>`${p.code==sel?'<b>':''}${esc(p.code)}: ${f(p.tonight)}/${f(p.win,0)}${p.code==sel?'</b>':''}${p.faint?' <span class="mut">(faint)</span>':''}`).join(' · ')}</td><td>${esc(r.last||'')}</td></tr>`}).join(''):`<tr><td colspan="17" class="empty">${rowsAll.length?'No candidate passes the sliders.':'No candidate is bright enough and observable from the configured stations.'}</td></tr>`;
 if(rowsAll.length>rows.length)$('#pnote').innerHTML+=` <b>${rowsAll.length-rows.length} hidden by the sliders.</b>`;
 document.querySelectorAll('#ptbl tbody tr[data-c]').forEach(tr=>tr.onclick=()=>openCand(tr.dataset.c))}
async function loadSky(){$('#sky').innerHTML='<span class="spin"></span>Drawing…';
 const my=++SEQ.sky;try{const r=await api('/api/skymap?'+new URLSearchParams({site:$('#station').value,date:$('#date').value}));if(my!==SEQ.sky)return;
  $('#sky').innerHTML=r.svg+`<div class="small mut" style="margin-top:6px">Positions at mid-night from ${esc($('#station').value)}; colour = recovery status; gold line = ecliptic, purple dashed = galactic plane, red dashed = southern limit for a transit above the station's minimum altitude. Click a dot for details.</div>`;
  document.querySelectorAll('#sky a').forEach(a=>{const cid=(a.getAttribute('href')||'').replace('#cand-','');a.onclick=e=>{e.preventDefault();openCand(cid)}});filterSky()}
 catch(e){$('#sky').textContent='Error: '+e.message}}
async function loadPlan(){
 const st=$('#station').value;if(!st)return;LS.set('tt_station',st);
 const q=new URLSearchParams({site:st,date:$('#date').value,lim:$('#lim').value,minalt:$('#minalt').value});
 $('#summary').innerHTML='<span class="spin"></span>Computing positions for '+esc(st)+'…';
 const my=++SEQ.plan;let res;try{res=await api('/api/plan?'+q)}catch(e){if(my===SEQ.plan)$('#summary').textContent='Error: '+e.message;return}
 if(my!==SEQ.plan)return;PLAN=res;
 $('#date').value=PLAN.meta.date;$('#lim').placeholder=PLAN.meta.lim;$('#minalt').placeholder=PLAN.meta.min_alt;
 $('#summary').textContent=PLAN.meta.summary;sliderRanges();renderTable()}
const COLS=[
 ['#',null],['★','priority'],['ID','cid'],['Status','status_rank'],['Assigned','asg'],['V','V','num'],['Δmag','margin','num'],['Hrs tonight','hours','num'],['Best UT','best_ut'],
 ['Max alt','maxalt','num'],['Window UT','win_ut'],['Hrs next Nn','hours_win','num'],['RA','ra_deg'],['Dec','dec_deg'],
 ['1σ″','smaj','num'],['Moon°','moon_sep','num'],['Score','score','num'],['Promise','promise','num'],['Notes',null]];
function renderTable(){
 if(!PLAN)return;const rank=$('#rank').value,all=$('#showall').checked,q=$('#filter').value.toLowerCase();
 const here=$('#station').value;
 let rows=PLAN.rows.filter(r=>!r.error);rows.forEach(r=>{r.status_rank=INIT.statuses.indexOf(r.status);r.asg=(r.assigned||[]).join(',')});
 if($('#onlypri').checked)rows=rows.filter(r=>r.priority);
 if($('#onlymine').checked)rows=rows.filter(r=>(r.assigned||[]).includes(here));
 if(!all)rows=rows.filter(r=>r.observable&&!r.faint);
 const nPre=rows.length;rows=rows.filter(passF);const nSl=nPre-rows.length;
 if(statusFilter!='all')rows=rows.filter(r=>r.status==statusFilter);
 if(q)rows=rows.filter(r=>(r.cid+' '+r.status+' '+r.tags.join(' ')).toLowerCase().includes(q));
 const ok=r=>(r.observable&&!r.faint)?0:1;
 if(sortKey)rows.sort((a,b)=>{const x=a[sortKey],y=b[sortKey];return ((x>y)-(x<y))*(sortAsc?1:-1)});
 else rows.sort((a,b)=>ok(a)-ok(b)||(rank=='promise'?(b.promise-a.promise)||(b.score-a.score):(b.score-a.score)));
 const N=PLAN.meta.window_days;
 $('#tbl thead').innerHTML='<tr>'+COLS.map(([h,k,c],i)=>`<th class="${c||''}" data-k="${k||''}">${h.replace('Nn',N+' n')}${sortKey&&k==sortKey?(sortAsc?' ▲':' ▼'):''}</th>`).join('')+'</tr>';
 document.querySelectorAll('#tbl th').forEach(th=>{if(th.dataset.k)th.onclick=()=>{const k=th.dataset.k;if(sortKey==k)sortAsc=!sortAsc;else{sortKey=k;sortAsc=['cid','best_ut','win_ut','ra_deg','dec_deg'].includes(k)};renderTable()}});
 if(!rows.length){$('#tbl tbody').innerHTML=`<tr><td colspan="${COLS.length}" class="empty">No candidate matches. Try “include too faint / not observable”, a fainter limit or a lower minimum altitude.</td></tr>`}
 else $('#tbl tbody').innerHTML=rows.map((r,i)=>{const c=COLORS[r.status]||'#888';const dim=ok(r)?'opacity:.55;':'';
  return `<tr data-c="${esc(r.cid)}" class="${r.cid==SEL?'sel':''}" style="${dim}background:${tint(c,.12)};box-shadow:inset 4px 0 0 ${c}">
  <td class="num">${i+1}</td><td class="star${r.priority?' on':''}" data-star="${esc(r.cid)}" title="${RO?(r.priority?'priority target':''):'toggle priority'}">★</td><td><b>${esc(r.cid)}</b></td><td title="${esc(INIT.status_help[r.status]||'')}">${pill(r.status)}</td>
  <td>${(r.assigned||[]).map(a=>`<span class="asg${a==here?' here':''}">${esc(a)}</span>`).join('')}</td><td class="num">${f(r.V)}</td><td class="num">${sgn(r.margin)}</td>
  <td class="num">${f(r.hours)}</td><td>${r.observable?esc(r.best_ut):'–'}</td><td class="num">${r.observable?f(r.maxalt,0)+'°':'–'}</td><td>${esc(r.win_ut)}</td>
  <td class="num" title="${r.nights_win??0} nights with ≥1 h">${f(r.hours_win,0)}</td><td>${esc(r.ra)}</td><td>${esc(r.dec)}</td><td class="num">${sg(r.smaj)}</td>
  <td class="num">${f(r.moon_sep,0)}</td><td class="num">${f(r.score,0)}</td><td class="num">${f(r.promise,0)}</td>
  <td class="notes">${(r.observable?[]:['not observable']).concat(r.tags.filter(t=>t!='★ priority'&&t!='not yet recovered'&&!t.startsWith('assigned to '+here))).map(t=>`<span class="tag">${esc(t)}</span>`).join('')}</td></tr>`}).join('');
 document.querySelectorAll('#tbl tbody tr[data-c]').forEach(tr=>tr.onclick=()=>openCand(tr.dataset.c));
 if(!RO)document.querySelectorAll('#tbl td[data-star]').forEach(td=>td.onclick=e=>{e.stopPropagation();togglePriority(td.dataset.star,!td.classList.contains('on'))});
 $('#count').textContent=`${rows.length} shown · ${PLAN.counts.faint} too faint · ${PLAN.counts.unobservable} not observable`+(nSl?` · ${nSl} hidden by sliders`:'')}
async function loadProgress(){
 const P=await api('/api/progress');const tot=P.total||1;
 $('#bar').innerHTML=INIT.statuses.map(s=>P.counts[s]?`<div title="${s}: ${P.counts[s]}" style="width:${100*P.counts[s]/tot}%;background:${COLORS[s]}"></div>`:'').join('');
 $('#legend').innerHTML=INIT.statuses.map(s=>`<span title="${esc(INIT.status_help[s])}"><span class="dot" style="background:${COLORS[s]}"></span>${s} <b>${P.counts[s]}</b></span>`).join('');
 $('#netobs').innerHTML=`${P.total} candidates · ${P.n_net_obs} network observations`+(P.recovered.length?`<br>recovered (≥2 nights): ${P.recovered.map(c=>`<a onclick="openCand('${esc(c)}')">${esc(c)}</a>`).join(', ')}`:'')+(P.reported.length?`<br>reported (1 night): ${P.reported.map(c=>`<a onclick="openCand('${esc(c)}')">${esc(c)}</a>`).join(', ')}`:'');
 const chip=(c,st)=>`<a class="pill" style="background:${COLORS[st]};cursor:pointer;margin:1px" onclick="openCand('${esc(c)}')" title="${esc(st)}">${esc(c)}</a>`;
 $('#prilist').innerHTML=P.priority.length?P.priority.map(x=>chip(x.cid,x.status)+(x.assigned.length?`<span class="small mut">→${esc(x.assigned.join(','))}</span> `:'<span class="small warn" title="not assigned">→?</span> ')).join(''):'<div class="mut small">None flagged — click ★ in the table.</div>';
 const stOf={};PLAN&&PLAN.rows.forEach(r=>stOf[r.cid]=r.status);
 $('#asglist').innerHTML=Object.keys(P.assigned).length?Object.entries(P.assigned).map(([k,v])=>`<div style="margin:3px 0"><b>${esc(k)}</b> ${v.map(c=>chip(c,stOf[c]||'open')).join('')}</div>`).join(''):'<div class="mut small">No assignments yet (candidate panel → assign).</div>';
 const grp=[['Planned',['planned']],['Tried',['attempted','not_found','weather']],['Found',['detected','measured']],['Reported',['reported']]];
 $('#bystation').innerHTML=P.by_station.length?`<table class="small"><tr><th>Stn</th>${grp.map(([g,ks])=>`<th class="num" title="${ks.join(', ')}">${g}</th>`).join('')}<th class="num" title="distinct candidates">Objs</th></tr>`+
  P.by_station.map(s=>`<tr><td><b>${esc(s.station)}</b></td>${grp.map(([g,ks])=>`<td class="num">${ks.reduce((a,k)=>a+(s[k]||0),0)||''}</td>`).join('')}<td class="num">${s.candidates||''}</td></tr>`).join('')+'</table>':'<div class="mut small">No log entries yet.</div>';
 $('#recent').innerHTML=P.recent.length?P.recent.map(L=>`<li><span class="dot" style="background:${COLORS[{detected:'reported',measured:'reported',not_found:'attempted',weather:'open'}[L.status]||L.status]||'#888'}"></span>
  <a onclick="openCand('${esc(L.cand_id)}')">${esc(L.cand_id)}</a> ${esc(L.status)} · ${esc(L.night)} · ${esc(L.station||'')} ${esc(L.observer||'')}</li>`).join(''):'<li class="mut">Nothing yet.</li>'}
function closeDrawer(){$('#drawer').classList.remove('open');SEL=null;document.querySelectorAll('#tbl tr.sel').forEach(t=>t.classList.remove('sel'))}
// ---- orbit diagram (two-body, heliocentric ecliptic J2000; planets from JPL mean elements) ----
const KG=0.01720209895,D2R=Math.PI/180;let ORB=null;
function solveE(M,e){let E=M+e*Math.sin(M);for(let k=0;k<50;k++){const d=(E-e*Math.sin(E)-M)/(1-e*Math.cos(E));E-=d;if(Math.abs(d)<1e-12)break}return E}
function rotEl(el,xp,yp){const O=el.node*D2R,w=el.w*D2R,i=el.i*D2R,cO=Math.cos(O),sO=Math.sin(O),cw=Math.cos(w),sw=Math.sin(w),ci=Math.cos(i),si=Math.sin(i);
 return [(cw*cO-sw*sO*ci)*xp+(-sw*cO-cw*sO*ci)*yp,(cw*sO+sw*cO*ci)*xp+(-sw*sO+cw*cO*ci)*yp,(sw*si)*xp+(cw*si)*yp]}
function atE(el,E){return rotEl(el,el.a*(Math.cos(E)-el.e),el.a*Math.sqrt(1-el.e*el.e)*Math.sin(E))}
function posAt(el,mjd){const n=KG/Math.pow(el.a,1.5)/D2R;let M=((el.M+n*(mjd-el.epoch))%360+540)%360-180;return atE(el,solveE(M*D2R,el.e))}
function ellPts(el,N){const p=[];for(let k=0;k<=N;k++)p.push(atE(el,2*Math.PI*k/N));return p}
function planetEl(name,mjd){const [e0,r]=INIT.planets[name],T=(mjd-51544.5)/36525,v=e0.map((x,k)=>x+r[k]*T);return {a:v[0],e:v[1],i:v[2],node:v[5],w:v[4]-v[5],M:v[3]-v[4],epoch:mjd}}
function niceBar(R){const t=R/3,p=Math.pow(10,Math.floor(Math.log10(t)));for(const m of [1,2,5,10])if(m*p>=t*0.7)return m*p;return 10*p}
// interactive 3D view: orthographic projection, drag = rotate, wheel = zoom, shift/right-drag = pan
let OV={az:0,el:90,zoom:1,px:0,py:0},O3=null,OT=0,OPLAY=null;
const mjdISO=m=>new Date((m-40587)*86400000).toISOString().slice(0,10),mjdUT=m=>new Date((m-40587)*86400000).toISOString().slice(0,16).replace('T',' ')+' UT';let OCID=null;
const isoMJD=s=>{const [y,mo,d]=s.split('-').map(Number);const t=new Date(0);t.setUTCFullYear(y,mo-1,d);t.setUTCHours(0,0,0,0);return t.getTime()/86400000+40587};
function orbSetup(){const o=ORB.o;if(!o||o.a==null||!(o.e<1)||o.M==null)return null;
 const el={a:o.a,e:o.e,i:o.i,node:o.node,w:o.argperi,M:o.M,epoch:o.epoch},mjd=ORB.mjd,Q=o.a*(1+o.e);
 const pl=[['emb','Earth','#4f8fd8'],['jupiter','J','#c08a55'],['saturn','S','#c8b26a'],['uranus','U','#5fb3b3'],['neptune','N','#4f6fd8']].map(([nm,lab,c])=>{const pe=planetEl(nm,mjd);return {nm,lab,c,a:pe.a,orbit:ellPts(pe,180)}});
 const ring=(r,ccw)=>{const p=[];for(let k=0;k<=120;k++){const t=(ccw?1:-1)*2*Math.PI*k/120;p.push([r*Math.cos(t),r*Math.sin(t),0])}return p};
 return {el,o,Q,P:Math.min(Math.pow(o.a,1.5),1000),R:Math.min(Math.max(1.08*Q,35),3000),pl,orbit:ellPts(el,360),q:atE(el,0),kb:[ring(50,true),ring(30,false)]}}
function orbRender(){const cv=$('#orbcv');if(!cv||!O3)return;const dpr=window.devicePixelRatio||1,W=cv.clientWidth,H=cv.clientHeight;
 if(cv.width!==Math.round(W*dpr)||cv.height!==Math.round(H*dpr)){cv.width=Math.round(W*dpr);cv.height=Math.round(H*dpr)}
 const g=cv.getContext('2d');g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,W,H);
 const css=getComputedStyle(document.body),fg=css.getPropertyValue('--fg').trim()||'#222',mut=css.getPropertyValue('--mut').trim()||'#888',acc=css.getPropertyValue('--acc').trim()||'#2563eb';
 const a=OV.az*D2R,e=OV.el*D2R,ca=Math.cos(a),sa=Math.sin(a),se=Math.sin(e),ce=Math.cos(e),k=(Math.min(W,H)/2-12)/O3.R*OV.zoom,cx=W/2+OV.px,cy=H/2+OV.py;
 const P=v=>{const x1=v[0]*ca+v[1]*sa,y1=-v[0]*sa+v[1]*ca;return [cx+x1*k,cy-(y1*se+v[2]*ce)*k]};
 const line=(pts,col,w,dash,alpha)=>{g.beginPath();pts.forEach((v,i)=>{const q=P(v);i?g.lineTo(q[0],q[1]):g.moveTo(q[0],q[1])});g.strokeStyle=col;g.lineWidth=w;g.globalAlpha=alpha??1;g.setLineDash(dash||[]);g.stroke();g.globalAlpha=1;g.setLineDash([])};
 const dot=(v,r,col,lab,bold)=>{const q=P(v);g.beginPath();g.arc(q[0],q[1],r,0,2*Math.PI);g.fillStyle=col;g.fill();if(lab){g.fillStyle=bold?fg:mut;g.font=(bold?'600 ':'')+'11px system-ui,sans-serif';g.fillText(lab,q[0]+r+3,q[1]-3)}};
 // Kuiper belt ring in the ecliptic plane
 g.beginPath();for(const ring of O3.kb)ring.forEach((v,i)=>{const q=P(v);i?g.lineTo(q[0],q[1]):g.moveTo(q[0],q[1])});g.fillStyle='rgba(139,92,246,.08)';g.fill('evenodd');
 // vernal equinox direction
 line([[0,0,0],[O3.R*0.95,0,0]],mut,1,[2,3],.6);{const q=P([O3.R*0.97,0,0]);g.fillStyle=mut;g.font='12px system-ui';g.fillText('♈︎',q[0]-4,q[1]+4)}
 const mjd=ORB.mjd+OT;
 for(const p of O3.pl){if(p.a*k<3&&p.nm!=='emb')continue;line(p.orbit,mut,1,null,.45);if(p.a*k>5)dot(posAt(planetEl(p.nm,mjd),mjd),3,p.c,p.lab)}
 // candidate orbit: solid above the ecliptic, dashed below
 let seg=[O3.orbit[0]],up=O3.orbit[0][2]>=0;for(let i=1;i<O3.orbit.length;i++){const v=O3.orbit[i],u=v[2]>=0;seg.push(v);if(u!==up||i==O3.orbit.length-1){line(seg,acc,1.8,up?null:[5,4]);seg=[v];up=u}}
 dot(O3.q,2.5,acc,'q');dot([0,0,0],4.5,'#f5b301');
 const c=posAt(O3.el,mjd),col=COLORS[ORB.status]||acc;line([c,[c[0],c[1],0]],col,1,[2,2],.8);dot([c[0],c[1],0],1.8,col);dot(c,5,col,ORB.cid,true);
 // scale bar and orientation readout
 const bar=niceBar(O3.R/OV.zoom);g.strokeStyle=mut;g.lineWidth=1.2;g.beginPath();g.moveTo(10,H-12);g.lineTo(10+bar*k,H-12);g.stroke();g.fillStyle=mut;g.font='11px system-ui';g.fillText(bar+' au',10,H-17);
 g.textAlign='right';g.fillText(`tilt ${Math.round(OV.el)}° · azimuth ${Math.round(((OV.az%360)+360)%360)}°`,W-8,H-8);g.font='600 12px system-ui';g.fillStyle=fg;g.fillText(mjdUT(mjd),W-8,18);g.textAlign='left';
 const rn=Math.hypot(...c),be=Math.asin(c[2]/rn)/D2R,la=(Math.atan2(c[1],c[0])/D2R+360)%360,yr=OT/365.25;
 const op=$('#orbpos');if(op)op.textContent=`Position at ${mjdUT(mjd)}${OT?` (${yr>=0?'+':''}${Math.abs(yr)<2?(OT>=0?'+':'')+Math.round(OT)+' d':yr.toFixed(1)+' yr'} from the night of ${ORB.date})`:''}: r = ${rn.toFixed(2)} au, λ = ${la.toFixed(1)}°, β = ${be>=0?'+':''}${be.toFixed(1)}°`;
 const sl=$('#orbsl'),di=$('#orbdate');if(sl&&document.activeElement!==sl)sl.value=OT;if(di&&document.activeElement!==di)di.value=mjdISO(mjd)}
function orbSetT(t){const half=O3.P*365.25/2;OT=Math.max(-half,Math.min(half,t));orbRender()}
function orbPlay(){const btn=$('#orbplay');if(OPLAY){cancelAnimationFrame(OPLAY);OPLAY=null;if(btn)btn.textContent='▶';return}
 if(btn)btn.textContent='❚❚';const half=O3.P*365.25/2,speed=2*half/30;let last=null;
 const step=ts=>{if(!$('#orbcv')){OPLAY=null;return}if(last!=null){let t=OT+speed*(ts-last)/1000;if(t>half)t=-half;OT=t;orbRender()}last=ts;OPLAY=requestAnimationFrame(step)};OPLAY=requestAnimationFrame(step)}
function orbView(v){const n=O3?O3.el.node:0;Object.assign(OV,{top:{az:0,el:90},edge:{az:n-90,el:0},oblique:{az:-35,el:28}}[v]||{},{px:0,py:0});if(v==='fit')Object.assign(OV,{zoom:1,px:0,py:0});orbRender()}
function orbZoom(f,mx,my){const cv=$('#orbcv');if(!cv)return;const W=cv.clientWidth,H=cv.clientHeight;mx=mx??W/2;my=my??H/2;const z=Math.min(200,Math.max(0.1,OV.zoom*f)),r=z/OV.zoom;
 OV.px=(mx-W/2)-(mx-W/2-OV.px)*r;OV.py=(my-H/2)-(my-H/2-OV.py)*r;OV.zoom=z;orbRender()}
function orbBind(){const cv=$('#orbcv');if(!cv)return;let drag=null,pinch=null;
 cv.oncontextmenu=e=>e.preventDefault();
 cv.onpointerdown=e=>{cv.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,pan:e.shiftKey||e.button===2,id:e.pointerId}};
 cv.onpointermove=e=>{if(!drag||pinch||e.pointerId!==drag.id)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY;
  if(drag.pan){OV.px+=dx;OV.py+=dy}else{OV.az-=dx*0.4;OV.el=Math.max(-90,Math.min(90,OV.el+dy*0.4))}orbRender()};
 cv.onpointerup=cv.onpointercancel=()=>{drag=null};
 cv.addEventListener('wheel',e=>{e.preventDefault();const r=cv.getBoundingClientRect();orbZoom(e.deltaY<0?1.15:1/1.15,e.clientX-r.left,e.clientY-r.top)},{passive:false});
 cv.addEventListener('touchstart',e=>{if(e.touches.length===2){const d=Math.hypot(e.touches[0].clientX-e.touches[1].clientX,e.touches[0].clientY-e.touches[1].clientY);pinch={d};drag=null}},{passive:true});
 cv.addEventListener('touchmove',e=>{if(pinch&&e.touches.length===2){e.preventDefault();const d=Math.hypot(e.touches[0].clientX-e.touches[1].clientX,e.touches[0].clientY-e.touches[1].clientY);orbZoom(d/pinch.d);pinch.d=d}},{passive:false});
 cv.addEventListener('touchend',()=>{pinch=null});
 cv.ondblclick=()=>{OV={az:0,el:90,zoom:1,px:0,py:0};orbRender()}}
function orbFull(){const w=$('#orbwrap3');if(!w)return;if(document.fullscreenElement||document.webkitFullscreenElement){(document.exitFullscreen||document.webkitExitFullscreen).call(document)}
 else (w.requestFullscreen||w.webkitRequestFullscreen).call(w)}
document.addEventListener('fullscreenchange',()=>setTimeout(orbRender,50));document.addEventListener('webkitfullscreenchange',()=>setTimeout(orbRender,50));window.addEventListener('resize',()=>orbRender());
function drawOrbit(){const box=$('#orbbox');if(!box||!ORB)return;O3=orbSetup();
 if(!O3){box.innerHTML='<div class="small mut">No bound orbit to draw.</div>';return}
 const o=O3.o;
 box.innerHTML=`<div id="orbwrap3" class="orb3"><div class="orbbar"><button class="ghost zb" onclick="orbZoom(1/1.4)" title="zoom out">−</button><button class="ghost zb" onclick="orbZoom(1.4)" title="zoom in">+</button>
 <button class="ghost zb" onclick="orbView('fit')">fit</button><span class="sep"></span><button class="ghost zb" onclick="orbView('top')">Top</button><button class="ghost zb" onclick="orbView('edge')" title="looking along the line of nodes">Edge-on</button><button class="ghost zb" onclick="orbView('oblique')">Oblique</button>
 <span class="spacer"></span><button class="ghost zb" onclick="orbFull()" title="fullscreen">⛶</button></div>
 <canvas id="orbcv"></canvas>
 <div class="orbtime"><button class="ghost zb" id="orbplay" onclick="orbPlay()" title="animate">▶</button>
 <input type="range" id="orbsl" min="${-O3.P*365.25/2}" max="${O3.P*365.25/2}" step="${O3.P*365.25/2000}" value="0" title="date: one orbital period centred on the selected night">
 <input type="date" id="orbdate" title="pick a date"><button class="ghost zb" onclick="orbSetT(0)" title="back to the selected night">night</button>
 <span class="mut small">±${Math.round(O3.P/2)} yr</span></div>
 <div id="orbpos" class="small" style="margin:0 0 4px"></div>
 <div class="small mut orbhint">Drag to rotate · scroll or pinch to zoom · shift-drag or right-drag to pan · double-click to reset. Orbit solid above the ecliptic, dashed below; q = perihelion; dotted line drops to the ecliptic; shaded ring = Kuiper belt (30–50 au); ♈︎ = vernal equinox.</div></div>
 <div class="small" style="margin-top:6px">a = ${f(o.a,1)} au · e = ${f(o.e,3)} · i = ${f(o.i,1)}° · Ω = ${f(o.node,1)}° · ω = ${f(o.argperi,1)}° · q = ${f(o.q,1)} au · Q = ${f(O3.Q,1)} au · P ≈ ${Math.round(Math.pow(o.a,1.5))} yr<br>
 Two-body drawing from the fitted osculating elements, planets from JPL mean elements: positions decades away from now are indicative only.</div>`;
 orbBind();$('#orbsl').oninput=e=>orbSetT(+e.target.value);$('#orbdate').onchange=e=>{if(e.target.value)orbSetT(isoMJD(e.target.value)-ORB.mjd+0.25)};
 if(OPLAY){cancelAnimationFrame(OPLAY);OPLAY=null}if(OCID!==ORB.cid){OT=0;OCID=ORB.cid}OT=Math.max(-O3.P*365.25/2,Math.min(O3.P*365.25/2,OT));requestAnimationFrame(orbRender)}
// background lightness 0 (black) .. 1 (white): twilight from the Sun, moonlight from the K&S sky brightening
function sunL(h){const P=[[-18,0],[-12,.16],[-6,.38],[0,.66],[0.01,.9],[6,1]];if(h<=-18)return 0;if(h>=6)return 1;
 for(let i=1;i<P.length;i++)if(h<=P[i][0]){const [a,la]=P[i-1],[b,lb]=P[i];return la+(lb-la)*(h-a)/(b-a)}return 1}
const moonL=dm=>dm>0?0.62*Math.sqrt(Math.min(dm,3.5)/3.5):0;
const grey=L=>{const v=Math.round(255*Math.min(1,Math.max(0,L)));return `rgb(${v},${v},${v})`};
// Aladin Lite at a predicted position. The link opens a small page that loads Aladin Lite through its API and centres it with
// gotoRaDec() in decimal degrees (no text parsing), with a 3-sigma circle; the plain URL is kept as a fallback.
const ALADIN='https://aladin.cds.unistra.fr/AladinLite/',ALADIN_JS='https://aladin.cds.unistra.fr/AladinLite/api/v3/latest/aladin.js',ALADIN_SURVEY='P/DSS2/color';
function sexa2deg(s,hours){const t=String(s).trim(),sg=t.startsWith('-')?-1:1,p=t.replace(/^[+-]/,'').split(/[\s:]+/).map(Number);return sg*(p[0]+(p[1]||0)/60+(p[2]||0)/3600)*(hours?15:1)}
function ephDeg(e){return [e.ra_deg??sexa2deg(e.ra,true),e.dec_deg??sexa2deg(e.dec,false)]}
function aladinFov(smaj,stn){const S=(INIT.stations||[]).find(x=>x.code==stn)||{},fovA=(S.fov_arcmin||20)*1.5/60;return Math.min(3,Math.max(0.05,fovA,smaj?6*smaj/3600*1.2:0))}
function aladinDirect(e,stn){const [ra,dec]=ephDeg(e);
 return ALADIN+'?target='+encodeURIComponent(ra.toFixed(5)+' '+(dec<0?'-':'+')+Math.abs(dec).toFixed(5))+'&fov='+aladinFov(e.smaj,stn).toFixed(3)+'&survey='+encodeURIComponent(ALADIN_SURVEY)}
function openAladin(ev,i){const e=DETAIL&&DETAIL.eph&&DETAIL.eph[i];if(!e)return true;const st=$('#station').value,[ra,dec]=ephDeg(e),fov=aladinFov(e.smaj,st),r3=3*(e.smaj||0);
 const w=window.open('','_blank');if(!w)return true;            // pop-up blocked: follow the plain link instead
 const night=(DETAIL.night&&DETAIL.night.date)||'';
 const html=`<!DOCTYPE html><html><head><meta charset="utf-8"><title>${esc(DETAIL.cid)} ${esc(e.ut)} UT - Aladin Lite</title>
<style>html,body{margin:0;height:100%;font:13px system-ui,sans-serif;background:#000}#hd{position:absolute;top:0;left:0;right:0;height:36px;display:flex;align-items:center;gap:14px;padding:0 12px;background:#15171a;color:#e6e7e9}
#hd a{color:#8ab4ff}#al{position:absolute;top:36px;bottom:0;left:0;right:0}#msg{color:#bbb;padding:20px}</style></head><body>
<div id="hd"><b>${esc(DETAIL.cid)}</b><span>night of ${esc(night)}, ${esc(e.ut)} UT · RA ${esc(e.ra)} Dec ${esc(e.dec)} (${ra.toFixed(5)}°, ${dec>=0?'+':''}${dec.toFixed(5)}°) · V ${e.V!=null?e.V.toFixed(1):'–'} · 1σ ${e.smaj!=null?e.smaj.toFixed(1):'–'}″${r3>2?' · red circle = 3σ':''} · cross = prediction (gap ±2″, zoom in)</span>
<a href="${aladinDirect(e,st)}">plain Aladin Lite link</a></div><div id="al"><div id="msg">Loading Aladin Lite…</div></div>
<script>
(function(){var RA=${ra},DEC=${dec},FOV=${fov},R3=${r3},sc=document.createElement('script');
 function fail(){document.getElementById('msg').textContent='Could not load Aladin Lite (no connection?). Try the plain link above.'}
 sc.src='${ALADIN_JS}';sc.charset='utf-8';sc.onerror=fail;sc.onload=function(){if(!window.A)return fail();start()};document.head.appendChild(sc);
 function start(){A.init.then(function(){document.getElementById('al').innerHTML='';
  var a=A.aladin('#al',{survey:'${ALADIN_SURVEY}',fov:FOV,target:RA.toFixed(6)+' '+(DEC>=0?'+':'')+DEC.toFixed(6),cooFrame:'ICRSd',showReticle:false});
  a.gotoRaDec(RA,DEC);a.setFov(FOV);
  try{var ov=A.graphicOverlay({color:'#ff3b3b',lineWidth:2});a.addOverlay(ov);
   var cd=Math.cos(DEC*Math.PI/180),as=1/3600;
   function ticks(g,L){ov.add(A.polyline([[RA-L/cd,DEC],[RA-g/cd,DEC]]));ov.add(A.polyline([[RA+g/cd,DEC],[RA+L/cd,DEC]]));
    ov.add(A.polyline([[RA,DEC-L],[RA,DEC-g]]));ov.add(A.polyline([[RA,DEC+g],[RA,DEC+L]]))}
   ticks(2*as,8*as);                                            // fine cross: gap +-2", for zoomed-in checks
   var g2=Math.max(FOV/60,R3*as*1.15,20*as);ticks(g2,g2*2.2);   // finder ticks, clear of the target and the 3-sigma circle
   if(R3>2)ov.add(A.circle(RA,DEC,R3/3600));}catch(err){console.warn(err)}
 })}})();
<\/script></body></html>`;
 w.document.open();w.document.write(html);w.document.close();return false}
function chartSVG(c){if(!c)return'';const W=620,H=190,L=30,T=16,B=18,R=6,n=c.t.length,pw=W-L-R,ph=H-T-B,X=i=>L+pw*i/(n-1),Y=a=>T+ph*(1-Math.max(0,a)/90);
 const dm=c.dm||c.t.map(()=>0);
 let s=`<svg viewBox="0 0 ${W} ${H}" style="width:100%">`;
 // background: one slice per time step
 for(let i=0;i<n;i++){const x0=i?(X(i-1)+X(i))/2:L,x1=i<n-1?(X(i)+X(i+1))/2:W-R;
  s+=`<rect x="${x0.toFixed(2)}" y="${T}" width="${(x1-x0+1.2).toFixed(2)}" height="${ph}" fill="${grey(Math.max(sunL(c.sun[i]),moonL(dm[i])))}" shape-rendering="crispEdges"/>`}
 // twilight boundaries (Sun at 0, -6, -12, -18 deg) and band labels
 const cross=[];for(const lev of [0,-6,-12,-18])for(let i=1;i<n;i++){const a=c.sun[i-1]-lev,b=c.sun[i]-lev;if(a*b<0||(b===0&&a!==0)){const fr=a/(a-b);cross.push([lev,X(i-1)+(X(i)-X(i-1))*fr])}}
 for(const [lev,x] of cross)s+=`<line x1="${x}" x2="${x}" y1="${T}" y2="${T+ph}" stroke="#f59e0b" stroke-opacity="${lev===0?.9:.55}" stroke-width="1" ${lev===0?'':'stroke-dasharray="3 2"'}/>`;
 const band=(hi,lo,lab)=>{for(const side of [0,1]){const xs=cross.filter(([l])=>l===hi||l===lo).map(([,x])=>x).sort((a,b)=>a-b);if(xs.length<2)continue;
   const pair=side===0?xs.slice(0,2):xs.slice(-2);if(side===1&&xs.length<4)continue;const w=pair[1]-pair[0],t=w>40?lab:(w>6?lab[0].toUpperCase():'');if(t)s+=`<text x="${(pair[0]+pair[1])/2}" y="${T-4}" text-anchor="middle" style="font-size:9px"><title>${lab} twilight</title>${t}</text>`}};
 band(0,-6,'civil');band(-6,-12,'nautical');band(-12,-18,'astronomical');
 // grid, minimum altitude
 [0,30,60,90].forEach(a=>s+=`<line x1="${L}" x2="${W-R}" y1="${Y(a)}" y2="${Y(a)}" stroke="#808080" stroke-opacity=".35"/><text x="${L-4}" y="${Y(a)+3}" text-anchor="end">${a}°</text>`);
 s+=`<line x1="${L}" x2="${W-R}" y1="${Y(c.min_alt)}" y2="${Y(c.min_alt)}" stroke="#e11d48" stroke-dasharray="5 3" stroke-width="1.2" stroke-opacity=".85"/>`;
 // curves with a halo so they read on both black and white
 const path=arr=>arr.map((a,i)=>`${i?'L':'M'}${X(i).toFixed(1)},${Y(a).toFixed(1)}`).join('');
 s+=`<path d="${path(c.moon)}" fill="none" stroke="#000" stroke-opacity=".35" stroke-width="3"/><path d="${path(c.moon)}" fill="none" stroke="#c4b5fd" stroke-width="1.4" stroke-dasharray="4 3"/>`;
 s+=`<path d="${path(c.alt)}" fill="none" stroke="#fff" stroke-opacity=".85" stroke-width="4.5"/><path d="${path(c.alt)}" fill="none" stroke="#2563eb" stroke-width="2.2"/>`;
 s+=`<rect x="${L}" y="${T}" width="${pw}" height="${ph}" fill="none" stroke="#808080" stroke-opacity=".5"/>`;
 for(let i=0;i<n;i+=Math.max(1,Math.round(n/9)))s+=`<text x="${X(i)}" y="${H-4}" text-anchor="middle">${c.t[i]}</text>`;
 s+='</svg>';
 // moonlight summary while the target is usable in darkness
 let mx=0;for(let i=0;i<n;i++)if(c.sun[i]<-18&&c.alt[i]>=c.min_alt)mx=Math.max(mx,dm[i]);
 const sw=(L,t)=>`<span style="display:inline-block;width:14px;height:10px;background:${grey(L)};border:1px solid #8888;vertical-align:-1px;margin:0 3px 0 8px"></span>${t}`;
 const ill=c.illum!=null?Math.round(100*c.illum)+'% lit':'';
 return s+`<div class="small mut">Altitude (UT): <b style="color:#2563eb">target</b>, <span style="color:#8b5cf6">Moon</span> (dashed), <span style="color:#e11d48">station minimum</span>. Background:${sw(1,'day')}${sw(.55,'civil (C)')}${sw(.3,'nautical (N)')}${sw(.1,'astronomical twilight (A)')}${sw(0,'dark')}${sw(moonL(1),'moonlit')}<br>
 Lighter grey at night = sky brightened by the Moon at the target (Krisciunas &amp; Schaefer 1991)${ill?'; Moon '+ill:''}${mx>0.05?`; worst while observable: +${mx.toFixed(1)} mag/arcsec²`:'; no significant moonlight while observable'}.</div>`}
async function openCand(cid){
 SEL=cid;document.querySelectorAll('#tbl tbody tr').forEach(t=>t.classList.toggle('sel',t.dataset.c==cid));
 $('#drawer').classList.add('open');$('#dcontent').innerHTML='<span class="spin"></span>Loading '+esc(cid)+'…';
 const my=++SEQ.cand;let d;try{d=await api('/api/cand?'+new URLSearchParams({id:cid,site:$('#station').value,date:$('#date').value}))}catch(e){if(my===SEQ.cand)$('#dcontent').textContent=e.message;return}
 if(my!==SEQ.cand)return;
 if(SEL!=cid)return;DETAIL=d;const o=d.orbit||{};
 {const ds=(d.night&&d.night.date)||$('#date').value||new Date().toISOString().slice(0,10);const [yy,mm,dd]=ds.split('-').map(Number);
  ORB={o:d.orbit,cid,status:d.status,date:ds,mjd:Date.UTC(yy,mm-1,dd)/86400000+40587+1.25}}const row=PLAN&&PLAN.rows.find(r=>r.cid==cid)||{};
 const st=$('#station').value,night=(d.night&&d.night.date)||$('#date').value;
 const stns=INIT.stations.map(s=>s.code);
 let h=`<h2>${esc(cid)} ${pill(d.status)}</h2><div class="small mut">${esc(INIT.status_help[d.status]||'')}${d.nights.length?' ('+d.nights.map(esc).join(', ')+')':''}</div>
 <div class="btnrow">${RO?`${d.priority_flag?'<span class="pill" style="background:#f5b301">★ priority target</span>':''}<span class="small mut">Assigned to:</span> ${d.assigned.length?d.assigned.map(a=>`<span class="asg">${esc(a)}</span>`).join(''):'<span class="small mut">none</span>'}`:`<button class="${d.priority_flag?'pri':'ghost'}" onclick="togglePriority('${esc(cid)}',${!d.priority_flag})">${d.priority_flag?'★ Priority target':'☆ Flag as priority'}</button>
 <span class="small mut">Assign to:</span>${stns.map(c=>`<label class="chk"><input type="checkbox" ${d.assigned.includes(c)?'checked':''} onchange="setAssign('${esc(cid)}','${esc(c)}',this.checked)">${esc(c)}</label>`).join('')}
 ${d.assigned.filter(a=>!stns.includes(a)).map(a=>`<span class="asg">${esc(a)}</span>`).join('')}`}</div><div class="small mut">${d.designation?esc(d.designation)+' · ':''}H=${f(d.H,2)} · D≈${f(d.d_low,0)}–${f(d.d_high,0)} km · ${d.n_obs} obs (${d.n_net} network)${d.evidence?' · '+esc(d.evidence):''}</div>
 <div class="kv"><div>V tonight<b>${f(row.V)}</b></div><div>Margin vs ${esc(st)}<b>${sgn(row.margin)}</b></div><div>Hours tonight<b>${f(row.hours)}</b></div>
 <div>Best (UT)<b>${row.observable?esc(row.best_ut)+' · '+f(row.maxalt,0)+'°':'–'}</b></div><div>1σ ellipse<b>${sg(row.smaj)}″ × ${sg(row.smin)}″ @${f(row.unc_pa,0)}°</b></div><div>Motion<b>${f(row.rate,2)}″/h @${f(row.rate_pa,0)}°</b></div>
 <div>Orbit rms<b>${f(o.rms,3)}″ (${o.n_used??'–'}/${o.n_total??'–'})</b></div><div>Arc<b>${f(o.arc_yr,2)} yr</b></div><div>a / e / i<b>${f(o.a,1)} / ${f(o.e,3)} / ${f(o.i,1)}°</b></div></div>
 ${chartSVG(d.chart)}
 <h4>Orbit</h4><div id="orbbox"></div>
 <div class="rw"><h4>Log an observation</h4><form class="log" onsubmit="submitLog(event)"><input type="hidden" name="cand" value="${esc(cid)}">
 <label>Night<input type="date" name="night" value="${esc(night)}"></label><label>Station<input name="station" value="${esc(st)}"></label>
 <label>Observer<input name="observer" value="${esc(LS.get('tt_observer')||'')}"></label>
 <label>Status<select name="status">${INIT.log_statuses.map(s=>`<option${s=='detected'?' selected':''}>${s}</option>`).join('')}</select></label>
 <label>Mag<input name="mag"></label><label>Limiting mag<input name="lim"></label><label class="wide">Notes<input name="notes"></label><button class="pri">Add log entry</button></form></div>`;
 h+=`<h4>Recovery log</h4>`+(d.log.length?`<table class="small"><tr><th>Night</th><th>Stn</th><th>Observer</th><th>Status</th><th>Mag</th><th>Notes</th><th></th></tr>`+d.log.map(L=>`<tr><td>${esc(L.night)}</td><td>${esc(L.station)}</td><td>${esc(L.observer||'')}</td><td>${esc(L.status)}</td><td>${f(L.mag,2)}</td><td style="white-space:normal">${esc(L.notes||'')}${L.wamo?`<div class="small" style="margin-top:2px">MPC: ${wbadge2(L.wamo)} ${esc(L.wamo.summary)} <span class="mut">(${esc((L.wamo.queried_at||'').slice(0,10))})</span></div>`:''}${L.tracklet?`<details><summary class="small">MPC tracklet · ${L.n_obs||0} position${L.n_obs==1?'':'s'}</summary><pre>${esc(L.tracklet)}</pre></details>`:''}</td><td style="white-space:nowrap"><button class="ghost rw" style="padding:1px 6px" title="edit this entry or its tracklet" onclick="openLogEdit('${esc(L.uuid)}')">edit</button> <button class="ghost rw" style="padding:1px 6px" title="delete" onclick="delLog('${esc(L.uuid)}')">✕</button></td></tr>`).join('')+'</table>':'<div class="mut small">No entries yet.</div>');
 if(d.eph)h+=`<h4>Ephemeris tonight from ${esc(st)} (J2000)</h4><div style="overflow-x:auto"><table class="small"><tr><th>UT</th><th>RA</th><th>Dec</th><th class="num">Alt</th><th class="num">V</th><th class="num">″/h</th><th class="num">PA</th><th class="num">1σ″</th>
  <th class="num" title="Sun altitude">☉ alt</th><th class="num" title="Solar elongation of the candidate">☉ elong</th><th class="num" title="Moon altitude (topocentric)">☾ alt</th><th class="num" title="Angular distance Moon–candidate">☾ dist</th><th class="num" title="Moon illuminated fraction">☾ lit</th><th title="open the predicted position in Aladin Lite (DSS2 colour)"></th></tr>`+
  d.eph.map((e,i)=>`<tr style="${e.alt<(d.chart?d.chart.min_alt:0)?'opacity:.5':''}"><td>${e.ut}</td><td>${e.ra}</td><td>${e.dec}</td><td class="num">${f(e.alt,0)}°</td><td class="num">${f(e.V)}</td><td class="num">${f(e.rate,2)}</td><td class="num">${f(e.pa,0)}</td><td class="num">${sg(e.smaj)}</td>
  <td class="num">${f(e.sun_alt,0)}°</td><td class="num">${f(e.elong,0)}°</td><td class="num">${f(e.moon_alt,0)}°</td><td class="num${e.moon_alt>0&&e.moon_sep<30?' warn':''}">${f(e.moon_sep,0)}°</td><td class="num">${e.moon_illum==null?'–':Math.round(100*e.moon_illum)+'%'}</td><td><a href="${aladinDirect(e,st)}" target="_blank" rel="noopener" onclick="return openAladin(event,${i})" title="predicted position at ${e.ut} UT in Aladin Lite">Aladin</a></td></tr>`).join('')+'</table></div>';
 if(d.net_obs.length)h+=`<h4>Network astrometry</h4><table class="small"><tr><th>obsTime</th><th>Stn</th><th>RA</th><th>Dec</th><th>mag</th><th>fit</th></tr>`+d.net_obs.map(x=>`<tr><td>${esc(x.obs_time)}</td><td>${esc(x.stn)}</td><td>${x.ra}</td><td>${x.dec}</td><td>${f(x.mag,2)}${esc(x.band||'')}</td><td>${x.fit}</td></tr>`).join('')+'</table>';
 h+=RO?`<p class="small">Download all astrometry: <a href="#" onclick="dlPSV('${esc(cid)}');return false">ADES PSV</a></p>`:`<p class="small">Download all astrometry: <a href="/obs/${encodeURIComponent(cid)}.psv" target="_blank">ADES PSV</a> · <a href="/obs/${encodeURIComponent(cid)}.mpc" target="_blank">MPC 80-col</a> · <a href="/ephem?cand=${encodeURIComponent(cid)}&site=${encodeURIComponent(st)}&days=30" target="_blank">30-day ephemeris</a></p>`;
 $('#dcontent').innerHTML=h;drawOrbit()}
async function submitLog(ev){ev.preventDefault();const b=Object.fromEntries(new FormData(ev.target));LS.set('tt_observer',b.observer||'');
 try{await api('/api/log',b);toast('Logged '+b.cand+' — '+b.status);await refresh()}catch(e){toast(e.message,true)}}
async function delLog(uuid){const L=(DETAIL&&DETAIL.log.find(x=>x.uuid==uuid))||{};const n=L.n_obs||0;
 if(!confirm(`Delete the ${L.status||''} entry of ${L.cand_id||''} for ${L.night||''} (${L.station||''})`+(n?` and the ${n} position${n==1?'':'s'} it added? The orbit will be refitted.`:'?')))return;
 try{const r=await api('/api/logdel',{uuid});toast(r.messages[0]||'Deleted');closeModal();await refresh()}catch(e){toast(e.message,true)}}
function groupsTable(groups){return `<table class="small trk"><tr><th>Stn</th><th>Night</th><th class="num">N</th><th class="num">Span</th><th class="num">Mag</th><th>Candidate</th><th class="num">Offset″</th><th class="num">σ</th><th>Warnings</th></tr>`+
 groups.map(g=>`<tr><td>${esc(g.stn)}</td><td>${esc(g.night)}</td><td class="num">${g.n}</td><td class="num">${f(g.span_min,0)} min</td><td class="num">${f(g.mag)}</td><td><b>${esc(g.cid||'')}</b></td><td class="num">${f(g.offset,1)}</td><td class="num">${f(g.offset_sigma,1)}</td><td class="warn">${g.warnings.map(esc).join('<br>')}</td></tr>`).join('')+'</table>'}
function openLogEdit(uuid){const L=DETAIL&&DETAIL.log.find(x=>x.uuid==uuid);if(!L)return;EDIT=L;
 $('#modal').innerHTML=`<h3>Edit log entry · ${esc(L.cand_id)} · ${esc(L.night)} · ${esc(L.station||'')}</h3>
 <div class="small mut">Change any field. Editing the tracklet replaces the ${L.n_obs||0} position${L.n_obs==1?'':'s'} it added and refits the orbit; emptying it removes them. Choosing another candidate moves the entry and its positions (for a misidentification). Night and station follow the tracklet.</div>
 <form class="log" id="editform" onsubmit="return false" style="margin-top:8px">
 <label>Candidate<select name="cand">${INIT.candidates.map(c=>`<option${c==L.cand_id?' selected':''}>${esc(c)}</option>`).join('')}</select></label>
 <label>Night<input type="date" name="night" value="${esc(L.night||'')}"></label><label>Station<input name="station" value="${esc(L.station||'')}"></label>
 <label>Observer<input name="observer" value="${esc(L.observer||'')}"></label>
 <label>Status<select name="status">${INIT.log_statuses.map(s=>`<option${s==L.status?' selected':''}>${s}</option>`).join('')}</select></label>
 <label>Mag<input name="mag" value="${L.mag==null?'':Number(L.mag).toFixed(2)}"></label><label>Limiting mag<input name="lim_mag" value="${L.lim_mag==null?'':L.lim_mag}"></label>
 <label class="wide">Notes<input name="notes" value="${esc(L.notes||'')}"></label>
 <label class="wide">MPC tracklet (80-column lines)<textarea name="tracklet" rows="7" style="font-family:ui-monospace,monospace;font-size:12px;width:100%">${esc(L.tracklet||'')}</textarea></label></form>
 <div style="display:flex;gap:8px;margin-top:10px;flex-wrap:wrap"><button class="ghost" style="color:#b91c1c" onclick="delLog('${esc(L.uuid)}')">Delete entry…</button><span class="spacer"></span>
 <button class="ghost" onclick="closeModal()">Close</button><button class="ghost" onclick="saveLogEdit(true)">Preview</button><button class="pri" onclick="saveLogEdit(false)">Save</button></div>
 <div id="editres" style="margin-top:10px"></div>`;$('#modalbg').classList.add('open')}
async function saveLogEdit(dry){const fd=Object.fromEntries(new FormData($('#editform')));const L=EDIT,body={uuid:L.uuid,dry_run:dry};
 const orig={cand:L.cand_id,night:L.night||'',station:L.station||'',observer:L.observer||'',status:L.status,mag:L.mag==null?'':Number(L.mag).toFixed(2),lim_mag:L.lim_mag==null?'':String(L.lim_mag),notes:L.notes||''};
 for(const k in orig){const v=(fd[k]??'').trim();if(v!==orig[k])body[k]=v}
 if((fd.tracklet||'').trim()!==(L.tracklet||'').trim())body.tracklet=fd.tracklet;
 if(Object.keys(body).length<=2){$('#editres').innerHTML='<span class="mut small">Nothing changed.</span>';return}
 $('#editres').innerHTML='<span class="spin"></span>'+(dry?'Checking…':'Saving…');
 try{const r=await api('/api/logedit',body);let h=r.groups&&r.groups.length?groupsTable(r.groups):'';
  const ch=Object.entries(r.changes||{}).map(([k,v])=>`${k}: ${v==null?'(cleared)':esc(String(v))}`);
  if(dry)h+=`<div class="small" style="margin-top:6px"><b>Would change:</b> ${ch.length?ch.join(' · '):'nothing'}</div>`+(r.warnings||[]).map(w=>`<div class="small warn">${esc(w)}</div>`).join('')+'<div class="small mut">Preview only — click Save to apply.</div>';
  else{h+=`<pre class="small">${esc(r.messages.join('\n'))}</pre>`;toast('Log entry updated');await refresh();const nl=DETAIL&&DETAIL.log.find(x=>x.uuid==L.uuid);if(nl)EDIT=nl}
  $('#editres').innerHTML=h}catch(e){$('#editres').innerHTML=`<span class="warn">Error: ${esc(e.message)}</span>`}}
function closeModal(){$('#modalbg').classList.remove('open')}
async function togglePriority(cid,flag){try{await api('/api/priority',{cand:cid,flag});toast(cid+(flag?' flagged as priority':' no longer priority'));await refresh()}catch(e){toast(e.message,true)}}
async function setAssign(cid,stn,on){try{await api('/api/assign',{cand:cid,station:stn,active:on});toast(cid+(on?' assigned to ':' unassigned from ')+stn);await refresh()}catch(e){toast(e.message,true)}}
function openTracklet(){$('#modal').innerHTML=`<h3>Log MPC tracklet</h3><div class="small mut">Paste the MPC 80-column report exactly as you sent it to the MPC (header lines such as COD/OBS/MEA are fine). Each tracklet is matched to a candidate by the designation in columns 6–12 (e.g. C504), otherwise by position against all predictions. It is stored as astrometry, logged as <b>reported</b> for that night and station, and the orbit is refitted. A candidate seen on 2 or more nights becomes <b>recovered</b>.</div>
 <textarea id="trktext" rows="11" style="width:100%;margin:8px 0;font-family:ui-monospace,monospace;font-size:12px" placeholder="COD W05&#10;OBS A. Observer&#10;     C504     C2026 12 07.04861 15 09 56.12 +04 53 21.3          22.3 G      W05"></textarea>
 <div style="display:flex;gap:10px;align-items:end;flex-wrap:wrap"><label>Observer (blank = OBS line)<input id="trkobs" value="${esc(LS.get('tt_observer')||'')}"></label>
 <label>Candidate (if not identifiable)<select id="trkcand"><option value="">auto</option>${INIT.candidates.map(c=>`<option>${esc(c)}</option>`).join('')}</select></label>
 <label class="chk"><input type="checkbox" id="trkrefit" checked>refit orbits</label><span class="spacer"></span>
 <button class="ghost" onclick="closeModal()">Close</button><button class="ghost" onclick="doTracklet(true)">Preview</button><button class="pri" onclick="doTracklet(false)">Log tracklet(s)</button></div>
 <div id="trkres" style="margin-top:10px"></div>`;$('#modalbg').classList.add('open');$('#trktext').focus()}
async function doTracklet(dry){const body={text:$('#trktext').value,observer:$('#trkobs').value,cand:$('#trkcand').value,refit:$('#trkrefit').checked,dry_run:dry};
 if(!body.text.trim()){toast('Paste the tracklet first',true);return}
 $('#trkres').innerHTML='<span class="spin"></span>'+(dry?'Identifying…':'Logging…');
 try{const r=await api('/api/tracklet',body);if(body.observer)LS.set('tt_observer',body.observer);
  let h=`<div class="small mut">${esc(r.format)} · observer: ${esc(r.observer||'(none)')}</div><table class="small trk"><tr><th>Tracklet</th><th>Stn</th><th>Night</th><th class="num">N</th><th class="num">Span</th><th class="num">Mag</th><th>Candidate</th><th>Identified by</th><th class="num">Offset″</th><th class="num">σ</th><th>Warnings</th></tr>`+
  r.groups.map(g=>`<tr><td>${esc(g.ident)}</td><td>${esc(g.stn)}</td><td>${esc(g.night)}</td><td class="num">${g.n}</td><td class="num">${f(g.span_min,0)} min</td><td class="num">${f(g.mag)}</td><td><b class="${g.cid?'okc':'warn'}">${esc(g.cid||'none')}</b></td><td>${esc(g.how||'–')}</td><td class="num">${f(g.offset,1)}</td><td class="num">${f(g.offset_sigma,1)}</td><td class="warn">${g.warnings.map(esc).join('<br>')}</td></tr>`).join('')+'</table>';
  if(r.messages.length)h+=`<pre class="small">${esc(r.messages.join('\n'))}</pre>`;
  if(dry)h+='<div class="small mut">Preview only — nothing written. Click “Log tracklet(s)” to record.</div>';
  $('#trkres').innerHTML=h;if(!dry){toast('Tracklet(s) logged');refresh()}}catch(e){$('#trkres').textContent='Error: '+e.message}}
const SF=[['code','Code',5],['name','Name',22],['lim_mag','Limit V',5],['fov_arcmin','FOV′',4],['min_alt','Min alt°',4],['sigma','σ″',4],['tz','UTC±h',4],['lat','Lat*',7],['lon','Lon* (E+)',8],['alt','Alt m*',5]];
function openStations(){
 const row=(s,isNew)=>`<tr>${SF.map(([k,l,w])=>`<td><input data-k="${k}" size="${w}" value="${esc(s[k]??'')}" ${k=='code'&&!isNew?'readonly':''} placeholder="${k=='code'?'W05':''}"></td>`).join('')}
  <td><button class="pri" onclick="saveStation(this)">${isNew?'Add':'Save'}</button> ${isNew?'':`<button class="ghost" onclick="delStation('${esc(s.code)}')">✕</button>`}</td></tr>`;
 $('#modal').innerHTML=`<h3>Stations</h3><div class="small mut" style="margin-bottom:8px">Coordinates come from the MPC list (run <code>obscodes</code> once). *Fill Lat/Lon/Alt only for a site without an MPC code or to override it. Limit V, field of view and minimum altitude drive the planner; σ is the astrometric uncertainty given to that station's imported measurements.</div>
 <div style="overflow-x:auto"><table><tr>${SF.map(([k,l])=>`<th>${l}</th>`).join('')}<th></th></tr>${INIT.stations.map(s=>row(s,false)).join('')}${row({},true)}</table></div>
 <div style="text-align:right;margin-top:10px"><button class="ghost" onclick="closeModal()">Close</button></div>`;$('#modalbg').classList.add('open')}
async function saveStation(btn){const b={};btn.closest('tr').querySelectorAll('input').forEach(i=>b[i.dataset.k]=i.value.trim());
 try{const r=await api('/api/station',b);toast('Saved '+r.code+(r.site?' — '+r.site:''));INIT=await api('/api/init');fillStations();if(!$('#station').value||$('#station').value==r.code)$('#station').value=r.code;openStations();loadPlan()}catch(e){toast(e.message,true)}}
async function delStation(code){if(!confirm('Remove station '+code+'? (log entries are kept)'))return;await api('/api/stationdel',{code});INIT=await api('/api/init');fillStations();openStations();loadPlan()}
function openImport(){$('#modal').innerHTML=`<h3>Import astrometry</h3><div class="small mut">Paste ADES PSV, ADES XML or MPC 80-column lines. Lines are matched to candidates by trkSub/designation (e.g. C504 in columns 6–12); otherwise pick the candidate.</div>
 <textarea id="imptext" rows="10" style="width:100%;margin:8px 0;font-family:ui-monospace,monospace;font-size:12px"></textarea>
 <div style="display:flex;gap:10px;align-items:end;flex-wrap:wrap"><label>Candidate<select id="impcand"><option value="">auto (from the lines)</option>${INIT.candidates.map(c=>`<option>${esc(c)}</option>`).join('')}</select></label>
 <label>Source label<input id="impsrc" value="${esc($('#station').value||'network')}"></label><label style="flex-direction:row;gap:5px;align-items:center"><input type="checkbox" id="imprefit" checked>refit orbits</label>
 <span class="spacer"></span><button class="ghost" onclick="closeModal()">Close</button><button class="pri" onclick="doImport()">Import</button></div><pre id="impres" class="small"></pre>`;$('#modalbg').classList.add('open')}
async function doImport(){$('#impres').textContent='Importing…';try{const r=await api('/api/import',{text:$('#imptext').value,cand:$('#impcand').value,source:$('#impsrc').value,refit:$('#imprefit').checked});
 $('#impres').textContent=r.messages.join('\n');toast('Imported '+r.added+' observation(s)');refresh()}catch(e){$('#impres').textContent='Error: '+e.message}}
init().catch(e=>{$('#summary').textContent='Error: '+e.message});
</script></body></html>"""


def serve(db, host="127.0.0.1", port=8765, open_browser=False, window_days=30):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    cache = {}
    compute_lock = threading.Lock()

    def ver_orbits():
        r = db.q("SELECT (SELECT max(fitted_at) FROM orbits),(SELECT count(*) FROM orbits),"
                 "(SELECT group_concat(code||'/'||coalesce(lim_mag,'')||'/'||coalesce(min_alt,'')||'/'||coalesce(fov_arcmin,'')"
                 "||'/'||coalesce(lat,'')||'/'||coalesce(lon,'')||'/'||coalesce(tz,''),';') FROM stations)")[0]
        return "|".join(map(str, tuple(r)))

    def version():
        r = db.q("SELECT (SELECT max(updated_at) FROM log),(SELECT count(*) FROM log),(SELECT count(*) FROM observations),"
                 "(SELECT max(updated_at) FROM assignments),(SELECT max(priority_updated_at) FROM candidates)")[0]
        return ver_orbits() + "|" + "|".join(map(str, tuple(r)))

    def get_plan(code, date_arg, lim=None, ma=None):
        site = db.site(code)
        if site is None or site.geocentric:
            raise ValueError(f"unknown station {code}")
        date = resolve_night(site, date_arg)
        key = ("plan", code, date, lim, ma, version())
        with compute_lock:
            if key not in cache:
                if len(cache) > 60:
                    cache.clear()
                status = candidate_status(db)
                rows, meta = plan_night(db, site, date, lim_mag=lim, min_alt=ma, status=status)
                skey = ("season", code, date, ma, window_days, ver_orbits())
                if skey not in cache:
                    cache[skey] = season_visibility(db, site, date, window_days, ma)
                promising_list([(site, rows, meta)], {code: cache[skey]})
                cache[key] = (site, rows, meta)
            return cache[key]

    def report_html(params):
        codes = [c.strip().upper() for c in (params.get("site") or "").split(",") if c.strip()] or \
            [r[0] for r in db.q("SELECT code FROM stations ORDER BY code")]
        plans, seasons = [], {}
        for code in codes:
            try:
                site, rows, meta = get_plan(code, params.get("date"))
            except ValueError:
                continue
            plans.append((site, rows, meta))
            seasons[code] = cache.get(("season", code, resolve_night(site, params.get("date")), None, window_days, ver_orbits()))
        prom = promising_list(plans, {k: v for k, v in seasons.items() if v})
        return build_report(db, plans, promising=prom)

    class H(BaseHTTPRequestHandler):
        def _send(self, body, ctype="text/html; charset=utf-8", code=200):
            b = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def _json(self, obj, code=200):
            self._send(json.dumps(_clean(obj)), "application/json", code)

        def log_message(self, fmt_, *args):
            if os.environ.get("TNOTRACK_VERBOSE"):
                sys.stderr.write("[gui] " + (fmt_ % args) + "\n")

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            p = {k: v[-1] for k, v in urllib.parse.parse_qs(u.query).items()}
            try:
                if u.path in ("/", "/index.html"):
                    return self._send(GUI_HTML)
                if u.path == "/favicon.ico":
                    self.send_response(204)
                    self.end_headers()
                    return
                if u.path == "/report.html":
                    codes = [c.strip().upper() for c in (p.get("site") or "").split(",") if c.strip()] or \
                        [r[0] for r in db.q("SELECT code FROM stations ORDER BY code")]
                    filt = {k: (_f(p[k]) if k != "smax" else parse_angle_arcsec(p[k])) for k in ("vmax", "hmin", "smax") if k in p}
                    return self._send(build_static_app(db, codes, p.get("date"), int(p.get("nights", 1)), window_days, filters=filt,
                                                       plan_fn=lambda c, D: get_plan(c, D), progress=None))
                if u.path == "/classic-report.html":
                    return self._send(report_html(p))
                if u.path == "/classic":
                    codes = [r[0] for r in db.q("SELECT code FROM stations ORDER BY code")]
                    plans = [get_plan(c, p.get("date")) for c in codes if db.site(c)]
                    return self._send(build_report(db, plans, interactive=True))
                if u.path == "/api/init":
                    return self._json(init_payload(db, window_days))
                if u.path == "/api/plan":
                    site, rows, meta = get_plan(p.get("site", ""), p.get("date"), _f(p.get("lim")), _f(p.get("minalt")))
                    return self._json(plan_payload(site, rows, meta, window_days))
                if u.path == "/api/promising":
                    plans = []
                    for r in db.q("SELECT code FROM stations ORDER BY code"):
                        try:
                            plans.append(get_plan(r[0], p.get("date")))
                        except ValueError:
                            pass
                    date = plans[0][2]["date"] if plans else ""
                    return self._json(promising_payload(promising_list(plans, {}), candidate_status(db), date, window_days))
                if u.path == "/api/skymap":
                    site, rows, meta = get_plan(p.get("site", ""), p.get("date"))
                    return self._json(dict(svg=sky_payload(site, rows, meta, candidate_status(db))))
                if u.path == "/api/wamo":
                    return self._json(wamo_payload(db))
                if u.path == "/api/progress":
                    return self._json(progress_api(db))
                if u.path == "/api/cand":
                    cid = db.resolve_id(p.get("id", ""))
                    if not cid:
                        return self._json(dict(error="unknown candidate"), 404)
                    return self._json(cand_detail(db, cid, p.get("site"), p.get("date")))
                if u.path == "/log.json":
                    return self._send(json.dumps(coordination_export(db), indent=1), "application/json")
                m = re.fullmatch(r"/obs/([^/]+)\.(psv|mpc)", u.path)
                if m:
                    cid = db.resolve_id(urllib.parse.unquote(m.group(1)))
                    if not cid:
                        return self._send("unknown candidate", "text/plain", 404)
                    rows = db.observations(cid)
                    return self._send(export_psv(rows, cid) if m.group(2) == "psv" else export_mpc80(rows, cid), "text/plain; charset=utf-8")
                if u.path == "/ephem":
                    cid = db.resolve_id(p.get("cand", ""))
                    orb = db.orbit(cid) if cid else None
                    if orb is None:
                        return self._send("no orbit for that candidate", "text/plain", 404)
                    site = db.site(p.get("site") or "500") or Site("500", "Geocentric", 0, 0, 0)
                    start = iso_to_mjd(p["start"]) if p.get("start") else math.floor(now_mjd())
                    buf = io.StringIO()
                    write_ephem(buf, cid, orb, site, np.arange(start, start + float(p.get("days", 30)) + 1e-9, float(p.get("step", 1))))
                    return self._send(buf.getvalue(), "text/plain; charset=utf-8")
                return self._send("not found", "text/plain", 404)
            except Exception as ex:
                if u.path.startswith("/api/"):
                    return self._json(dict(error=str(ex)), 500)
                return self._send(f"error: {_e(ex)}", "text/plain", 500)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(n).decode("utf-8")
            if "json" in (self.headers.get("Content-Type") or ""):
                data = json.loads(raw or "{}")
            else:
                data = {k: v[-1] for k, v in urllib.parse.parse_qs(raw, keep_blank_values=True).items()}
            try:
                if self.path in ("/api/log", "/log"):
                    cid = db.resolve_id(data.get("cand", ""))
                    if not cid:
                        raise ValueError("unknown candidate")
                    if not (data.get("station") or "").strip():
                        raise ValueError("station is required")
                    db.log_add(cid, data.get("night") or dt.date.today().isoformat(), data.get("station"),
                               (data.get("observer") or "").strip() or None, data.get("status", "attempted"),
                               _f(data.get("mag")), _f(data.get("lim")), (data.get("notes") or "").strip() or None)
                    if self.path == "/log":
                        self.send_response(303)
                        self.send_header("Location", f"/classic#cand-{cid}")
                        self.end_headers()
                        return
                    return self._json(dict(ok=True))
                if self.path in ("/api/logdel", "/logdel"):
                    with compute_lock:
                        r = delete_log_entry(db, data.get("uuid", ""), keep_obs=bool(data.get("keep_obs")))
                    return self._json(dict(ok=True, messages=r["messages"]))
                if self.path == "/api/logedit":
                    fields = {k: data[k] for k in ("night", "station", "observer", "status", "mag", "lim_mag", "notes", "cand") if k in data}
                    with compute_lock:
                        r = edit_log_entry(db, data.get("uuid", ""), fields, data.get("tracklet") if "tracklet" in data else None,
                                           dry_run=bool(data.get("dry_run")))
                    r.pop("entry", None)
                    if "tracklet" in r.get("changes", {}):
                        r["changes"]["tracklet"] = "(replaced)" if r["changes"]["tracklet"] else "(removed)"
                    return self._json(r)
                if self.path in ("/api/import", "/import"):
                    cand = db.resolve_id(data["cand"]) if data.get("cand") else None
                    res = import_astrometry(db, data.get("text", ""), cand, data.get("source") or "network")
                    msgs = [f"{res['format']}: parsed {res['parsed']}, added {res['added']}, duplicates {res['duplicates']}, "
                            f"unmatched {res['unmatched']}"]
                    if data.get("refit") not in (None, False, "", "0"):
                        for cid in res["candidates"]:
                            r, info = fit_candidate(db, cid)
                            msgs.append(f"refit {cid}: " + (f"rms {r.rms:.3f}\" from {r.n_used}/{r.n_total} obs" if r else info)
                                        + (f" ({len(r.rejected)} rejected)" if r and r.rejected else ""))
                    return self._json(dict(ok=True, added=res["added"], messages=msgs))
                if self.path == "/api/station":
                    code = (data.pop("code", "") or "").upper()
                    site = save_station(db, code, **{k: data.get(k) for k in ("name", "lat", "lon", "alt", "lim_mag",
                                                                               "fov_arcmin", "min_alt", "sigma", "tz", "notes") if k in data})
                    return self._json(dict(ok=True, code=code, site=str(site) if site else
                                           "not in the MPC list: run `obscodes` or give Lat/Lon/Alt"))
                if self.path == "/api/tracklet":
                    cand = db.resolve_id(data["cand"]) if data.get("cand") else None
                    with compute_lock:
                        r = log_tracklets(db, data.get("text", ""), data.get("observer"), cand, None,
                                          refit=bool(data.get("refit", True)), dry_run=bool(data.get("dry_run")))
                    return self._json(r)
                if self.path == "/api/wamo/check":
                    cids = [db.resolve_id(c) for c in (data.get("cands") or [])] or None
                    r = wamo_check(db, [c for c in cids if c] if cids else None, include_published=bool(data.get("all")))
                    return self._json(r, 502 if r.get("error") else 200)
                if self.path == "/api/setdesig":
                    cid = db.resolve_id(data.get("cand", ""))
                    if not cid:
                        raise ValueError("unknown candidate")
                    db.x("UPDATE candidates SET designation=? WHERE id=?", ((data.get("designation") or "").strip() or None, cid))
                    db.commit()
                    return self._json(dict(ok=True))
                if self.path == "/api/priority":
                    cid = db.resolve_id(data.get("cand", ""))
                    if not cid:
                        raise ValueError("unknown candidate")
                    db.set_priority(cid, bool(data.get("flag")))
                    return self._json(dict(ok=True))
                if self.path == "/api/assign":
                    cid = db.resolve_id(data.get("cand", ""))
                    if not cid or not (data.get("station") or "").strip():
                        raise ValueError("candidate and station required")
                    db.assign(cid, data["station"], bool(data.get("active", True)))
                    return self._json(dict(ok=True))
                if self.path == "/api/stationdel":
                    db.x("DELETE FROM stations WHERE code=?", ((data.get("code") or "").upper(),))
                    db.commit()
                    db.clear_site_cache()
                    return self._json(dict(ok=True))
                return self._json(dict(error="not found"), 404)
            except Exception as ex:
                return self._json(dict(error=str(ex)), 400)

    srv = None
    for p_try in range(port, port + 20):
        try:
            srv = ThreadingHTTPServer((host, p_try), H)
            port = p_try
            break
        except OSError:
            continue
    if srv is None:
        raise SystemExit(f"no free port between {port} and {port + 19}")
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}/"
    print(f"tnotrack interface on {url}  (Ctrl-C to stop)")
    if host == "0.0.0.0":
        print("  listening on all network interfaces: collaborators can use http://<this-computer's-address>:%d/" % port)
    if open_browser:
        import webbrowser
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("stopped")


# ----------------------------------------------------------------------------
# Command implementations
# ----------------------------------------------------------------------------
def write_ephem(out, cid, orb, site, mjds):
    e = ephemeris(orb, site, mjds)
    tz = site.tz_hours
    out.write(f"# {cid} ephemeris for {site.code} {site.name} (times UT; J2000 astrometric; 1σ ellipse)\n")
    out.write(f"# orbit: {orb['n_used']}/{orb['n_total']} obs, rms {orb['rms']:.3f}\", arc {orb['arc_days'] / 365.25:.2f} yr, "
              f"fitted {orb['fitted_at']} ({ephemeris_backend()})\n")
    alt = np.array([site.altitude([e["ra"][k]], [e["dec"][k]], [mjds[k]])[0, 0] for k in range(len(mjds))]) \
        if not site.geocentric else np.full(len(mjds), np.nan)
    sm = sun_moon(site, mjds, e["ra"], e["dec"])
    rows = []
    for k in range(len(mjds)):
        rows.append([mjd_to_iso(mjds[k], 0, " ", False)[:16], ra_hms(e["ra"][k], 2), dec_dms(e["dec"][k], 1),
                     fmt(e["V"][k], "{:.1f}"), f"{e['delta'][k]:.3f}", f"{e['r'][k]:.3f}",
                     fmt(alt[k], "{:.0f}"), f"{e['rate'][k]:.2f}", f"{e['rate_pa'][k]:.0f}",
                     fmt(e["smaj"][k], "{:.2f}"), fmt(e["smin"][k], "{:.2f}"), fmt(e["unc_pa"][k], "{:.0f}"),
                     fmt(float(sm["sun_alt"][k]), "{:.0f}"), f"{e['elong'][k]:.0f}", fmt(float(sm["moon_alt"][k]), "{:.0f}"),
                     f"{sm['moon_sep'][k]:.0f}", f"{100 * sm['moon_illum'][k]:.0f}"])
    out.write("# Alt: candidate altitude; SunAlt/MoonAlt: altitudes (topocentric Moon); SunEl: solar elongation; "
              "MoonDist: Moon-candidate distance (deg); Moon%: illuminated fraction\n")
    print_table(["UTC", "RA", "Dec", "V", "Delta", "r", "Alt", "\"/h", "PA", "1σmaj\"", "1σmin\"", "PAunc",
                 "SunAlt", "SunEl", "MoonAlt", "MoonDist", "Moon%"], rows, out)


def open_db(args):
    path = args.db or os.environ.get("TNOTRACK_DB") or str(Path(args.data_dir) / "tnotrack.db")
    return DB(path)


def cmd_sync(args):
    db = open_db(args)
    res = sync_dataset(db, args.source, refresh=args.refresh)
    print(f"Synced {res['candidates']} candidates; {res['observations']} dataset observations "
          f"({res['new_observations']} new). Next: `fit --all`.")
    if not db.q("SELECT 1 FROM obscodes LIMIT 1"):
        print("Tip: run `obscodes` once to download exact MPC observatory coordinates.")


def cmd_obscodes(args):
    db = open_db(args)
    if args.file:
        text = Path(args.file).read_text(errors="replace")
    else:
        text = http_get(MPC_OBSCODES_URL).decode("utf-8", "replace")
    codes = parse_obscodes(text)
    if len(codes) < 100:
        raise SystemExit(f"only {len(codes)} codes parsed - is this the MPC ObsCodes list?")
    db.x("DELETE FROM obscodes")
    db.con.executemany("INSERT INTO obscodes(code,lon,rho_cos,rho_sin,name) VALUES(?,?,?,?,?)", codes)
    db.commit()
    print(f"Stored {len(codes)} observatory codes.")
    for c in ("W05", "W84"):
        s = db.site(c)
        if s:
            print(f"  {s}")


def cmd_station(args):
    db = open_db(args)
    if args.action == "list":
        rows = db.q("SELECT * FROM stations ORDER BY code")
        if not rows:
            print("No stations configured. Example: station add W05 --lim-mag 22.5 --fov 25 --min-alt 25")
        out = []
        for r in rows:
            s = db.site(r["code"])
            out.append([r["code"], r["name"] or (s.name if s else "?"), fmt(s.lat if s else None, "{:.3f}"),
                        fmt(s.lon_signed if s else None, "{:.3f}"), fmt(r["lim_mag"]), fmt(r["fov_arcmin"], "{:.0f}"),
                        fmt(r["min_alt"], "{:.0f}"), fmt(r["sigma"], "{:.2f}"), fmt(s.tz_hours if s else r["tz"], "{:+g}"),
                        r["notes"] or ""])
        if out:
            print_table(["Code", "Name", "Lat", "Lon", "LimV", "FOV'", "MinAlt", "σ\"", "TZ", "Notes"], out)
        return
    code = args.code.upper()
    if args.action == "rm":
        db.x("DELETE FROM stations WHERE code=?", (code,))
        db.commit()
        print(f"Removed {code}")
        return
    cur = db.station_cfg(code)
    vals = dict(name=args.name, lat=args.lat, lon=args.lon, alt=args.alt, lim_mag=args.lim_mag, fov_arcmin=args.fov,
                min_alt=args.min_alt, sigma=args.sigma, tz=args.tz, notes=args.notes)
    merged = {k: (v if v is not None else cur.get(k)) for k, v in vals.items()}
    db.x("INSERT OR REPLACE INTO stations(code," + ",".join(merged) + ") VALUES (?" + ",?" * len(merged) + ")",
         [code] + list(merged.values()))
    db.commit()
    db.clear_site_cache()
    s = db.site(code)
    if s is None:
        print(f"Warning: {code} is not in the MPC list (run `obscodes`) - give --lat/--lon/--alt.")
    else:
        print(f"Saved {code}: {s}")


def cmd_fit(args):
    db = open_db(args)
    ids = db.candidate_ids() if args.all or not args.ids else [db.resolve_id(i) or i for i in args.ids]
    if args.missing:
        have = {o["cand_id"] for o in db.orbits()}
        ids = [i for i in ids if i not in have]
    print(f"Fitting {len(ids)} orbit(s) with {ephemeris_backend()}")
    rows = []
    t0 = time.time()
    for k, cid in enumerate(ids, 1):
        res, info = fit_candidate(db, cid, reject=not args.no_reject)
        if res is None:
            rows.append([cid, "-", "-", "-", "-", "-", "-", info])
        else:
            el = state_to_elements(res.x)
            rows.append([cid, f"{res.n_used}/{res.n_total}", f"{res.rms:.3f}", f"{res.chi2r:.2f}",
                         fmt(el["a"], "{:.2f}"), f"{el['e']:.3f}", f"{el['i']:.2f}", info])
        if not args.quiet and k % 10 == 0:
            print(f"  {k}/{len(ids)} ({time.time() - t0:.0f}s)", file=sys.stderr)
    print_table(["ID", "used/N", "rms\"", "chi2r", "a", "e", "i", "start / note"], rows)


def cmd_ephem(args):
    db = open_db(args)
    site = db.site(args.site)
    if site is None:
        raise SystemExit(f"unknown site {args.site}: run `obscodes` or `station add {args.site} --lat .. --lon ..`")
    start = math.floor(now_mjd()) if args.start in (None, "now", "today") else iso_to_mjd(args.start)
    if args.start == "now":
        start = now_mjd()
    step = parse_step(args.step)
    mjds = np.arange(start, start + args.days + 1e-9, step)
    ids = db.candidate_ids() if args.ids == ["all"] else [db.resolve_id(i) or i for i in args.ids]
    out = open(args.out, "w") if args.out else sys.stdout
    for cid in ids:
        orb = db.orbit(cid)
        if orb is None:
            print(f"# {cid}: no orbit (run fit)", file=out)
            continue
        write_ephem(out, cid, orb, site, mjds)
        out.write("\n")
    if args.out:
        out.close()
        print(f"Wrote {args.out}")


def parse_step(s):
    m = re.fullmatch(r"\s*([\d.]+)\s*([dhm]?)\s*", s or "1d")
    if not m:
        raise SystemExit("step like 1d, 6h, 30m")
    v = float(m.group(1))
    return v / {"d": 1, "": 1, "h": 24, "m": 1440}[m.group(2)]


def cmd_plan(args):
    db = open_db(args)
    codes = [c.strip().upper() for c in args.site.split(",")]
    plans = []
    status = candidate_status(db)
    if not db.orbits():
        raise SystemExit("No orbits yet: run `sync` then `fit --all`.")
    for code in codes:
        site = db.site(code)
        if site is None or site.geocentric:
            raise SystemExit(f"unknown site {code}: run `obscodes` or `station add {code} --lat .. --lon ..`")
        date = resolve_night(site, args.date)
        rows, meta = plan_night(db, site, date, args.lim_mag, args.min_alt, args.fov, args.sun, status)
        plans.append((site, rows, meta))
        print(night_summary(meta))
        tz = site.tz_hours
        show = [r for r in rows if not r.get("error") and (args.all or (r["observable"] and not r["faint"]))
                and (not args.mine or code in r.get("assigned", [])) and (not args.priority_only or r.get("priority"))][: args.top]
        out = []
        for k, r in enumerate(show, 1):
            out.append([k, r["cid"], f"{r['score']:.0f}", fmt(r["V"], "{:.1f}"), hm(r['tbest']),
                        fmt(r["maxalt"], "{:.0f}"), fmt(r["hours"], "{:.1f}"), ra_hms(r["ra"], 1), dec_dms(r["dec"], 0),
                        f"{r['rate']:.2f}@{r['rate_pa']:.0f}", fsig(r["smaj"]), f"{r['moon_sep']:.0f}",
                        r["status"], ", ".join(r["tags"])])
        if out:
            print_table(["#", "ID", "Score", "V", "Best UT", "Alt", "Hrs", "RA", "Dec", "\"/h@PA", "1σ\"", "Moon", "Status", "Notes"], out)
        else:
            print("  (nothing passes the limits; try --all, a fainter --lim-mag or lower --min-alt)")
        n_faint = sum(1 for r in rows if r.get("observable") and r.get("faint"))
        print(f"  ({n_faint} more observable but fainter than V={meta['lim']:.1f})\n")
        if args.export_obs:
            d = Path(args.export_obs)
            d.mkdir(parents=True, exist_ok=True)
            for r in show:
                obs = db.observations(r["cid"])
                (d / f"{r['cid']}.psv").write_text(export_psv(obs, r["cid"]))
                (d / f"{r['cid']}.mpc").write_text(export_mpc80(obs, r["cid"]))
            print(f"  astrometry of the {len(show)} listed candidates written to {d}/")
        if args.csv:
            with open(args.csv if len(codes) == 1 else f"{Path(args.csv).stem}_{code}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["rank", "id", "score", "V", "best_utc", "max_alt", "hours", "ra_deg", "dec_deg", "rate_arcsec_h",
                            "rate_pa", "sig1_maj", "sig1_min", "sig_pa", "moon_sep", "status", "notes"])
                for k, r in enumerate(show, 1):
                    w.writerow([k, r["cid"], f"{r['score']:.1f}", fmt(r["V"], "{:.2f}", ""), mjd_to_iso(r["tbest"], 0),
                                fmt(r["maxalt"], "{:.1f}", ""), f"{r['hours']:.2f}", f"{r['ra']:.6f}", f"{r['dec']:.6f}",
                                f"{r['rate']:.3f}", f"{r['rate_pa']:.1f}", fmt(r["smaj"], "{:.2f}", ""),
                                fmt(r["smin"], "{:.2f}", ""), fmt(r["unc_pa"], "{:.0f}", ""), f"{r['moon_sep']:.0f}",
                                r["status"], "; ".join(r["tags"])])
    if args.html:
        seasons = {site.code: season_visibility(db, site, dt.date.fromisoformat(meta["date"]), 30, args.min_alt, args.sun)
                   for site, rows, meta in plans}
        prom = promising_list(plans, seasons)
        Path(args.html).write_text(build_report(db, plans, show_all=args.all, promising=prom), encoding="utf-8")
        print(f"Wrote {args.html}")


def cmd_obs(args):
    db = open_db(args)
    for i in args.ids:
        cid = db.resolve_id(i)
        if not cid:
            print(f"unknown candidate {i}", file=sys.stderr)
            continue
        rows = db.observations(cid)
        if args.format == "psv":
            sys.stdout.write(export_psv(rows, cid))
        elif args.format == "mpc":
            sys.stdout.write(export_mpc80(rows, cid))
        else:
            orb = db.orbit(cid)
            rej = set(orb["rejected"]) if orb else set()
            print(f"{cid}: {len(rows)} observations")
            print_table(["oid", "obsTime", "stn", "RA", "Dec", "mag", "source", "fit"],
                        [[r["oid"], r["obs_time"], r["stn"], ra_hms(r["ra"], 3), dec_dms(r["dec"], 2),
                          fmt(r["mag"], "{:.2f}") + (r["band"] or ""), r["source"],
                          "excluded" if r["excluded"] else ("rejected" if r["oid"] in rej else "")] for r in rows])


def cmd_exclude(args):
    db = open_db(args)
    for oid in args.oids:
        db.x("UPDATE observations SET excluded=? WHERE oid=?", (0 if args.undo else 1, oid))
    db.commit()
    print(("Re-included" if args.undo else "Excluded") + f" {len(args.oids)} observation(s); refit to apply.")


def cmd_import(args):
    db = open_db(args)
    cand = db.resolve_id(args.cand) if args.cand else None
    if args.cand and not cand:
        raise SystemExit(f"unknown candidate {args.cand}")
    total = set()
    for fn in args.files:
        res = import_astrometry(db, Path(fn).read_text(errors="replace"), cand, args.source)
        print(f"{fn}: {res['format']}, parsed {res['parsed']}, added {res['added']}, duplicates {res['duplicates']}, "
              f"unmatched {res['unmatched']} -> {', '.join(res['candidates']) or 'none'}")
        total |= set(res["candidates"])
    if total and not args.no_fit:
        for cid in sorted(total):
            r, info = fit_candidate(db, cid)
            print(f"  refit {cid}: " + (f"rms {r.rms:.3f}\" from {r.n_used}/{r.n_total} obs" if r else info))


def cmd_log(args):
    db = open_db(args)
    a = args.action
    if a == "add":
        for i in args.ids:
            cid = db.resolve_id(i)
            if not cid:
                raise SystemExit(f"unknown candidate {i}")
            night = args.night
            if not night:
                site = db.site(args.site) if args.site else None
                night = resolve_night(site, None).isoformat() if site else dt.date.today().isoformat()
            uid = db.log_add(cid, night, args.site, args.observer, args.status, args.mag, args.lim_mag, args.notes)
            print(f"logged {cid} {args.status} {night} {args.site or ''} ({uid[:8]})")
    elif a == "list":
        cid = db.resolve_id(args.cand) if args.cand else None
        rows = db.log_entries(cid, args.site)
        print_table(["id", "cand", "night", "stn", "observer", "status", "mag", "lim", "notes"],
                    [[r["uuid"][:8], r["cand_id"], r["night"], r["station"], r["observer"] or "", r["status"],
                      fmt(r["mag"], "{:.2f}"), fmt(r["lim_mag"], "{:.1f}"), r["notes"] or ""] for r in rows])
    elif a == "show":
        L = db.log_get(args.uuid)
        for k in ("uuid", "cand_id", "night", "station", "observer", "status", "mag", "lim_mag", "notes", "created_at", "updated_at"):
            print(f"{k:11s} {L[k] if L[k] is not None else ''}")
        obs = db.linked_obs(L["uuid"])
        print(f"positions  {len(obs)} linked to this entry")
        if L.get("tracklet"):
            print("tracklet:\n" + L["tracklet"])
    elif a == "edit":
        tr = None
        if args.tracklet:
            tr = sys.stdin.read() if args.tracklet == "-" else Path(args.tracklet).read_text(errors="replace")
        elif args.remove_tracklet:
            tr = ""
        fields = dict(status=args.status, night=args.night, station=args.site, observer=args.observer,
                      mag=args.mag, lim_mag=args.lim_mag, notes=args.notes, cand=args.cand)
        r = edit_log_entry(db, args.uuid, fields, tr, refit=not args.no_fit, dry_run=args.dry_run)
        if r["groups"]:
            print_table(["Tracklet", "Stn", "Night", "N", "Span min", "Mag", "Candidate", "Offset\"", "σ", "Warnings"],
                        [[g["ident"], g["stn"], g["night"], g["n"], f"{g['span_min']:.0f}", fmt(g["mag"], "{:.1f}"), g["cid"],
                          fmt(g["offset"], "{:.1f}"), fmt(g["offset_sigma"], "{:.1f}"), "; ".join(g["warnings"])] for g in r["groups"]])
        if args.dry_run:
            print("would change: " + (", ".join(f"{k}={'(cleared)' if v is None else (v if k != 'tracklet' else '...')}"
                                                for k, v in r["changes"].items()) or "nothing"))
            for w in r["warnings"]:
                print("note: " + w)
            print("(dry run: nothing written)")
        for m in r["messages"]:
            print(m)
    elif a == "rm":
        for m in delete_log_entry(db, args.uuid, keep_obs=args.keep_obs, refit=not args.no_fit)["messages"]:
            print(m)
    elif a == "export":
        Path(args.file).write_text(json.dumps(coordination_export(db), indent=1))
        print(f"wrote {args.file} (log, priority flags, assignments)")
    elif a == "import":
        r = coordination_import(db, json.loads(Path(args.file).read_text()))
        print(f"merged {args.file}: log {r['new']} new / {r['updated']} updated, "
              f"{r['priorities']} priority flags, {r['assignments']} assignments updated")


def coordination_export(db):
    return dict(format="tnotrack-coordination-1", exported=utc_iso_now(), log=db.log_entries(include_deleted=True),
                priorities=[dict(cid=r["id"], flag=bool(r["priority"]), updated_at=r["priority_updated_at"])
                            for r in db.q("SELECT id, priority, priority_updated_at FROM candidates WHERE priority_updated_at IS NOT NULL")],
                assignments=[dict(r) for r in db.q("SELECT * FROM assignments")])


def coordination_import(db, data):
    """Merge a collaborator's export; for every item the most recent edit wins."""
    entries = data if isinstance(data, list) else data.get("log", [])
    cols = ["uuid", "cand_id", "night", "station", "observer", "status", "mag", "lim_mag", "notes", "created_at",
            "updated_at", "tracklet", "deleted"]
    res = dict(new=0, updated=0, priorities=0, assignments=0, refit=[])
    touched = set()
    for L in entries:
        cur = db.q("SELECT updated_at FROM log WHERE uuid=?", (L["uuid"],))
        if not cur:
            res["new"] += 1
        elif (L.get("updated_at") or "") > (cur[0][0] or ""):
            res["updated"] += 1
        else:
            continue
        db.x("INSERT OR REPLACE INTO log(" + ",".join(cols) + ") VALUES (" + ",".join("?" * len(cols)) + ")",
             [L.get(c) if c != "deleted" else int(L.get("deleted") or 0) for c in cols])
        had = db.q("SELECT 1 FROM observations WHERE log_uuid=? LIMIT 1", (L["uuid"],))
        if had or (L.get("tracklet") or "").strip():      # keep the positions in step with the merged entry
            cids, _ = sync_entry_obs(db, dict(L, deleted=int(L.get("deleted") or 0)))
            touched |= cids
    for cid in sorted(touched):
        fit_candidate(db, cid)
        res["refit"].append(cid)
    if isinstance(data, dict):
        for P in data.get("priorities", []):
            cur = db.q("SELECT priority_updated_at FROM candidates WHERE id=?", (P["cid"],))
            if cur and (P.get("updated_at") or "") > (cur[0][0] or ""):
                db.set_priority(P["cid"], P["flag"], P["updated_at"])
                res["priorities"] += 1
        for A in data.get("assignments", []):
            cur = db.q("SELECT updated_at FROM assignments WHERE cand_id=? AND station=?", (A["cand_id"], A["station"]))
            if not cur or (A.get("updated_at") or "") > (cur[0][0] or ""):
                db.assign(A["cand_id"], A["station"], bool(A.get("active", 1)), A.get("note"), A.get("updated_at"))
                res["assignments"] += 1
    db.commit()
    return res


def cmd_cand(args):
    db = open_db(args)
    if args.action == "list":
        st = candidate_status(db)
        orbits = {o["cand_id"]: o for o in db.orbits()}
        rows = []
        for cid in db.candidate_ids():
            c = db.candidate(cid)
            s = st[cid]
            if args.status and s["status"] != args.status:
                continue
            o = orbits.get(cid)
            if args.priority and not s["priority"]:
                continue
            if args.site and args.site.upper() not in s["assigned"]:
                continue
            rows.append([cid, "★" if s["priority"] else "", ", ".join(s["assigned"]), fmt(c["H"], "{:.2f}"),
                         fmt(o["arc_days"] / 365.25 if o else c["arc_years"], "{:.2f}"),
                         o["n_total"] if o else "-", fmt(o["rms"] if o else None, "{:.2f}"), s["status"],
                         len(s["nights"]), ", ".join(sorted(s["stations"])), c["designation"] or ""])
        print_table(["ID", "★", "Assigned", "H", "Arc yr", "Nobs", "rms\"", "Status", "Nights", "Observed by", "Designation"], rows)
    elif args.action == "show":
        cid = db.resolve_id(args.id)
        if not cid:
            raise SystemExit("unknown candidate")
        c = db.candidate(cid)
        print(json.dumps({k: v for k, v in c.items() if v is not None}, indent=1))
        o = db.orbit(cid)
        if o:
            el = state_to_elements(o["x"])
            print(f"orbit: rms {o['rms']:.3f}\" {o['n_used']}/{o['n_total']} obs, arc {o['arc_days']:.0f} d, start: {o['guess']}")
            print("elements (heliocentric ecliptic J2000, epoch MJD %.2f TDB): " % o["epoch"]
                  + ", ".join(f"{k}={v:.4f}" for k, v in el.items()))
        for L in db.log_entries(cid):
            print(f"log {L['night']} {L['station']} {L['observer']} {L['status']} {L['notes'] or ''}")
    elif args.action == "set":
        cid = db.resolve_id(args.id)
        if not cid:
            raise SystemExit("unknown candidate")
        for k in ("designation", "notes"):
            v = getattr(args, k)
            if v is not None:
                db.x(f"UPDATE candidates SET {k}=? WHERE id=?", (v, cid))
        if args.priority is not None:
            db.set_priority(cid, args.priority.lower() in ("1", "on", "yes", "true", "y"))
        db.commit()
        print(f"updated {cid}")


def cmd_tracklet(args):
    db = open_db(args)
    cand = db.resolve_id(args.cand) if args.cand else None
    if args.cand and not cand:
        raise SystemExit(f"unknown candidate {args.cand}")
    for fn in args.files:
        text = sys.stdin.read() if fn == "-" else Path(fn).read_text(errors="replace")
        r = log_tracklets(db, text, args.observer, cand, args.source, refit=not args.no_fit, dry_run=args.dry_run)
        print(f"{fn}: {r['format']}, observer: {r['observer'] or '(none: use --observer or an OBS line)'}")
        print_table(["Tracklet", "Stn", "Night", "N", "Span min", "Mag", "Candidate", "Identified by", "Offset\"", "σ", "Warnings"],
                    [[g["ident"], g["stn"], g["night"], g["n"], f"{g['span_min']:.0f}", fmt(g["mag"], "{:.1f}"),
                      g["cid"] or "-", g["how"] or "-", fmt(g["offset"], "{:.1f}"), fmt(g["offset_sigma"], "{:.1f}"),
                      "; ".join(g["warnings"])] for g in r["groups"]])
        for m in r["messages"]:
            print("  " + m)
        if args.dry_run:
            print("  (dry run: nothing written)")


def cmd_wamo(args):
    db = open_db(args)
    cids = None
    if args.ids:
        cids = []
        for i in args.ids:
            c = db.resolve_id(i)
            if not c:
                raise SystemExit(f"unknown candidate {i}")
            cids.append(c)
    if not args.show:
        r = wamo_check(db, cids, include_published=args.all)
        print(r["messages"][0])
        if r.get("error"):
            raise SystemExit(1)
    pay = wamo_payload(db)
    rows = []
    for g in pay["candidates"]:
        if cids and g["cid"] not in cids:
            continue
        for e in g["entries"]:
            ch = e["check"] or {}
            rows.append([g["cid"], e["night"], e["station"], e["n_lines"], ch.get("state", "not checked"),
                         ch.get("desig") or "", (ch.get("queried_at") or "")[:16].replace("T", " "), ch.get("summary") or ""])
    if rows:
        print_table(["Cand", "Night", "Stn", "Obs", "MPC state", "MPC desig", "Checked (UTC)", "Summary"], rows)
    else:
        print("No logged tracklets yet (use `tracklet` to log what you sent to the MPC).")
    sugg = wamo_designations(db)
    for cid, d in sorted(sugg.items()):
        if cids and cid not in cids:
            continue
        cur = (db.candidate(cid) or {}).get("designation")
        if (cur or "") == d:
            continue
        if args.set_designations:
            db.x("UPDATE candidates SET designation=? WHERE id=?", (d, cid))
            print(f"{cid}: designation set to {d}" + (f" (was {cur})" if cur else ""))
        else:
            print(f"{cid}: the MPC uses designation {d}" + (f" (recorded: {cur})" if cur else "") + " - add --set-designations to record it")
    db.commit()
    print(f"Web form for manual checks: {WAMO_WEB}")


def cmd_priority(args):
    db = open_db(args)
    if args.action == "list":
        st = candidate_status(db)
        rows = [[cid, st[cid]["status"], len(st[cid]["nights"]), ", ".join(st[cid]["assigned"])] for cid in sorted(st) if st[cid]["priority"]]
        print_table(["ID", "Status", "Nights", "Assigned"], rows) if rows else print("No priority targets.")
        return
    for i in args.ids:
        cid = db.resolve_id(i)
        if not cid:
            raise SystemExit(f"unknown candidate {i}")
        db.set_priority(cid, args.action == "add")
        print(f"{cid}: priority {'on' if args.action == 'add' else 'off'}")


def cmd_assign(args):
    db = open_db(args)
    if args.action == "list":
        st = candidate_status(db)
        by = {}
        for cid, s in st.items():
            for code in s["assigned"]:
                by.setdefault(code, []).append(cid)
        for code in sorted(by):
            if args.site and code != args.site.upper():
                continue
            print(f"{code}: " + ", ".join(f"{c}{'★' if st[c]['priority'] else ''} ({st[c]['status']})" for c in sorted(by[code])))
        if not by:
            print("No assignments.")
        return
    if not args.site:
        raise SystemExit("--site is required")
    for code in [c.strip().upper() for c in args.site.split(",") if c.strip()]:
        if db.site(code) is None:
            print(f"warning: {code} is not a known station code", file=sys.stderr)
        for i in args.ids:
            cid = db.resolve_id(i)
            if not cid:
                raise SystemExit(f"unknown candidate {i}")
            db.assign(cid, code, args.action == "add", args.note)
            print(f"{cid}: {'assigned to' if args.action == 'add' else 'unassigned from'} {code}")


def cmd_report(args):
    db = open_db(args)
    codes = [c.strip().upper() for c in (args.site or "").split(",") if c.strip()]
    if not codes and not args.no_plan:
        codes = [r[0] for r in db.q("SELECT code FROM stations ORDER BY code")]
    if args.no_plan:
        codes = []
    if not args.classic:
        if not codes:
            raise SystemExit("No station configured: `station add W05 ...` (or use --classic --no-plan)")
        print(f"Building snapshot for {', '.join(codes)} ({args.nights} night{'s' if args.nights > 1 else ''}) ...")
        filt = dict(vmax=None if str(args.v_max).lower() in ("any", "none") else float(args.v_max),
                    hmin=float(args.min_hours), smax=parse_angle_arcsec(args.max_sigma))
        page = build_static_app(db, codes, args.date, args.nights, args.window, filters=filt)
        Path(args.out).write_text(page, encoding="utf-8")
        print(f"Wrote {args.out} ({len(page.encode()) / 1e6:.1f} MB): the interface, read-only, works offline")
        return
    plans, prom, status = report_bundle(db, codes, args.date, args.window)
    Path(args.out).write_text(build_report(db, plans, show_all=args.all, promising=prom if codes else None), encoding="utf-8")
    print(f"Wrote {args.out}")
    if prom:
        print("Most promising: " + ", ".join(f"{b['cid']} ({b['site'].code}, V={b['row']['V']:.1f}, "
                                              f"{b['row']['hours_win']:.0f} h/{b['days']} n)" for b in prom[:8]))


def cmd_serve(args):
    serve(open_db(args), args.host, args.port, open_browser=False, window_days=args.window)


def cmd_gui(args):
    serve(open_db(args), args.host, args.port, open_browser=not args.no_browser, window_days=args.window)


def cmd_compare(args):
    """Compare our ephemeris with the predicted positions shipped in each orbit.json."""
    db = open_db(args)
    geo = Site("500", "Geocentric", 0, 0, 0)
    rows = []
    for o in db.orbits():
        ds = db.ds_orbit(o["cand_id"]) or {}
        for p in ds.get("places") or []:
            if not isinstance(p, dict):
                continue
            when = next((p[k] for k in ("date", "utc", "t", "time", "when", "epoch") if k in p), None)
            ra = next((p[k] for k in ("ra", "ra_deg") if k in p), None)
            dec = next((p[k] for k in ("dec", "dec_deg") if k in p), None)
            sig = next((p[k] for k in ("sigma", "sigma_arcsec", "sig", "unc") if k in p), None)
            if when is None or ra is None or dec is None:
                continue
            m = iso_to_mjd(str(when)) if not isinstance(when, (int, float)) else float(when)
            e = ephemeris(o, geo, [m])
            dra = wrap_pi(math.radians(e["ra"][0] - float(ra))) * math.cos(math.radians(float(dec))) / ARCSEC
            ddec = (e["dec"][0] - float(dec)) * 3600
            rows.append([o["cand_id"], str(when)[:10], f"{math.hypot(dra, ddec):.2f}", fmt(_f(sig), "{:.2f}"),
                         f"{e['smaj'][0]:.2f}", fmt(_f(p.get("V")), "{:.1f}"), fmt(e["V"][0], "{:.1f}")])
    if not rows:
        print("No predicted places found in the dataset orbit files.")
        return
    print_table(["ID", "date", "diff\"", "their σ\"", "our σ\"", "their V", "our V"], rows)
    d = np.array([float(r[2]) for r in rows])
    print(f"\n{len(rows)} positions: median difference {np.median(d):.2f}\", 90th percentile {np.percentile(d, 90):.2f}\", max {d.max():.2f}\"")
    print("(their observer location is not stated; geocentric assumed - topocentric shifts are <0.25\" at 40 au)")


def cmd_selftest(args):
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")

    print("ephemeris backend:", ephemeris_backend())
    m = iso_to_mjd("2026-12-06T00:00:00Z")
    check("TDB-UTC", abs((utc_to_tdb(m) - m) * 86400 - 69.18) < 0.01, f"{(utc_to_tdb(m) - m) * 86400:.3f}s")
    ra, dec = vec_to_radec(-earth_helio(utc_to_tdb(m))[0])
    check("Sun position 2026-12-06", abs(math.degrees(ra) - 252.10) < 0.05 and abs(math.degrees(dec) + 22.42) < 0.05,
          f"RA {ra_hms(math.degrees(ra))} Dec {dec_dms(math.degrees(dec))}")
    x0 = elements_to_state(44.0, 0.1, 10.0, 80.0, 120.0, 30.0)
    P = Propagation(x0, 60000.0, 57000.0, 65000.0, planets=False)
    err = max(np.linalg.norm(P(np.array([60000.0 + d]))[0, 0, :3] - kepler_propagate(x0, d)[:3]) * AU_KM for d in (-3000, 5000))
    check("integrator vs Kepler", err < 1.0, f"{err:.4f} km")
    rng = np.random.default_rng(3)
    site = Site.from_geodetic("W84", "DECam", -30.16966, -70.80653, 2207)
    xt = elements_to_state(45.5, 0.125, 22.3, 140.0, 200.0, 250.0)
    mj = np.repeat(np.arange(60000, 60500, 9.0), 2) + np.tile([0.2, 0.25], 56)
    tt = utc_to_tdb(mj)
    O = earth_helio(tt) + site.geo_pos(mj)
    ra, dec, d, st, rho = observe(Propagation(xt, 60119.6, tt.min() - 1, tt.max() + 1), tt, O)
    el = np.degrees(np.arccos(np.einsum("ij,ij->i", rho[0], -O) / d[0] / np.linalg.norm(O, axis=1)))
    rows = [dict(oid=i, mjd_utc=mj[i], ra=math.degrees(ra[0, i] + rng.normal(0, .15) * ARCSEC / math.cos(dec[0, i])),
                 dec=math.degrees(dec[0, i] + rng.normal(0, .15) * ARCSEC), rms_ra=.15, rms_dec=.15, stn="W84")
            for i in np.where(el > 110)[0]]
    rows[3]["ra"] += 4 / 3600
    os_ = ObsSet(rows, lambda c: site)
    g = min(ranging_guesses(os_), key=lambda g: quick_rms(os_, g[1], g[2]))
    t0 = time.time()
    f = fit_orbit(os_, g[1], g[2])
    check("orbit fit from ranging start", f.rms < 0.2 and len(f.rejected) >= 1,
          f"rms {f.rms:.3f}\" rejected {len(f.rejected)} in {time.time() - t0:.2f}s")
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(prog="tnotrack", description="Recovery manager for the DECam TNO candidates.",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("Quick start")[1])
    p.add_argument("--data-dir", default=os.environ.get("TNOTRACK_DIR", "tnotrack_data"), help="data folder (default ./tnotrack_data)")
    p.add_argument("--db", help="database file (default <data-dir>/tnotrack.db)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sync", help="download/update the candidate dataset")
    s.add_argument("--source", help="dataset URL or a local clone folder (default Hugging Face)")
    s.add_argument("--refresh", action="store_true", help="re-download even if cached")
    s.set_defaults(func=cmd_sync)

    s = sub.add_parser("obscodes", help="download the MPC observatory code list")
    s.add_argument("--file", help="use a saved copy of ObsCodes.html instead of downloading")
    s.set_defaults(func=cmd_obscodes)

    s = sub.add_parser("station", help="configure observing stations")
    s.add_argument("action", choices=["add", "list", "rm"])
    s.add_argument("code", nargs="?", default="")
    s.add_argument("--name")
    s.add_argument("--lat", type=float, help="geodetic latitude (only if not in the MPC list)")
    s.add_argument("--lon", type=float, help="east longitude, deg (negative = west)")
    s.add_argument("--alt", type=float, help="altitude, m")
    s.add_argument("--lim-mag", type=float, help="limiting V magnitude for recovery")
    s.add_argument("--fov", type=float, help="field of view, arcmin (smallest side)")
    s.add_argument("--min-alt", type=float, help="minimum useful altitude, deg")
    s.add_argument("--sigma", type=float, help="typical astrometric uncertainty, arcsec")
    s.add_argument("--tz", type=float, help="UTC offset in hours; only used to decide which date 'tonight' is (all times are UT)")
    s.add_argument("--notes")
    s.set_defaults(func=cmd_station)

    s = sub.add_parser("fit", help="fit orbits")
    s.add_argument("ids", nargs="*")
    s.add_argument("--all", action="store_true")
    s.add_argument("--missing", action="store_true", help="only candidates without an orbit")
    s.add_argument("--no-reject", action="store_true", help="disable automatic outlier rejection")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(func=cmd_fit)

    s = sub.add_parser("ephem", help="ephemeris for any MPC code")
    s.add_argument("ids", nargs="+", help="candidate IDs, or 'all'")
    s.add_argument("--site", default="500")
    s.add_argument("--start", help="ISO date/time UTC (default today 0h; 'now')")
    s.add_argument("--days", type=float, default=30)
    s.add_argument("--step", default="1d", help="e.g. 1d, 6h, 30m")
    s.add_argument("--out")
    s.set_defaults(func=cmd_ephem)

    s = sub.add_parser("plan", help="rank candidates for a night at one or more sites")
    s.add_argument("--site", required=True, help="MPC code(s), comma-separated")
    s.add_argument("--date", help="local evening date YYYY-MM-DD (default tonight)")
    s.add_argument("--lim-mag", type=float)
    s.add_argument("--min-alt", type=float)
    s.add_argument("--fov", type=float)
    s.add_argument("--sun", type=float, default=-18.0, help="Sun altitude defining darkness (default -18)")
    s.add_argument("--top", type=int, default=40)
    s.add_argument("--all", action="store_true", help="also list unobservable/too faint")
    s.add_argument("--mine", action="store_true", help="only targets assigned to this station")
    s.add_argument("--priority-only", action="store_true", help="only priority targets")
    s.add_argument("--html", help="also write an HTML report")
    s.add_argument("--csv", help="also write CSV")
    s.add_argument("--export-obs", metavar="DIR", help="write PSV + MPC80 astrometry of listed candidates")
    s.set_defaults(func=cmd_plan)

    s = sub.add_parser("obs", help="list/export a candidate's observations")
    s.add_argument("ids", nargs="+")
    s.add_argument("--format", choices=["table", "psv", "mpc"], default="table")
    s.set_defaults(func=cmd_obs)

    s = sub.add_parser("exclude", help="exclude observations (by oid, see `obs`) from fits")
    s.add_argument("oids", nargs="+", type=int)
    s.add_argument("--undo", action="store_true")
    s.set_defaults(func=cmd_exclude)

    s = sub.add_parser("import", help="import astrometry (ADES PSV/XML or MPC 80-column)")
    s.add_argument("files", nargs="+")
    s.add_argument("--cand", help="candidate for lines that don't name one")
    s.add_argument("--source", default="network", help="label, e.g. your station or collaborator")
    s.add_argument("--no-fit", action="store_true")
    s.set_defaults(func=cmd_import)

    s = sub.add_parser("log", help="recovery log: who observed what")
    ls = s.add_subparsers(dest="action", required=True)
    a = ls.add_parser("add")
    a.add_argument("ids", nargs="+")
    a.add_argument("--site", help="station code")
    a.add_argument("--observer")
    a.add_argument("--status", default="attempted", choices=LOG_STATUSES)
    a.add_argument("--night", help="local evening date (default tonight at --site)")
    a.add_argument("--mag", type=float)
    a.add_argument("--lim-mag", type=float)
    a.add_argument("--notes")
    a = ls.add_parser("list")
    a.add_argument("--cand")
    a.add_argument("--site")
    a = ls.add_parser("show", help="show one entry with its tracklet")
    a.add_argument("uuid", help="id (first characters are enough)")
    a = ls.add_parser("edit", help="edit an entry, its tracklet or its candidate")
    a.add_argument("uuid", help="id (first characters are enough; see `log list`)")
    a.add_argument("--status", choices=LOG_STATUSES)
    a.add_argument("--night")
    a.add_argument("--site")
    a.add_argument("--observer")
    a.add_argument("--mag")
    a.add_argument("--lim-mag")
    a.add_argument("--notes", help="'' clears the notes")
    a.add_argument("--cand", help="move the entry (and its positions) to another candidate")
    a.add_argument("--tracklet", metavar="FILE", help="replace the tracklet with the MPC80 lines in FILE ('-' = stdin)")
    a.add_argument("--remove-tracklet", action="store_true", help="remove the tracklet and the positions it added")
    a.add_argument("--dry-run", action="store_true", help="show what would change")
    a.add_argument("--no-fit", action="store_true")
    a = ls.add_parser("rm", help="delete an entry and the positions its tracklet added")
    a.add_argument("uuid")
    a.add_argument("--keep-obs", action="store_true", help="keep the positions (unlinked)")
    a.add_argument("--no-fit", action="store_true")
    a = ls.add_parser("export")
    a.add_argument("file")
    a = ls.add_parser("import", help="merge a collaborator's exported log (newest edit wins)")
    a.add_argument("file")
    s.set_defaults(func=cmd_log)

    s = sub.add_parser("cand", help="candidate list / details / notes")
    cs = s.add_subparsers(dest="action", required=True)
    a = cs.add_parser("list")
    a.add_argument("--status", choices=list(STATUS_RANK))
    a.add_argument("--priority", action="store_true", help="only priority targets")
    a.add_argument("--site", help="only targets assigned to this station")
    a = cs.add_parser("show")
    a.add_argument("id")
    a = cs.add_parser("set")
    a.add_argument("id")
    a.add_argument("--designation", help="MPC designation once assigned (used to match imported astrometry)")
    a.add_argument("--notes")
    a.add_argument("--priority", help="on/off: flag as priority target")
    s.set_defaults(func=cmd_cand)

    s = sub.add_parser("tracklet", help="log MPC80 tracklets as sent to the MPC (adds astrometry + 'reported' log entries)")
    s.add_argument("files", nargs="+", help="files with the MPC80 lines (header lines are fine); '-' reads stdin")
    s.add_argument("--observer", help="default: the OBS (or MEA) header line")
    s.add_argument("--cand", help="candidate for tracklets that don't carry a candidate ID (otherwise matched by position)")
    s.add_argument("--source", help="source label (default: the station code)")
    s.add_argument("--dry-run", action="store_true", help="show identification and offsets without writing")
    s.add_argument("--no-fit", action="store_true")
    s.set_defaults(func=cmd_tracklet)

    s = sub.add_parser("wamo", help="ask the MPC (WAMO) what happened to the tracklets you logged")
    s.add_argument("ids", nargs="*", help="candidates to check (default: all with logged tracklets)")
    s.add_argument("--all", action="store_true", help="also recheck tracklets already published")
    s.add_argument("--show", action="store_true", help="show the stored results without querying")
    s.add_argument("--set-designations", action="store_true", help="record the designation the MPC uses for each candidate")
    s.set_defaults(func=cmd_wamo)

    s = sub.add_parser("priority", help="flag/unflag priority targets")
    s.add_argument("action", choices=["add", "rm", "list"])
    s.add_argument("ids", nargs="*")
    s.set_defaults(func=cmd_priority)

    s = sub.add_parser("assign", help="assign targets to stations")
    s.add_argument("action", choices=["add", "rm", "list"])
    s.add_argument("ids", nargs="*")
    s.add_argument("--site", help="station code(s), comma-separated")
    s.add_argument("--note")
    s.set_defaults(func=cmd_assign)

    s = sub.add_parser("report", help="write the static HTML report (read-only copy of the interface)")
    s.add_argument("--out", default="tno_progress.html")
    s.add_argument("--site", help="sites to plan for (default: all configured stations)")
    s.add_argument("--date", help="night (default tonight)")
    s.add_argument("--no-plan", action="store_true")
    s.add_argument("--all", action="store_true")
    s.add_argument("--window", type=int, default=30, help="nights counted for the promising list (default 30)")
    s.add_argument("--nights", type=int, default=1, help="number of nights to include, starting with --date (default 1)")
    s.add_argument("--classic", action="store_true", help="the long-form report (all sections on one page, printable)")
    s.add_argument("--v-max", default=str(REPORT_FILTERS["vmax"]), help="initial 'V ≤' slider of the report (default 22.7; 'any')")
    s.add_argument("--min-hours", default=REPORT_FILTERS["hmin"], type=float, help="initial 'Hours ≥' slider (default 1.5, tonight)")
    s.add_argument("--max-sigma", default="10'", help="initial 'σ ≤' slider, e.g. 10' or 30\" or 600 (arcsec); 'any' (default 10')")
    s.set_defaults(func=cmd_report)

    for name, fn, hlp in (("gui", cmd_gui, "graphical interface (opens in your web browser)"),
                          ("serve", cmd_serve, "same interface without opening a browser")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to let others on your network connect")
        s.add_argument("--port", type=int, default=8765)
        s.add_argument("--window", type=int, default=30, help="nights counted for 'Hrs next n nights' (default 30)")
        if name == "gui":
            s.add_argument("--no-browser", action="store_true")
        s.set_defaults(func=fn)

    s = sub.add_parser("compare", help="compare our predictions with those in the dataset's orbit files")
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("selftest", help="check the installation")
    s.set_defaults(func=cmd_selftest)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "station" and args.action in ("add", "rm") and not args.code:
        raise SystemExit("station add/rm needs a code")
    try:
        r = args.func(args)
    except ValueError as e:          # user errors: print a clean message instead of a traceback
        raise SystemExit(f"error: {e}")
    except BrokenPipeError:          # output piped into e.g. `head`
        try:
            sys.stdout.close()
        except Exception:
            pass
    return r or 0


if __name__ == "__main__":
    sys.exit(main())
