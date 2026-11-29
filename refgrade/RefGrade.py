"""
RefGrade - build a real, editable DaVinci Resolve grade from one reference image.

Install: see README.md (copy this file to Resolve's Scripts/Color folder).
Run in Resolve: Workspace > Scripts > Color > RefGrade

What it builds on the current clip (serial node tree, left to right):
    Node 1  CST       camera log -> Rec.709 (LUT picked from the camera list)
    Node 2  Balance   ASC CDL primaries (slope / offset / power / saturation)
                      fitted to the reference - fully editable wheels
    Node 3  Look      residual 3D LUT: only what the CDL cannot express
                      (contrast curve shape, split toning, hue shifts)

Because node 3 is built as "target look after undoing node 2", the three
nodes together reproduce the match exactly, and tweaking node 2 behaves
like a normal primary correction feeding the look.

Also usable without Resolve (offline):
    python RefGrade.py --offline SOURCE_FRAME.png REFERENCE.jpg OUT_DIR [--strength 80]

Requires numpy and Pillow in the Python 3 that Resolve uses.
"""

import json
import math
import os
import sys
import tempfile
import time
import traceback

VERSION = "1.0.0"
APP = "RefGrade"
LUT_SIZE = 33
NODES_NEEDED = 3

# file name (in <LUT>/RefGrade/Cameras) -> label shown in the UI
CAMERAS = [
    ("Rec709_Identity", "Rec.709 / already graded (no conversion)"),
    ("Sony_SLog3_SGamut3Cine", "Sony S-Log3 / S-Gamut3.Cine"),
    ("Sony_SLog3_SGamut3", "Sony S-Log3 / S-Gamut3"),
    ("ARRI_LogC3_AWG3", "ARRI LogC3 / AWG3"),
    ("ARRI_LogC4_AWG4", "ARRI LogC4 / AWG4"),
    ("Panasonic_VLog_VGamut", "Panasonic V-Log / V-Gamut"),
    ("Canon_CLog2_CinemaGamut", "Canon Log 2 / Cinema Gamut"),
    ("Canon_CLog3_CinemaGamut", "Canon Log 3 / Cinema Gamut"),
    ("BMD_Film_Gen5", "Blackmagic Film Gen 5"),
    ("DaVinci_Intermediate_DWG", "DaVinci Intermediate / DWG"),
    ("Fujifilm_FLog_FGamut", "Fujifilm F-Log"),
    ("Fujifilm_FLog2_FGamut", "Fujifilm F-Log2"),
    ("Nikon_NLog", "Nikon N-Log"),
    ("DJI_DLog_DGamut", "DJI D-Log"),
    ("Apple_Log", "Apple Log (iPhone)"),
]

try:
    import numpy as np
except ImportError:  # reported nicely in main()
    np = None


# ---------------------------------------------------------------------------
# Colour math (display = Rec.709 gamma 2.4, working space = Oklab)
# ---------------------------------------------------------------------------

_GAMMA = 2.4
_LUMA = (0.2126, 0.7152, 0.0722)

_M1 = [[0.4122214708, 0.5363325363, 0.0514459929],
       [0.2119034982, 0.6806995451, 0.1073969566],
       [0.0883024619, 0.2817188376, 0.6299787005]]
_M2 = [[0.2104542553, 0.7936177850, -0.0040720468],
       [1.9779984951, -2.4285922050, 0.4505937099],
       [0.0259040371, 0.7827717662, -0.8086757660]]


def _mats():
    m1 = np.array(_M1)
    m2 = np.array(_M2)
    return m1, m2, np.linalg.inv(m1), np.linalg.inv(m2)


def display_to_linear(x):
    return np.clip(x, 0.0, 1.0) ** _GAMMA


def linear_to_display(x):
    return np.clip(x, 0.0, 1.0) ** (1.0 / _GAMMA)


def linear_to_oklab(rgb):
    m1, m2, _, _ = _mats()
    lms = rgb @ m1.T
    return np.cbrt(lms) @ m2.T


def oklab_to_linear(lab):
    _, _, m1i, m2i = _mats()
    lms = (lab @ m2i.T) ** 3
    return lms @ m1i.T


def _compress_dist(d, thr=0.9, lim=1.3, pwr=1.2):
    """ACES-RGC style soft knee: identity below thr, d=lim lands exactly on 1."""
    scale = (lim - thr) / (((1.0 - thr) / (lim - thr)) ** (-pwr) - 1.0) ** (1.0 / pwr)
    x = np.maximum(d - thr, 0.0) / scale
    c = thr + scale * x / (1.0 + x ** pwr) ** (1.0 / pwr)
    return np.where(d < thr, d, c)


def _gamut_compress(lab):
    """Oklab -> linear Rec.709 in [0,1], smoothly.

    Out-of-gamut colours (a channel below 0) are pulled toward their own
    max channel with a soft knee, per channel, so hue is roughly kept and
    there are no seams. Done on display-encoded values so a tiny linear
    overshoot near black stays tiny on screen. Values above 1 are clipped,
    as a Resolve node would.
    """
    lab = lab.copy()
    lab[:, 0] = np.clip(lab[:, 0], 0.0, 1.0)
    lin = oklab_to_linear(lab)
    enc = np.sign(lin) * np.abs(lin) ** (1.0 / _GAMMA)
    ach = enc.max(axis=1, keepdims=True)
    safe = np.maximum(np.abs(ach), 1e-9)
    d = (ach - enc) / safe
    enc = ach - _compress_dist(d) * safe
    return np.clip(enc, 0.0, 1.0) ** _GAMMA


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

def crop_borders(img, tol=0.03):
    """Strip flat edge rows/columns (letterbox bars, player/app UI frames).

    A row or column counts as border while it is nearly uniform (low spread)
    - black bars, grey UI chrome, white margins - starting from each edge.
    """
    h, w = img.shape[:2]
    lum = img @ np.array(_LUMA)

    def flat(lines):
        return lines.std(axis=1) < tol

    rows = flat(lum)
    cols = flat(lum.T)
    top = 0
    while top < h and rows[top]:
        top += 1
    bot = h
    while bot > top and rows[bot - 1]:
        bot -= 1
    left = 0
    while left < w and cols[left]:
        left += 1
    right = w
    while right > left and cols[right - 1]:
        right -= 1
    # never crop away most of the picture
    if (bot - top) < 0.3 * h or (right - left) < 0.3 * w:
        return img
    return img[top:bot, left:right]


def load_image(path, max_side=480, crop=True):
    from PIL import Image

    im = Image.open(path)
    im = im.convert("RGB")
    w, h = im.size
    s = max_side / float(max(w, h))
    if s < 1:
        im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float64) / 255.0
    if crop:
        a = crop_borders(a)
    return a.reshape(-1, 3)


def _usable(px):
    mx = px.max(axis=1)
    mn = px.min(axis=1)
    keep = (mx < 0.995) & (mn > 0.004)
    return px[keep] if keep.sum() > 500 else px


# ---------------------------------------------------------------------------
# The match model
# ---------------------------------------------------------------------------

_BANDS = (0.12, 0.5, 0.88)   # shadows / mids / highlights (by rank)
_BAND_WIDTH = 0.2


def _band_weights(rank):
    w = np.stack([np.exp(-0.5 * ((rank - c) / _BAND_WIDTH) ** 2) for c in _BANDS], axis=1)
    return w / w.sum(axis=1, keepdims=True)


def _sqrtm_psd(m):
    vals, vecs = np.linalg.eigh(m)
    vals = np.clip(vals, 0.0, None)
    return (vecs * np.sqrt(vals)) @ vecs.T


def _mk_transfer(cov_s, cov_r, lo=0.05, hi=1.8):
    """Monge-Kantorovich linear map taking N(0,cov_s) to N(0,cov_r)."""
    eps = np.eye(2) * 1e-6
    cs = cov_s + eps
    cr = cov_r + eps
    cs_h = _sqrtm_psd(cs)
    cs_ih = np.linalg.inv(cs_h)
    t = cs_ih @ _sqrtm_psd(cs_h @ cr @ cs_h) @ cs_ih
    vals, vecs = np.linalg.eigh((t + t.T) / 2)
    vals = np.clip(vals, lo, hi)
    return (vecs * vals) @ vecs.T


def _weighted_stats(ab, w):
    ws = w.sum()
    mu = (ab * w[:, None]).sum(axis=0) / ws
    d = ab - mu
    cov = (d * w[:, None]).T @ d / ws
    return mu, cov


def _tone_curve(ls, lr, n=256):
    q = np.linspace(0.005, 0.995, 41)
    xs = np.quantile(ls, q)
    ys = np.quantile(lr, q)
    xs = xs + np.arange(len(xs)) * 1e-6  # strictly increasing
    m0 = np.clip((ys[1] - ys[0]) / max(xs[1] - xs[0], 1e-6), 0.3, 3.0)
    m1 = np.clip((ys[-1] - ys[-2]) / max(xs[-1] - xs[-2], 1e-6), 0.3, 3.0)
    x_all = np.concatenate([[0.0], xs, [1.0]])
    y_all = np.concatenate([[max(0.0, ys[0] - xs[0] * m0)], ys,
                            [min(1.0, ys[-1] + (1.0 - xs[-1]) * m1)]])
    grid = np.linspace(0.0, 1.0, n)
    y = np.interp(grid, x_all, y_all)
    # smooth (reflect edges), then enforce monotonic with bounded slope
    k = 15
    y = np.convolve(np.pad(y, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
    dx = grid[1] - grid[0]
    d = np.clip(np.diff(y), 0.3 * dx, 3.0 * dx)
    y = np.concatenate([[y[0]], y[0] + np.cumsum(d)])
    return grid, np.clip(y, 0.0, 1.0)


class BaseModel(object):
    """Parametric match (tone curve + per-band chroma transfer).

    Smooth and well-behaved everywhere, so it is the fallback for colours
    the frame doesn't contain; the detailed match is done by MatchModel.
    """

    def __init__(self, src_display, ref_display, strength=1.0):
        self.strength = float(np.clip(strength, 0.0, 1.0))
        # all pixels: crushed blacks / clipped highs are part of a look
        s = linear_to_oklab(display_to_linear(np.clip(src_display, 0.0, 1.0)))
        r = linear_to_oklab(display_to_linear(np.clip(ref_display, 0.0, 1.0)))
        self.cdf_s = np.sort(s[:, 0])
        self.cdf_r = np.sort(r[:, 0])
        self.curve_x, self.curve_y = _tone_curve(s[:, 0], r[:, 0])
        ws = _band_weights(self._rank(s[:, 0], self.cdf_s))
        wr = _band_weights(self._rank(r[:, 0], self.cdf_r))
        self.mu_s, self.mu_r, self.T = [], [], []
        for k in range(len(_BANDS)):
            ms, cs = _weighted_stats(s[:, 1:], ws[:, k])
            mr, cr = _weighted_stats(r[:, 1:], wr[:, k])
            self.mu_s.append(ms)
            self.mu_r.append(mr)
            self.T.append(_mk_transfer(cs, cr))

    @staticmethod
    def _rank(l, cdf):
        return np.interp(l, cdf, np.linspace(0.0, 1.0, len(cdf)))

    def apply(self, display_rgb):
        """display Rec.709 (N,3) -> matched display Rec.709 (N,3)."""
        x = np.clip(np.asarray(display_rgb, dtype=np.float64), 0.0, 1.0)
        lab = linear_to_oklab(display_to_linear(x))
        w = _band_weights(self._rank(lab[:, 0], self.cdf_s))
        ab = lab[:, 1:]
        new_ab = np.zeros_like(ab)
        for k in range(len(_BANDS)):
            new_ab += w[:, k:k + 1] * ((ab - self.mu_s[k]) @ self.T[k].T + self.mu_r[k])
        out = np.empty_like(lab)
        out[:, 0] = np.interp(lab[:, 0], self.curve_x, self.curve_y)
        out[:, 1:] = new_ab
        y = linear_to_display(_gamut_compress(out))
        return x + self.strength * (y - x)


# --- detailed match: sliced optimal transport + skin protection -------------

def _hue_c(lab):
    return np.arctan2(lab[:, 2], lab[:, 1]), np.hypot(lab[:, 1], lab[:, 2])


def skin_weight(lab):
    """Soft 0..1 membership for skin-like colours in Oklab."""
    h, c = _hue_c(lab)
    hd = np.angle(np.exp(1j * (h - np.radians(50.0))))
    w = np.exp(-0.5 * (hd / np.radians(26.0)) ** 2)
    # low floor: flat / log-ish footage has very faint skin saturation
    w *= np.clip((c - 0.004) / 0.008, 0, 1) * np.clip((0.2 - c) / 0.05, 0, 1)
    w *= np.clip((lab[:, 0] - 0.18) / 0.08, 0, 1) * np.clip((0.95 - lab[:, 0]) / 0.08, 0, 1)
    return w


def sliced_ot(x, ref, iters=40, seed=7):
    """Move point cloud x so its distribution matches ref (Pitie IDT)."""
    rs = np.random.RandomState(seed)
    x = x.copy()
    qs = np.linspace(0, 1, 512)
    for i in range(iters):
        q, _ = np.linalg.qr(rs.normal(size=(3, 3)))
        xp = x @ q
        rp = ref @ q
        for j in range(3):
            order = np.argsort(xp[:, j])
            ranks = np.empty(len(x))
            ranks[order] = (np.arange(len(x)) + 0.5) / len(x)
            xp[:, j] = np.interp(ranks, qs, np.quantile(rp[:, j], qs))
        x = xp @ q.T
    return x


def _trilinear(table, x, n):
    """Sample an (n^3, 3) table (red fastest) at display points x."""
    t = table.reshape(n, n, n, 3)  # [b, g, r]
    p = np.clip(x, 0, 1) * (n - 1)
    i = np.minimum(p.astype(int), n - 2)
    f = p - i
    out = np.zeros_like(x)
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                w = ((f[:, 0] if dr else 1 - f[:, 0]) * (f[:, 1] if dg else 1 - f[:, 1])
                     * (f[:, 2] if db else 1 - f[:, 2]))
                out += w[:, None] * t[i[:, 2] + db, i[:, 1] + dg, i[:, 0] + dr]
    return out


class MatchModel(object):
    """Reference match used for the grade.

    1. Sliced optimal transport in Oklab moves the frame's full 3D colour
       cloud onto the reference's (keeps multi-colour looks like teal/orange
       instead of averaging them).
    2. Skin-coloured pixels keep a skin hue, shifted toward the reference's
       skin, so faces never go teal/grey.
    3. The per-pixel result is regressed onto a smooth 3D grid (Gaussian
       kernel), falling back to the parametric BaseModel where the frame has
       no colours - no tearing, banding or wild extrapolation.
    """

    GRID = 25
    SIGMA = 0.07

    def __init__(self, src_display, ref_display, strength=0.8):
        self.strength = float(np.clip(strength, 0.0, 1.0))
        self.base = BaseModel(src_display, ref_display, 1.0)
        rs = np.random.RandomState(3)
        src = np.clip(src_display, 0, 1)
        ref = np.clip(ref_display, 0, 1)
        if len(src) > 6000:
            src = src[rs.choice(len(src), 6000, replace=False)]
        if len(ref) > 20000:
            ref = ref[rs.choice(len(ref), 20000, replace=False)]
        s_lab = linear_to_oklab(display_to_linear(src))
        r_lab = linear_to_oklab(display_to_linear(ref))
        # white-balance the frame first (remove its own cast), like a colorist
        # would before a look, so faces and neutrals separate from each other
        s_bal = s_lab.copy()
        s_bal[:, 1:] -= self._cast(s_lab)
        t_lab = sliced_ot(s_bal, r_lab)
        t_lab = self._protect_skin(s_lab, r_lab, t_lab)
        target = linear_to_display(_gamut_compress(t_lab))
        self.table = self._fit_grid(src, target - src)

    @staticmethod
    def _cast(lab):
        """Colour cast estimate: mean a/b of the near-neutral mid-tones."""
        _, c = _hue_c(lab)
        m = (c < 0.06) & (lab[:, 0] > 0.2) & (lab[:, 0] < 0.9)
        return lab[m, 1:].mean(axis=0) if m.sum() > 50 else np.zeros(2)

    @classmethod
    def _protect_skin(cls, s_lab, r_lab, t_lab):
        """Keep faces skin-coloured, taking colour + level from the reference.

        Skin is detected after removing each image's own colour cast (a green
        or magenta tinted frame still has skin in it). Skin pixels then get
        the reference's skin colour plus their own variation, and their
        brightness is set so the average face lands at the reference face's
        level.
        """
        s_n = s_lab.copy()
        s_n[:, 1:] -= cls._cast(s_lab)
        r_n = r_lab.copy()
        r_n[:, 1:] -= cls._cast(r_lab)
        ws = skin_weight(s_n)
        wr = skin_weight(r_n)
        if ws.sum() < 20:
            return t_lab
        wmean = lambda v, w: (v * w[:, None]).sum(0) / w.sum()
        s_skin = wmean(s_n, ws)
        if wr.sum() > 0.003 * len(r_lab):
            r_skin = wmean(r_lab, wr)              # reference skin incl. its grade
        else:
            r_skin = s_skin.copy()
            r_skin[1:] += cls._cast(r_lab)
        skin = np.empty_like(t_lab)
        t_skin_l = (t_lab[:, 0] * ws).sum() / ws.sum()
        skin[:, 0] = t_lab[:, 0] + 0.8 * (r_skin[0] - t_skin_l)
        skin[:, 1:] = r_skin[1:] + 0.8 * (s_n[:, 1:] - s_skin[1:])
        w = ws[:, None]
        return t_lab * (1 - w) + skin * w

    def _fit_grid(self, src, disp):
        n = self.GRID
        g = lut_grid(n)
        prior = self.base.apply(g) - g
        lam = 3.0
        out = np.empty_like(g)
        inv = 1.0 / (2 * self.SIGMA ** 2)
        s2 = (src ** 2).sum(1)
        for a in range(0, len(g), 2048):
            gg = g[a:a + 2048]
            d2 = (gg ** 2).sum(1)[:, None] + s2[None, :] - 2 * gg @ src.T
            k = np.exp(-np.maximum(d2, 0) * inv)
            num = k @ disp + lam * prior[a:a + 2048]
            out[a:a + 2048] = num / (k.sum(1)[:, None] + lam)
        return out

    def apply(self, display_rgb):
        x = np.clip(np.asarray(display_rgb, dtype=np.float64), 0.0, 1.0)
        y = np.clip(x + _trilinear(self.table, x, self.GRID), 0.0, 1.0)
        return x + self.strength * (y - x)


# ---------------------------------------------------------------------------
# ASC CDL fit (what goes on the editable Balance node)
# ---------------------------------------------------------------------------

def _luma(x):
    return x @ np.array(_LUMA)


def cdl_apply(x, cdl):
    s, o, p, sat = (np.array(cdl["slope"]), np.array(cdl["offset"]),
                    np.array(cdl["power"]), cdl["sat"])
    y = np.clip(x * s + o, 0.0, None) ** p
    l = _luma(y)[:, None]
    return l + sat * (y - l)


def cdl_inverse(y, cdl):
    s, o, p, sat = (np.array(cdl["slope"]), np.array(cdl["offset"]),
                    np.array(cdl["power"]), cdl["sat"])
    l = _luma(y)[:, None]
    pre = l + (y - l) / sat
    base = np.sign(pre) * np.abs(pre) ** (1.0 / p)
    return (base - o) / s


def fit_cdl(src, target):
    """Least-squares ASC CDL that best maps src -> target (both display).

    Constrained to map [0,1] into [0,1] (offset >= 0, slope + offset <= 1,
    saturation <= 1); whatever it cannot do is carried by the residual LUT.
    """
    powers = np.linspace(0.6, 1.7, 56)
    sat = 1.0
    cdl = None
    for _ in range(3):
        l = _luma(target)[:, None]
        pre_t = np.clip(l + (target - l) / sat, 1e-4, 1.0)
        slope, offset, power = [], [], []
        for c in range(3):
            xs = src[:, c]
            best = None
            for pw in powers:
                tt = pre_t[:, c] ** (1.0 / pw)
                a = np.stack([xs, np.ones_like(xs)], axis=1)
                (sl, of), _, _, _ = np.linalg.lstsq(a, tt, rcond=None)
                # keep CDL output inside [0,1] so node 3's LUT never clips
                # its input: the 3-node chain then reproduces the look exactly
                of = float(np.clip(of, 0.0, 0.2))
                sl = float(np.clip(sl, 0.5, 1.0 - of))
                err = np.mean((np.clip(xs * sl + of, 0, None) ** pw - pre_t[:, c]) ** 2)
                if best is None or err < best[0]:
                    best = (err, sl, of, pw)
            slope.append(best[1])
            offset.append(best[2])
            power.append(float(best[3]))
        cdl = {"slope": slope, "offset": offset, "power": power, "sat": 1.0}
        y = cdl_apply(src, cdl)
        cy = y - _luma(y)[:, None]
        ct = target - _luma(target)[:, None]
        sat = float(np.clip((cy * ct).sum() / max((cy * cy).sum(), 1e-9), 0.5, 1.0))
        cdl["sat"] = sat
    return cdl


# ---------------------------------------------------------------------------
# LUT writing
# ---------------------------------------------------------------------------

def lut_grid(n=LUT_SIZE):
    a = np.linspace(0.0, 1.0, n)
    b, g, r = np.meshgrid(a, a, a, indexing="ij")  # .cube: red fastest
    return np.stack([r.ravel(), g.ravel(), b.ravel()], axis=1)


def write_cube(path, title, values, n=LUT_SIZE):
    lines = ['TITLE "%s"' % title.replace('"', "'"),
             "# Generated by %s %s" % (APP, VERSION),
             "LUT_3D_SIZE %d" % n,
             "DOMAIN_MIN 0.0 0.0 0.0",
             "DOMAIN_MAX 1.0 1.0 1.0"]
    v = np.clip(values, 0.0, 1.0)
    lines += ["%.6f %.6f %.6f" % tuple(row) for row in v]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def build_grade(src_display, ref_display, strength=0.8):
    """Returns (cdl, residual_lut_values, full_look_lut_values, model)."""
    model = MatchModel(src_display, ref_display, strength)
    src = _usable(src_display)
    if len(src) > 40000:
        src = src[np.random.RandomState(1).choice(len(src), 40000, replace=False)]
    target = model.apply(src)
    cdl = fit_cdl(src, target)
    g = lut_grid()
    residual = model.apply(np.clip(cdl_inverse(g, cdl), 0.0, 1.0))
    full = model.apply(g)
    return cdl, residual, full, model


def looks_like_log(display):
    l = _luma(display)
    spread = np.quantile(l, 0.99) - np.quantile(l, 0.01)
    chroma = np.mean(display.max(axis=1) - display.min(axis=1))
    return spread < 0.45 and chroma < 0.08


# ---------------------------------------------------------------------------
# Resolve integration
# ---------------------------------------------------------------------------

def lut_root_candidates():
    home = os.path.expanduser("~")
    if sys.platform.startswith("win"):
        pd = os.environ.get("PROGRAMDATA", r"C:\ProgramData")
        ad = os.environ.get("APPDATA", os.path.join(home, "AppData", "Roaming"))
        return [os.path.join(pd, "Blackmagic Design", "DaVinci Resolve", "Support", "LUT"),
                os.path.join(ad, "Blackmagic Design", "DaVinci Resolve", "Support", "LUT")]
    if sys.platform == "darwin":
        return [os.path.join(home, "Library", "Application Support", "Blackmagic Design", "DaVinci Resolve", "LUT"),
                "/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT"]
    return [os.path.join(home, ".local", "share", "DaVinciResolve", "LUT"),
            "/opt/resolve/LUT", "/home/resolve/LUT"]


def find_refgrade_lut_dir():
    """The <LUT>/RefGrade folder that holds Cameras/ (written by install.py)."""
    override = os.environ.get("REFGRADE_LUT_DIR") or load_settings().get("lut_dir")
    if override and os.path.isdir(os.path.join(override, "Cameras")):
        return override
    for root in lut_root_candidates():
        d = os.path.join(root, APP)
        if os.path.isdir(os.path.join(d, "Cameras")):
            return d
    return None


def settings_path():
    return os.path.join(os.path.expanduser("~"), ".refgrade.json")


def load_settings():
    try:
        with open(settings_path()) as f:
            return json.load(f)
    except Exception:
        return {}


def save_settings(s):
    try:
        with open(settings_path(), "w") as f:
            json.dump(s, f, indent=2)
    except Exception:
        pass


def get_resolve():
    g = globals()
    if g.get("resolve"):
        return g["resolve"]
    if g.get("bmd"):
        try:
            r = g["bmd"].scriptapp("Resolve")
            if r:
                return r
        except Exception:
            pass
    try:
        import DaVinciResolveScript as dvr  # noqa
        return dvr.scriptapp("Resolve")
    except Exception:
        return None


def _call(obj, name, *args):
    """Call a Resolve API method if it exists; return None on any failure."""
    try:
        fn = getattr(obj, name)
        if fn is None:
            return None
        return fn(*args)
    except Exception:
        return None


class Grader(object):
    def __init__(self, resolve, log=print):
        self.resolve = resolve
        self.log = log
        pm = resolve.GetProjectManager()
        self.project = pm.GetCurrentProject()
        if not self.project:
            raise RuntimeError("No project is open.")
        self.timeline = self.project.GetCurrentTimeline()
        if not self.timeline:
            raise RuntimeError("No timeline is open.")
        self.lut_dir = find_refgrade_lut_dir()
        if not self.lut_dir:
            raise RuntimeError("Camera LUTs not found. Run install.py first (see README).")

    # -- node helpers -------------------------------------------------------
    @staticmethod
    def _graph(item):
        return _call(item, "GetNodeGraph")

    def num_nodes(self, item):
        g = self._graph(item)
        n = _call(g, "GetNumNodes") if g else None
        if n is None:
            n = _call(item, "GetNumNodes")
        return int(n or 0)

    def set_lut(self, item, node, rel_path, wait=0.0):
        """Try every path spelling Resolve accepts; optionally keep retrying
        (with LUT list refreshes) while Resolve discovers a just-written LUT."""
        g = self._graph(item)
        abs_path = os.path.join(os.path.dirname(self.lut_dir), rel_path)
        variants = [rel_path, rel_path.replace("\\", "/"), abs_path, abs_path.replace("\\", "/")]
        deadline = time.time() + wait
        while True:
            for v in variants:
                if g and _call(g, "SetLUT", node, v):
                    return True
                if _call(item, "SetLUT", node, v):
                    return True
            if time.time() >= deadline:
                return False
            self.refresh_luts()
            time.sleep(0.5)

    def set_cdl(self, item, node, cdl):
        f = lambda v: " ".join("%.5f" % x for x in v)
        return bool(_call(item, "SetCDL", {
            "NodeIndex": str(node),
            "Slope": f(cdl["slope"]),
            "Offset": f(cdl["offset"]),
            "Power": f(cdl["power"]),
            "Saturation": "%.5f" % cdl["sat"],
        }))

    def label_nodes(self, item):
        g = self._graph(item)
        if g:
            for i, name in ((1, "CST"), (2, "Balance"), (3, "Look")):
                _call(g, "SetNodeLabel", i, name)

    def refresh_luts(self):
        _call(self.project, "RefreshLUTList")

    # -- main action ----------------------------------------------------------
    def items_to_grade(self, all_clips):
        cur = self.timeline.GetCurrentVideoItem()
        if not cur:
            raise RuntimeError("Put the playhead over a clip (Color page) first.")
        if not all_clips:
            return cur, [cur]
        items = []
        for t in range(1, int(self.timeline.GetTrackCount("video")) + 1):
            items += list(self.timeline.GetItemListInTrack("video", t) or [])
        return cur, items

    def run(self, ref_path, camera_key, strength, all_clips=False, source_frame=None):
        if not os.path.isfile(ref_path):
            raise RuntimeError("Reference image not found: %s" % ref_path)
        cur, items = self.items_to_grade(all_clips)
        n = self.num_nodes(cur)
        if n < NODES_NEEDED:
            raise RuntimeError(
                "This clip has %d node(s). RefGrade needs %d serial nodes:\n"
                "on the Color page press Alt+S (Win) / Option+S (Mac) until there are %d, then run again.\n"
                "Tip: grab a still of an empty 3-node tree and apply it to all clips once."
                % (n, NODES_NEEDED, NODES_NEEDED))

        if n > NODES_NEEDED:
            self.log("Note: this clip has %d nodes. Nodes after 3 are still active and change the "
                     "frame being analysed - best results on a clean 3-node tree." % n)
        self.refresh_luts()
        cam_rel = os.path.join(APP, "Cameras", camera_key + ".cube")
        ident_rel = os.path.join(APP, "Cameras", "Rec709_Identity.cube")
        neutral = {"slope": [1, 1, 1], "offset": [0, 0, 0], "power": [1, 1, 1], "sat": 1.0}

        # 1) put the camera transform on and neutralise the others so the
        #    exported still is a clean Rec.709 picture of the footage
        if not self.set_lut(cur, 1, cam_rel):
            raise RuntimeError("Resolve refused the camera LUT %s.\n"
                               "Check Project Settings > Color Management > LUT folders and press 'Update Lists'." % cam_rel)
        self.set_cdl(cur, 2, neutral)
        self.set_lut(cur, 3, ident_rel)

        # 2) grab the frame
        if source_frame:
            frame_path = source_frame
        else:
            frame_path = os.path.join(tempfile.gettempdir(), "refgrade_frame.png")
            if os.path.exists(frame_path):
                os.remove(frame_path)
            time.sleep(0.4)
            ok = _call(self.project, "ExportCurrentFrameAsStill", frame_path)
            if not ok or not os.path.isfile(frame_path):
                raise RuntimeError(
                    "Could not export the current frame (needs Resolve 18.5+).\n"
                    "Workaround: Grab Still, export it from the Gallery as PNG and "
                    "pick it in 'Source frame'.")
        self.log("Analysing frame and reference...")
        src = load_image(frame_path)
        ref = load_image(ref_path)
        if camera_key != "Rec709_Identity" and looks_like_log(src):
            self.log("Warning: the frame still looks flat/log - is the camera choice right?")

        # 3) build grade
        cdl, residual, full, _ = build_grade(src, ref, strength)
        looks_dir = os.path.join(self.lut_dir, "Looks")
        if not os.path.isdir(looks_dir):
            os.makedirs(looks_dir)
        base = os.path.splitext(os.path.basename(ref_path))[0]
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in base)[:40]
        stamp = time.strftime("%Y%m%d_%H%M%S")
        name = "%s_%s" % (safe, stamp)
        write_cube(os.path.join(looks_dir, name + "_look.cube"), "RefGrade look " + base, residual)
        write_cube(os.path.join(looks_dir, name + "_full.cube"), "RefGrade full (no CDL) " + base, full)
        with open(os.path.join(looks_dir, name + ".json"), "w") as f:
            json.dump({"reference": ref_path, "camera": camera_key, "strength": strength, "cdl": cdl}, f, indent=2)
        self.refresh_luts()
        look_rel = os.path.join(APP, "Looks", name + "_look.cube")

        # 4) apply to clips (first LUT use waits for Resolve to discover it)
        done, problems = 0, []
        wait = 8.0
        for n_it, it in enumerate(items):
            if self.num_nodes(it) < NODES_NEEDED:
                problems.append("clip %d: has fewer than %d nodes" % (n_it + 1, NODES_NEEDED))
                continue
            steps = []
            if not self.set_lut(it, 1, cam_rel):
                steps.append("camera LUT on node 1")
            if not self.set_cdl(it, 2, cdl):
                steps.append("CDL on node 2")
            if not self.set_lut(it, 3, look_rel, wait=wait):
                steps.append("look LUT on node 3")
            else:
                wait = 0.0
            self.label_nodes(it)
            if steps:
                problems.append("clip %d: Resolve refused %s" % (n_it + 1, ", ".join(steps)))
            else:
                done += 1
        msg = ("Graded %d clip(s).\nCDL  slope %s  offset %s  power %s  sat %.3f\nLook LUT: %s"
               % (done, _fmt(cdl["slope"]), _fmt(cdl["offset"]), _fmt(cdl["power"]), cdl["sat"], look_rel))
        if problems:
            msg += "\nProblems:\n  " + "\n  ".join(problems[:10])
            if any("look LUT" in p for p in problems):
                msg += ("\nThe look was saved but Resolve hadn't picked it up. Open Project Settings > "
                        "Color Management > Update Lists, then right-click node 3 > LUT > RefGrade > Looks "
                        "and pick %s" % os.path.basename(look_rel))
        self.log(msg)
        return msg


def _fmt(v):
    return "(" + ", ".join("%.3f" % x for x in v) + ")"


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def run_ui_fusion(resolve, fu, bmd_mod):
    ui = fu.UIManager
    disp = bmd_mod.UIDispatcher(ui)
    st = load_settings()
    win = disp.AddWindow(
        {"ID": "RefGradeWin", "WindowTitle": "RefGrade %s" % VERSION, "Geometry": [200, 200, 560, 300]},
        ui.VGroup([
            ui.Label({"Text": "Reference image (still, screenshot, frame grab):"}),
            ui.HGroup([ui.LineEdit({"ID": "Ref", "Text": st.get("ref", "")}),
                       ui.Button({"ID": "Browse", "Text": "Browse...", "Weight": 0})]),
            ui.HGroup([ui.Label({"Text": "Camera", "Weight": 0}), ui.ComboBox({"ID": "Cam"})]),
            ui.HGroup([ui.Label({"Text": "Strength", "Weight": 0}),
                       ui.Slider({"ID": "Str", "Minimum": 0, "Maximum": 100, "Value": int(st.get("strength", 80))}),
                       ui.Label({"ID": "StrVal", "Text": "%d%%" % int(st.get("strength", 80)), "Weight": 0})]),
            ui.CheckBox({"ID": "All", "Text": "Apply to every clip in the timeline", "Checked": False}),
            ui.HGroup([ui.Label({"Text": "Source frame (optional)", "Weight": 0}),
                       ui.LineEdit({"ID": "Src", "PlaceholderText": "leave empty to grab the current frame"})]),
            ui.Button({"ID": "Go", "Text": "Create Grade"}),
            ui.TextEdit({"ID": "Status", "ReadOnly": True}),
        ]))
    it = win.GetItems()
    for _, label in CAMERAS:
        it["Cam"].AddItem(label)
    keys = [k for k, _ in CAMERAS]
    if st.get("camera") in keys:
        it["Cam"].CurrentIndex = keys.index(st["camera"])

    def log(m):
        it["Status"].PlainText = (it["Status"].PlainText + "\n" + m).strip()

    def on_close(ev):
        disp.ExitLoop()

    def on_browse(ev):
        p = fu.RequestFile()
        if p:
            it["Ref"].Text = str(p)

    def on_slide(ev):
        it["StrVal"].Text = "%d%%" % it["Str"].Value

    def on_go(ev):
        it["Status"].PlainText = ""
        key = keys[it["Cam"].CurrentIndex]
        s = {"ref": it["Ref"].Text, "camera": key, "strength": it["Str"].Value}
        save_settings(s)
        try:
            Grader(resolve, log).run(s["ref"], key, s["strength"] / 100.0,
                                     it["All"].Checked, it["Src"].Text or None)
        except Exception as e:
            log("ERROR: %s" % e)

    win.On.RefGradeWin.Close = on_close
    win.On.Browse.Clicked = on_browse
    win.On.Str.ValueChanged = on_slide
    win.On.Go.Clicked = on_go
    win.Show()
    disp.RunLoop()
    win.Hide()


def run_ui_tk(resolve):
    import tkinter as tk
    from tkinter import filedialog, ttk

    st = load_settings()
    root = tk.Tk()
    root.title("RefGrade %s" % VERSION)
    ref = tk.StringVar(value=st.get("ref", ""))
    src = tk.StringVar()
    strength = tk.IntVar(value=int(st.get("strength", 80)))
    all_clips = tk.BooleanVar(value=False)
    labels = [l for _, l in CAMERAS]
    keys = [k for k, _ in CAMERAS]
    cam = tk.StringVar(value=labels[keys.index(st["camera"])] if st.get("camera") in keys else labels[0])

    frm = ttk.Frame(root, padding=10)
    frm.grid()
    ttk.Label(frm, text="Reference image").grid(row=0, column=0, sticky="w")
    ttk.Entry(frm, textvariable=ref, width=50).grid(row=0, column=1)
    ttk.Button(frm, text="Browse...", command=lambda: ref.set(filedialog.askopenfilename() or ref.get())).grid(row=0, column=2)
    ttk.Label(frm, text="Camera").grid(row=1, column=0, sticky="w")
    ttk.Combobox(frm, textvariable=cam, values=labels, state="readonly", width=47).grid(row=1, column=1)
    ttk.Label(frm, text="Strength").grid(row=2, column=0, sticky="w")
    tk.Scale(frm, from_=0, to=100, orient="horizontal", variable=strength, length=330).grid(row=2, column=1)
    ttk.Checkbutton(frm, text="Apply to every clip in the timeline", variable=all_clips).grid(row=3, column=1, sticky="w")
    ttk.Label(frm, text="Source frame (optional)").grid(row=4, column=0, sticky="w")
    ttk.Entry(frm, textvariable=src, width=50).grid(row=4, column=1)
    out = tk.Text(frm, height=8, width=70)
    out.grid(row=6, column=0, columnspan=3)

    def log(m):
        out.insert("end", m + "\n")
        root.update()

    def go():
        out.delete("1.0", "end")
        key = keys[labels.index(cam.get())]
        save_settings({"ref": ref.get(), "camera": key, "strength": strength.get()})
        try:
            Grader(resolve, log).run(ref.get(), key, strength.get() / 100.0, all_clips.get(), src.get() or None)
        except Exception as e:
            log("ERROR: %s" % e)

    ttk.Button(frm, text="Create Grade", command=go).grid(row=5, column=1)
    root.mainloop()


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def offline(argv):
    import argparse

    ap = argparse.ArgumentParser(prog="RefGrade.py --offline")
    ap.add_argument("source")
    ap.add_argument("reference")
    ap.add_argument("out_dir")
    ap.add_argument("--strength", type=float, default=80)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    cdl, residual, full, _ = build_grade(load_image(a.source), load_image(a.reference), a.strength / 100.0)
    write_cube(os.path.join(a.out_dir, "look_full.cube"), "RefGrade full look", full)
    write_cube(os.path.join(a.out_dir, "look_residual.cube"), "RefGrade residual look", residual)
    with open(os.path.join(a.out_dir, "cdl.json"), "w") as f:
        json.dump(cdl, f, indent=2)
    print(json.dumps(cdl, indent=2))
    print("wrote", a.out_dir)


def main():
    if "--offline" in sys.argv:
        i = sys.argv.index("--offline")
        return offline(sys.argv[i + 1:])
    if np is None:
        print("RefGrade needs numpy and Pillow in Resolve's Python:\n"
              "    python3 -m pip install numpy pillow")
        return
    resolve = get_resolve()
    if not resolve:
        print("Could not connect to DaVinci Resolve. Run from Workspace > Scripts inside Resolve.")
        return
    g = globals()
    fu = g.get("fu") or g.get("fusion") or _call(resolve, "Fusion")
    bmd_mod = g.get("bmd")
    if bmd_mod is None:
        try:
            import DaVinciResolveScript as bmd_mod  # noqa
        except Exception:
            bmd_mod = None
    try:
        if fu is not None and bmd_mod is not None and getattr(fu, "UIManager", None):
            return run_ui_fusion(resolve, fu, bmd_mod)
    except Exception:
        traceback.print_exc()
        print("Fusion UI unavailable, falling back to Tk window.")
    run_ui_tk(resolve)


if os.environ.get("REFGRADE_NO_MAIN") != "1":
    main()
