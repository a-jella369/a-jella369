"""Tests for RefGrade's match engine and its Resolve wiring (Resolve mocked).

Run:  python -m pytest refgrade/tests -q
"""

import importlib.util
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
os.environ["REFGRADE_NO_MAIN"] = "1"
_spec = importlib.util.spec_from_file_location("RefGrade", os.path.join(ROOT, "RefGrade.py"))
rg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rg)


def synthetic_scene(seed=0, n=200 * 200):
    """A plausible 'natural' frame: sky, skin, foliage, shadows, neutrals."""
    rs = np.random.RandomState(seed)
    palette = np.array([[0.45, 0.6, 0.8], [0.75, 0.55, 0.45], [0.3, 0.45, 0.25],
                        [0.08, 0.08, 0.1], [0.55, 0.55, 0.55], [0.9, 0.85, 0.75]])
    idx = rs.randint(0, len(palette), n)
    px = palette[idx] * rs.uniform(0.6, 1.25, (n, 1)) + rs.normal(0, 0.03, (n, 3))
    return np.clip(px, 0.01, 0.98)


def teal_orange(px):
    """A known 'graded' look to recover: contrast + teal shadows/orange highs."""
    l = px @ np.array(rg._LUMA)
    y = 0.5 + (px - 0.5) * 1.25
    y += np.outer(1 - l, [-0.06, 0.02, 0.06]) + np.outer(l, [0.06, 0.01, -0.06])
    return np.clip(y, 0, 1)


def lab_stats(px):
    lab = rg.linear_to_oklab(rg.display_to_linear(px))
    return lab.mean(axis=0), lab.std(axis=0)


def test_oklab_roundtrip():
    x = np.random.RandomState(3).uniform(0, 1, (1000, 3))
    back = rg.oklab_to_linear(rg.linear_to_oklab(x))
    assert np.allclose(back, x, atol=1e-6)


def _band_ab(px, rank):
    lab = rg.linear_to_oklab(rg.display_to_linear(px))
    return lab[rank < 0.25, 1:].mean(0), lab[rank > 0.75, 1:].mean(0), lab[:, 0].std()


def test_match_moves_source_toward_reference():
    src = synthetic_scene(0)
    ref = teal_orange(synthetic_scene(1))
    out = rg.MatchModel(src, ref, strength=1.0).apply(src)
    rank = lambda px: (lambda l: np.interp(l, np.sort(l), np.linspace(0, 1, len(l))))(
        rg.linear_to_oklab(rg.display_to_linear(px))[:, 0])
    s_sh, s_hi, s_l = _band_ab(src, rank(src))
    r_sh, r_hi, r_l = _band_ab(ref, rank(ref))
    o_sh, o_hi, o_l = _band_ab(out, rank(src))
    # contrast and the shadow / highlight tints move most of the way to the reference
    assert abs(o_l - r_l) < 0.3 * abs(s_l - r_l)
    assert np.linalg.norm(o_sh - r_sh) < 0.6 * np.linalg.norm(s_sh - r_sh)
    assert np.linalg.norm(o_hi - r_hi) < 0.6 * np.linalg.norm(s_hi - r_hi)


def test_strength_zero_is_identity():
    src = synthetic_scene(0)
    model = rg.MatchModel(src, teal_orange(synthetic_scene(1)), strength=0.0)
    assert np.allclose(model.apply(src), src, atol=1e-9)


def test_identity_reference_is_near_identity():
    src = synthetic_scene(0)
    model = rg.MatchModel(src, src, strength=1.0)
    g = rg.lut_grid(9)
    assert np.abs(model.apply(g) - g).mean() < 0.02


def test_cdl_plus_residual_reproduces_full_look():
    src = synthetic_scene(0)
    ref = teal_orange(synthetic_scene(1))
    cdl, residual, full, model = rg.build_grade(src, ref, 0.9)
    for k in ("slope", "offset", "power"):
        assert len(cdl[k]) == 3
    # chain on real pixels: residual_LUT(CDL(x)) must equal full(x)
    x = src[:3000]
    via_nodes = model.apply(np.clip(rg.cdl_inverse(rg.cdl_apply(x, cdl), cdl), 0, 1))
    assert np.abs(via_nodes - model.apply(x)).max() < 1e-4
    # and the residual LUT should be smaller than the full look (CDL did real work)
    g = rg.lut_grid()
    assert np.abs(residual - g).mean() < np.abs(full - g).mean()


def test_lut_monotonic_on_grey_axis():
    src = synthetic_scene(0)
    cdl, residual, full, model = rg.build_grade(src, teal_orange(synthetic_scene(1)), 1.0)
    grey = np.linspace(0, 1, 64)[:, None].repeat(3, 1)
    l = model.apply(grey) @ np.array(rg._LUMA)
    assert np.all(np.diff(l) > -1e-4)


def test_cube_file_format(tmp_path):
    p = tmp_path / "t.cube"
    rg.write_cube(str(p), "t", rg.lut_grid(5), n=5)
    lines = p.read_text().strip().splitlines()
    assert "LUT_3D_SIZE 5" in lines
    data = [l for l in lines if l[0].isdigit()]
    assert len(data) == 125
    # red fastest
    assert data[1] == "0.250000 0.000000 0.000000"
    assert data[5] == "0.000000 0.250000 0.000000"


def test_shipped_camera_luts_present_and_valid():
    cams = os.path.join(ROOT, "luts", "cameras")
    for key, _ in rg.CAMERAS:
        p = os.path.join(cams, key + ".cube")
        assert os.path.isfile(p), p
        with open(p) as f:
            vals = [l for l in f.read().splitlines() if l[:1].isdigit()]
        assert len(vals) == 33 ** 3


# ---------------------------------------------------------------------------
# Resolve wiring with a fake API
# ---------------------------------------------------------------------------

class FakeGraph:
    def __init__(self, item):
        self.item = item

    def GetNumNodes(self):
        return self.item.nodes

    def SetLUT(self, idx, path):
        if idx > self.item.nodes or not os.path.isfile(os.path.join(self.item.lut_root, path)):
            return False
        self.item.luts[idx] = path
        return True


class FakeItem:
    def __init__(self, nodes, lut_root):
        self.nodes, self.lut_root, self.luts, self.cdl = nodes, lut_root, {}, {}

    def GetNodeGraph(self, *a):
        return FakeGraph(self)

    def SetCDL(self, d):
        self.cdl[int(d["NodeIndex"])] = d
        return True


class FakeProject:
    def __init__(self, timeline, frame_src):
        self.timeline, self.frame_src = timeline, frame_src

    def GetCurrentTimeline(self):
        return self.timeline

    def RefreshLUTList(self):
        return True

    def ExportCurrentFrameAsStill(self, path):
        import shutil
        shutil.copy(self.frame_src, path)
        return True


class FakeTimeline:
    def __init__(self, items):
        self.items = items

    def GetCurrentVideoItem(self):
        return self.items[0]

    def GetTrackCount(self, kind):
        return 1

    def GetItemListInTrack(self, kind, idx):
        return self.items


class FakeResolve:
    def __init__(self, project):
        self.project = project

    def GetProjectManager(self):
        return self

    def GetCurrentProject(self):
        return self.project


def _save(px, path, side=200):
    from PIL import Image
    Image.fromarray((px.reshape(side, side, 3) * 255).astype(np.uint8)).save(path)


@pytest.fixture
def env(tmp_path, monkeypatch):
    lut_root = tmp_path / "LUT"
    cams = lut_root / "RefGrade" / "Cameras"
    cams.mkdir(parents=True)
    for f in os.listdir(os.path.join(ROOT, "luts", "cameras")):
        (cams / f).write_bytes(open(os.path.join(ROOT, "luts", "cameras", f), "rb").read())
    monkeypatch.setenv("REFGRADE_LUT_DIR", str(lut_root / "RefGrade"))
    frame, ref = tmp_path / "frame.png", tmp_path / "ref.png"
    _save(synthetic_scene(0), frame)
    _save(teal_orange(synthetic_scene(1)), ref)
    return lut_root, str(frame), str(ref)


def test_grader_builds_three_nodes(env):
    lut_root, frame, ref = env
    items = [FakeItem(3, str(lut_root)), FakeItem(1, str(lut_root)), FakeItem(4, str(lut_root))]
    res = FakeResolve(FakeProject(FakeTimeline(items), frame))
    msg = rg.Grader(res, log=lambda m: None).run(ref, "Sony_SLog3_SGamut3Cine", 0.8, all_clips=True)
    assert "Graded 2 clip(s)" in msg and "fewer than 3 nodes" in msg
    it = items[0]
    assert it.luts[1].endswith("Sony_SLog3_SGamut3Cine.cube")
    assert it.luts[3].startswith(os.path.join("RefGrade", "Looks"))
    assert os.path.isfile(os.path.join(str(lut_root), it.luts[3]))
    slope = [float(v) for v in it.cdl[2]["Slope"].split()]
    assert len(slope) == 3 and all(0.5 <= s <= 2 for s in slope)
    sidecar = it.luts[3].replace("_look.cube", ".json")
    meta = json.load(open(os.path.join(str(lut_root), sidecar)))
    assert meta["camera"] == "Sony_SLog3_SGamut3Cine"


def test_grader_refuses_with_too_few_nodes(env):
    lut_root, frame, ref = env
    res = FakeResolve(FakeProject(FakeTimeline([FakeItem(1, str(lut_root))]), frame))
    with pytest.raises(RuntimeError, match="needs 3 serial nodes"):
        rg.Grader(res, log=lambda m: None).run(ref, "Rec709_Identity", 0.8)


def test_offline_cli(env, tmp_path, capsys):
    _, frame, ref = env
    out = tmp_path / "out"
    rg.offline([frame, ref, str(out), "--strength", "70"])
    assert (out / "look_full.cube").exists() and (out / "cdl.json").exists()
