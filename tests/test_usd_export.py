"""OpenUSD export of a session: a synthetic session folder -> stage -> reopened and checked."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdSemantics  # noqa: E402

from stretch_posture_coach.scene import SceneMap, write_ply  # noqa: E402
from stretch_posture_coach.usd_export import export_usd, read_ply  # noqa: E402

EXAMPLE_GRAPH = Path(__file__).resolve().parents[1] / "docs" / "examples" / "scene_graph.json"


def make_session(root: Path, graph: bool = True) -> Path:
    s = root / "session_x"
    sc = s / "scene"
    sc.mkdir(parents=True)
    # voxel map: a 1 m x 1 m floor patch and a red column
    g = np.stack(np.meshgrid(np.arange(20) * 0.05, np.arange(20) * 0.05), -1).reshape(-1, 2)
    floor = np.column_stack([g, np.zeros(len(g))])
    col = np.column_stack([np.full(10, 0.5), np.full(10, 0.5), np.arange(10) * 0.05 + 0.05])
    centers = np.vstack([floor, col]).astype(np.float32)
    colors = np.vstack([np.full((len(floor), 3), 120), np.tile([200, 30, 30], (len(col), 1))]).astype(
        np.uint8
    )
    write_ply(sc / "scene.ply", SceneMap(0.05, centers, colors, np.ones(len(centers))))
    # lidar occupancy: 4 x 3 cells, two occupied
    import cv2

    img = np.full((3, 4), 255, np.uint8)
    img[0, 0] = img[2, 3] = 0
    img[1, 1] = 128
    cv2.imwrite(str(sc / "occupancy.png"), img)
    (sc / "occupancy.json").write_text(json.dumps({"origin": [-1.0, -1.0], "res": 0.05, "w": 4, "h": 3}))
    if graph:
        shutil.copy(EXAMPLE_GRAPH, sc / "scene_graph.json")
    # 30 s of track at 2 Hz: the person walks along x, the robot turns in place
    rows = []
    for k in range(60):
        r = {"t": k * 0.5, "wall": 1_800_000_000.0 + k * 0.5, "x": 1.0 + 0.02 * k, "y": 0.5, "z": 0.9}
        r["robot"] = [0.0, 0.0, 0.01 * k]
        r["reba"], r["rula"], r["posture"] = (2 + k % 9), 3, "standing"
        rows.append(r)
    (s / "track.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return s


def test_ply_round_trip(tmp_path):
    s = make_session(tmp_path)
    xyz, rgb = read_ply(s / "scene" / "scene.ply")
    assert xyz.shape == (410, 3) and rgb.shape == (410, 3)
    assert tuple(rgb[-1]) == (200, 30, 30)


def test_export_full_session(tmp_path):
    s = make_session(tmp_path)
    res = export_usd(s)
    path = Path(res["path"])
    assert path == s / "scene" / "scene.usda" and path.exists()
    stage = Usd.Stage.Open(str(path))
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert stage.GetDefaultPrim().GetPath() == "/World"

    vox = UsdGeom.Points(stage.GetPrimAtPath("/World/Map/Voxels"))
    assert len(vox.GetPointsAttr().Get()) == 410 == res["voxels"]
    assert vox.GetWidthsAttr().Get()[0] == pytest.approx(0.05)
    occ = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Map/Occupancy"))
    assert res["occupied_cells"] == 2 and len(occ.GetFaceVertexCountsAttr().Get()) == 12  # 2 boxes x 6 quads

    graph = json.loads(EXAMPLE_GRAPH.read_text())
    n_obj = sum(n["layer"] == "object" for n in graph["nodes"])
    n_ev = sum(n["layer"] == "event" for n in graph["nodes"])
    assert res["objects"] == n_obj and res["events"] == n_ev and res["relations"] > 0
    objs = stage.GetPrimAtPath("/World/Objects").GetChildren()
    assert len(objs) == n_obj
    o = objs[0]
    assert o.GetAttribute("semantic:label").Get() and o.GetAttribute("semantic:layer").Get() == "object"
    assert (
        UsdSemantics.LabelsAPI(o, "class").GetLabelsAttr().Get()[0] == o.GetAttribute("semantic:label").Get()
    )
    # relations point at other prims of the stage
    rels = [r for p in objs for r in p.GetRelationships() if r.GetName().startswith("relations:")]
    assert rels and all(stage.GetPrimAtPath(t) for r in rels for t in r.GetTargets())
    assert (
        UsdGeom.Imageable(stage.GetPrimAtPath("/World/Room")).GetPurposeAttr().Get() == UsdGeom.Tokens.guide
    )

    # animated person and robot, 10 time codes per second, 0 = first sample
    assert stage.GetTimeCodesPerSecond() == 10 and stage.GetEndTimeCode() == pytest.approx(295)
    person = stage.GetPrimAtPath("/World/Person")
    xf = UsdGeom.Xformable(person)
    assert xf.GetLocalTransformation(Usd.TimeCode(0)).ExtractTranslation()[0] == pytest.approx(1.0)
    assert xf.GetLocalTransformation(Usd.TimeCode(295)).ExtractTranslation()[0] == pytest.approx(2.18)
    assert person.GetAttribute("posture:reba").Get(Usd.TimeCode(10)) == 4
    assert person.GetAttribute("posture:label").Get(Usd.TimeCode(0)) == "standing"
    robot = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Robot"))
    rot = robot.GetOrderedXformOps()[1].Get(Usd.TimeCode(295))
    assert rot == pytest.approx(math.degrees(0.59))
    assert stage.GetPrimAtPath("/World/Robot/base") and stage.GetPrimAtPath("/World/Robot/mast")
    assert len(UsdGeom.BasisCurves(stage.GetPrimAtPath("/World/Paths/Person")).GetPointsAttr().Get()) == 60
    assert stage.GetPrimAtPath("/World/Paths/Robot")
    assert res["heat_cells"] > 0 and stage.GetPrimAtPath("/World/Analysis/PostureHeat")


def test_export_usdz_and_missing_inputs(tmp_path):
    s = make_session(tmp_path, graph=False)
    (s / "scene" / "scene.ply").unlink()
    res = export_usd(s, usdz=True)
    path = Path(res["path"])
    assert path.suffix == ".usdz" and path.exists()
    stage = Usd.Stage.Open(str(path))
    assert not stage.GetPrimAtPath("/World/Map/Voxels") and not stage.GetPrimAtPath("/World/Objects")
    assert stage.GetPrimAtPath("/World/Person") and "objects" not in res


def test_empty_session_still_writes_a_stage(tmp_path):
    s = tmp_path / "empty"
    s.mkdir()
    res = export_usd(s)
    stage = Usd.Stage.Open(res["path"])
    assert stage.GetDefaultPrim().GetPath() == "/World" and res["person_samples"] == 0


def test_cli_export_usd(tmp_path):
    from typer.testing import CliRunner

    from stretch_posture_coach.cli import app

    s = make_session(tmp_path)
    r = CliRunner().invoke(app, ["scene", "export-usd", str(s), "--usdz"])
    assert r.exit_code == 0, r.output
    assert (s / "scene" / "scene.usdz").exists() and '"objects"' in r.output
