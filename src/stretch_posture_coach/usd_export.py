"""OpenUSD export of a recorded session: the room the robot mapped, what is in it, and who moved through it.

Reads what a session already writes and builds one USD stage (``scene/scene.usda``, or ``.usdz`` to share):

  /World                      default prim; meters (metersPerUnit = 1), Z up - the same frame as the map / ROS
    Map/Voxels                coloured voxel map from the head RGB-D keyframes   (scene/scene.ply)
    Map/Occupancy             lidar occupancy grid, occupied cells as low walls   (scene/occupancy.png + .json)
    Room                      room bounds (guide purpose: shown in viewers that show guides, never rendered)
    Objects/<id>              one box per scene-graph object, with its label     (scene/scene_graph[_live].json)
                              semantics: UsdSemantics labels (Isaac Sim reads them) + ``semantic:*`` attributes;
                              graph relations as USD relationships, ``relations:next_to`` -> </World/Objects/...>
    Events/<id>               fall checks / alarms where they happened
    Person                    the observed person, animated over the session (track.jsonl), REBA / RULA / posture
                              as time-sampled attributes, colour = REBA
    Robot                     Stretch (body-model boxes, stow pose), animated base pose over the session
    Paths/Person, Paths/Robot the whole trajectories as curves
    Analysis/PostureHeat      mean REBA per floor cell (the report's heat map)

Missing inputs are skipped (logged), never an error: an early session may have only a track, a full one all of the
above. Time codes: ``timeCodesPerSecond`` = 10, 0 = the first track sample (wall clock).
"""

from __future__ import annotations

import colorsys
import json
import logging
import math
import tempfile
import zlib
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

TCPS = 10.0  # time codes per second of the animated prims
MAX_TRACK_SAMPLES = 20_000
MAX_OCC_CELLS = 60_000
OCC_WALL_H = 1.0  # m, height of an occupied lidar cell drawn as a wall


# ------------------------------------------------------------------------------------------ readers
def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (N,3) float and colours (N,3) uint8 of a binary little-endian PLY (what ``scene.write_ply``
    writes; any vertex-only PLY with x/y/z and optional red/green/blue properties)."""
    raw = Path(path).read_bytes()
    end = raw.find(b"end_header")
    if not raw.startswith(b"ply") or end < 0:
        raise ValueError(f"{path}: not a PLY file")
    header = raw[:end].decode("ascii", "replace").splitlines()
    body = raw[raw.index(b"\n", end) + 1 :]
    if not any(h.startswith("format binary_little_endian") for h in header):
        raise ValueError(f"{path}: only binary_little_endian PLY is supported")
    types = {
        "float": "<f4",
        "float32": "<f4",
        "double": "<f8",
        "float64": "<f8",
        "uchar": "u1",
        "uint8": "u1",
        "char": "i1",
        "int8": "i1",
        "short": "<i2",
        "ushort": "<u2",
        "int": "<i4",
        "uint": "<u4",
    }
    n, props, in_vertex = 0, [], False
    for h in header:
        p = h.split()
        if p[:2] == ["element", "vertex"]:
            n, in_vertex = int(p[2]), True
        elif p and p[0] == "element":
            in_vertex = False
        elif in_vertex and p and p[0] == "property":
            if p[1] == "list":
                raise ValueError(f"{path}: list properties in the vertex element are not supported")
            props.append((p[2], types[p[1]]))
    rec = np.frombuffer(body, dtype=np.dtype(props), count=n)
    xyz = np.column_stack([rec["x"], rec["y"], rec["z"]]).astype(np.float32)
    names = rec.dtype.names or ()
    if all(c in names for c in ("red", "green", "blue")):
        rgb = np.column_stack([rec["red"], rec["green"], rec["blue"]]).astype(np.uint8)
    else:
        rgb = np.full((n, 3), 180, np.uint8)
    return xyz, rgb


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except (OSError, ValueError) as e:
        log.warning("usd export: cannot read %s: %s", path, e)
        return None


def _voxel_size(session_dir: Path, default: float = 0.05) -> float:
    """The session's ``scene.voxel_m`` (from its saved config.yaml), else the default."""
    p = session_dir / "config.yaml"
    if p.exists():
        try:
            import yaml

            v = ((yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("scene") or {}).get("voxel_m")
            if v:
                return float(v)
        except Exception as e:  # a broken config must not stop the export
            log.debug("usd export: config.yaml: %s", e)
    return default


# ------------------------------------------------------------------------------------------ helpers
def label_color(label: str) -> tuple[float, float, float]:
    """A stable, distinct colour per object label (same label -> same colour in every export)."""
    fixed = {"wall": (0.62, 0.62, 0.64), "room": (0.8, 0.8, 0.8), "floor": (0.5, 0.5, 0.5)}
    if label in fixed:
        return fixed[label]
    h = (zlib.crc32(label.encode()) % 360) / 360.0
    return colorsys.hsv_to_rgb(h, 0.55, 0.85)


def _hex_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def _reba_rgb(reba) -> tuple[float, float, float]:
    from .insights import diverging_rgb, reba_to_v

    if reba is None or not math.isfinite(float(reba)):
        return (0.7, 0.7, 0.7)
    return tuple(c / 255.0 for c in diverging_rgb(reba_to_v(float(reba)), "light"))


def _finite(*v) -> bool:
    try:
        return all(math.isfinite(float(x)) for x in v)
    except (TypeError, ValueError):
        return False


def _box_mesh(centers: np.ndarray, size: tuple[float, float, float]) -> tuple[np.ndarray, list, list]:
    """One mesh of axis-aligned boxes (8 vertices, 6 quads each) at ``centers`` (N,3)."""
    sx, sy, sz = (s / 2 for s in size)
    corners = np.array(
        [[x, y, z] for z in (-sz, sz) for y in (-sy, sy) for x in (-sx, sx)], np.float32
    )  # 0..3 bottom, 4..7 top
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    n = len(centers)
    pts = (centers[:, None, :] + corners[None, :, :]).reshape(-1, 3)
    idx = (np.arange(n)[:, None, None] * 8 + np.array(quads)[None]).reshape(-1)
    return pts, [4] * (6 * n), idx.tolist()


# ------------------------------------------------------------------------------------------ export
def export_usd(
    session_dir: str | Path,
    out: str | Path | None = None,
    usdz: bool = False,
    voxel: float | None = None,
) -> dict:
    """Build the session's USD stage. Returns a summary (output path and what went in)."""
    from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdUtils, Vt

    session_dir = Path(session_dir)
    sc = session_dir / "scene"
    if out is None:
        out = sc / ("scene.usdz" if usdz else "scene.usda")
    out = Path(out)
    usdz = usdz or out.suffix == ".usdz"
    out.parent.mkdir(parents=True, exist_ok=True)

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    stage.GetRootLayer().documentation = f"stretch-posture-coach session {session_dir.name}"
    summary: dict = {"session": session_dir.name}

    def color(gprim, rgb, opacity: float | None = None) -> None:
        gprim.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
        if opacity is not None:
            gprim.CreateDisplayOpacityAttr([float(opacity)])

    def custom(prim, name: str, type_, value) -> None:
        prim.CreateAttribute(name, type_, custom=True).Set(value)

    # ---- voxel map
    ply = sc / "scene.ply"
    if ply.exists():
        try:
            xyz, rgb = read_ply(ply)
        except (OSError, ValueError, KeyError) as e:
            log.warning("usd export: %s", e)
            xyz = np.zeros((0, 3), np.float32)
            rgb = np.zeros((0, 3), np.uint8)
        ok = np.isfinite(xyz).all(1)
        xyz, rgb = xyz[ok], rgb[ok]
        if len(xyz):
            v = float(voxel or _voxel_size(session_dir))
            pts = UsdGeom.Points.Define(stage, "/World/Map/Voxels")
            pts.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(xyz))
            pts.CreateWidthsAttr([v])
            pts.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            pv = UsdGeom.PrimvarsAPI(pts).CreatePrimvar(
                "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
            )
            pv.Set(Vt.Vec3fArray.FromNumpy(rgb.astype(np.float32) / 255.0))
            lo, hi = xyz.min(0) - v / 2, xyz.max(0) + v / 2
            pts.CreateExtentAttr([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])
            custom(pts.GetPrim(), "map:voxel_m", Sdf.ValueTypeNames.Float, v)
        summary["voxels"] = int(len(xyz))
    else:
        log.info("usd export: no scene/scene.ply (run `posture-coach scene build` first) - voxel map skipped")

    # ---- lidar occupancy grid
    occ_meta = _read_json(sc / "occupancy.json")
    occ_png = sc / "occupancy.png"
    if occ_meta and occ_png.exists():
        import cv2

        img = cv2.imread(str(occ_png), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            res = float(occ_meta.get("res", 0.05))
            ox, oy = (float(x) for x in occ_meta.get("origin", (0.0, 0.0)))
            rows, cols = np.nonzero(img < 64)  # 0 = occupied, 128 = unknown, 255 = free; row 0 = min y
            if len(rows) > MAX_OCC_CELLS:
                keep = np.linspace(0, len(rows) - 1, MAX_OCC_CELLS).astype(int)
                rows, cols = rows[keep], cols[keep]
            if len(rows):
                c = np.column_stack(
                    [ox + (cols + 0.5) * res, oy + (rows + 0.5) * res, np.full(len(rows), OCC_WALL_H / 2)]
                ).astype(np.float32)
                p, counts, idx = _box_mesh(c, (res, res, OCC_WALL_H))
                m = UsdGeom.Mesh.Define(stage, "/World/Map/Occupancy")
                m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p))
                m.CreateFaceVertexCountsAttr(counts)
                m.CreateFaceVertexIndicesAttr(idx)
                m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                color(m, (0.35, 0.38, 0.45), 0.35)
                custom(m.GetPrim(), "map:resolution_m", Sdf.ValueTypeNames.Float, res)
            summary["occupied_cells"] = int(len(rows))

    # ---- scene graph
    graph = _read_json(sc / "scene_graph.json") or _read_json(sc / "scene_graph_live.json")
    paths: dict[str, str] = {}
    n_obj = n_ev = n_rel = 0
    if graph:
        try:
            from pxr import UsdSemantics
        except ImportError:  # older OpenUSD: the semantic:* attributes are still written
            UsdSemantics = None
        for node in graph.get("nodes", []):
            layer, label, nid = node.get("layer"), str(node.get("label", "")), str(node.get("id", ""))
            ctr = node.get("center") or [0.0, 0.0, 0.0]
            if len(ctr) < 3 or not _finite(*ctr[:3]):
                continue
            name = Tf.MakeValidIdentifier(nid or label or "node")
            if layer in ("object", "room"):
                size = node.get("size") or [0.1, 0.1, 0.1]
                if len(size) < 3 or not _finite(*size[:3]):
                    continue
                path = "/World/Room" if layer == "room" else f"/World/Objects/{name}"
                cube = UsdGeom.Cube.Define(stage, path)
                cube.CreateSizeAttr(1.0)
                cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, ctr[:3])))
                cube.AddRotateZOp().Set(math.degrees(float(node.get("yaw", 0.0) or 0.0)))
                cube.AddScaleOp().Set(Gf.Vec3f(*(max(float(s), 1e-3) for s in size[:3])))
                if layer == "room":
                    cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
                    color(cube, label_color("room"), 0.05)
                else:
                    color(cube, label_color(label), 0.6)
                    custom(
                        cube.GetPrim(),
                        "semantic:top_m",
                        Sdf.ValueTypeNames.Float,
                        float(node.get("top", 0.0)),
                    )
                    n_obj += 1
            elif layer == "event":
                path = f"/World/Events/{name}"
                s = UsdGeom.Sphere.Define(stage, path)
                s.CreateRadiusAttr(0.12)
                s.AddTranslateOp().Set(Gf.Vec3d(*map(float, ctr[:3])))
                color(s, (0.9, 0.2, 0.2) if "alarm" in label else (0.95, 0.65, 0.15))
                a = node.get("attrs") or {}
                if a.get("title"):
                    custom(s.GetPrim(), "event:title", Sdf.ValueTypeNames.String, str(a["title"]))
                if _finite(a.get("t")):
                    custom(s.GetPrim(), "event:wall_time", Sdf.ValueTypeNames.Double, float(a["t"]))
                n_ev += 1
            else:  # agent nodes (person / robot): the animated prims below come from the track instead
                continue
            prim = stage.GetPrimAtPath(path)
            custom(prim, "semantic:id", Sdf.ValueTypeNames.String, nid)
            custom(prim, "semantic:label", Sdf.ValueTypeNames.String, label)
            custom(prim, "semantic:layer", Sdf.ValueTypeNames.String, str(layer))
            if node.get("attrs"):
                custom(
                    prim, "semantic:attrs", Sdf.ValueTypeNames.String, json.dumps(node["attrs"], default=str)
                )
            if node.get("votes"):
                custom(prim, "semantic:votes", Sdf.ValueTypeNames.String, json.dumps(node["votes"]))
            if UsdSemantics is not None and label:
                UsdSemantics.LabelsAPI.Apply(prim, "class").CreateLabelsAttr([label])
            paths[nid] = path
        for e in graph.get("edges", []):
            src, dst = paths.get(str(e.get("src"))), paths.get(str(e.get("dst")))
            if not src or not dst:
                continue  # an edge to the person / robot node or to a node that was skipped
            rel = Tf.MakeValidIdentifier(str(e.get("rel", "related")))
            stage.GetPrimAtPath(src).CreateRelationship(f"relations:{rel}", custom=True).AddTarget(dst)
            n_rel += 1
        summary.update(objects=n_obj, events=n_ev, relations=n_rel)

    # ---- person and robot over the session
    from .insights import load_track

    track = [r for r in load_track(session_dir) if _finite(r.get("wall"))]
    if len(track) > MAX_TRACK_SAMPLES:
        step = math.ceil(len(track) / MAX_TRACK_SAMPLES)
        track = track[::step]
    person = [r for r in track if _finite(r.get("x"), r.get("y"), r.get("z"))]
    robot = [
        r
        for r in track
        if isinstance(r.get("robot"), list) and len(r["robot"]) >= 3 and _finite(*r["robot"][:3])
    ]
    w0 = track[0]["wall"] if track else 0.0

    def tc(r) -> Usd.TimeCode:
        return Usd.TimeCode(round((float(r["wall"]) - w0) * TCPS, 1))

    if track:
        stage.SetTimeCodesPerSecond(TCPS)
        stage.SetFramesPerSecond(TCPS)
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(max(1.0, tc(track[-1]).GetValue()))
        custom(world.GetPrim(), "session:start_wall_time", Sdf.ValueTypeNames.Double, float(w0))

    def curve(path: str, xyz: np.ndarray, rgb: list | None, width: float) -> None:
        c = UsdGeom.BasisCurves.Define(stage, path)
        c.CreateTypeAttr(UsdGeom.Tokens.linear)
        c.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(xyz.astype(np.float32)))
        c.CreateCurveVertexCountsAttr([len(xyz)])
        c.CreateWidthsAttr([width])
        c.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        if rgb is not None:
            pv = UsdGeom.PrimvarsAPI(c).CreatePrimvar(
                "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
            )
            pv.Set([Gf.Vec3f(*x) for x in rgb])

    if len(person) >= 1:
        p = UsdGeom.Xform.Define(stage, "/World/Person")
        t_op = p.AddTranslateOp()
        body = UsdGeom.Sphere.Define(stage, "/World/Person/Torso")
        body.CreateRadiusAttr(0.15)
        col = body.CreateDisplayColorAttr()
        prim = p.GetPrim()
        reba_a = prim.CreateAttribute("posture:reba", Sdf.ValueTypeNames.Float, custom=True)
        rula_a = prim.CreateAttribute("posture:rula", Sdf.ValueTypeNames.Float, custom=True)
        post_a = prim.CreateAttribute("posture:label", Sdf.ValueTypeNames.String, custom=True)
        for r in person:
            t = tc(r)
            t_op.Set(Gf.Vec3d(float(r["x"]), float(r["y"]), float(r["z"])), t)
            col.Set([Gf.Vec3f(*_reba_rgb(r.get("reba")))], t)
            if _finite(r.get("reba")):
                reba_a.Set(float(r["reba"]), t)
            if _finite(r.get("rula")):
                rula_a.Set(float(r["rula"]), t)
            if r.get("posture"):
                post_a.Set(str(r["posture"]), t)
        if len(person) >= 2:
            xyz = np.array([[r["x"], r["y"], r["z"]] for r in person], float)
            curve("/World/Paths/Person", xyz, [_reba_rgb(r.get("reba")) for r in person], 0.03)
    summary["person_samples"] = len(person)

    if robot or track:
        from .body import POSES, StretchBody

        rb = UsdGeom.Xform.Define(stage, "/World/Robot")
        for i, b in enumerate(StretchBody().shapes(POSES["stow"])):
            bp = f"/World/Robot/{Tf.MakeValidIdentifier(getattr(b, 'name', f'part_{i}'))}"
            cube = UsdGeom.Cube.Define(stage, bp)
            cube.CreateSizeAttr(1.0)
            cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, b.center)))
            cube.AddRotateZOp().Set(math.degrees(float(getattr(b, "yaw", 0.0) or 0.0)))
            cube.AddScaleOp().Set(Gf.Vec3f(*(max(float(s), 1e-3) for s in b.size)))
            color(cube, _hex_rgb(getattr(b, "color", "#9aa0aa") or "#9aa0aa"))
        custom(
            rb.GetPrim(), "robot:model", Sdf.ValueTypeNames.String, "Hello Robot Stretch 3 (body-model boxes)"
        )
        if robot:
            t_op, r_op = rb.AddTranslateOp(), rb.AddRotateZOp()
            for r in robot:
                x, y, th = (float(v) for v in r["robot"][:3])
                t = tc(r)
                t_op.Set(Gf.Vec3d(x, y, 0.0), t)
                r_op.Set(math.degrees(th), t)
            if len(robot) >= 2:
                xyz = np.array([[r["robot"][0], r["robot"][1], 0.02] for r in robot], float)
                curve("/World/Paths/Robot", xyz, None, 0.02)
                UsdGeom.Gprim(stage.GetPrimAtPath("/World/Paths/Robot")).CreateDisplayColorAttr(
                    [Gf.Vec3f(0.2, 0.45, 0.9)]
                )
    summary["robot_samples"] = len(robot)

    # ---- posture heat map (mean REBA per floor cell)
    if person:
        from .insights import session_heat

        heat = session_heat(person, 0.25, "light")
        cells = heat.get("cells", [])
        if cells:
            half = float(heat.get("cell", 0.25)) / 2
            pts, counts, idx, cols, rebas = [], [], [], [], []
            for k, c in enumerate(cells):
                x, y = float(c["x"]), float(c["y"])
                pts += [
                    (x - half, y - half, 0.01),
                    (x + half, y - half, 0.01),
                    (x + half, y + half, 0.01),
                    (x - half, y + half, 0.01),
                ]
                counts.append(4)
                idx += [4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 3]
                cols.append(Gf.Vec3f(*_hex_rgb(c["color"])))
                rebas.append(float(c["reba"]))
            m = UsdGeom.Mesh.Define(stage, "/World/Analysis/PostureHeat")
            m.CreatePointsAttr([Gf.Vec3f(*p_) for p_ in pts])
            m.CreateFaceVertexCountsAttr(counts)
            m.CreateFaceVertexIndicesAttr(idx)
            m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            pv = UsdGeom.PrimvarsAPI(m)
            pv.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.uniform).Set(
                cols
            )
            pv.CreatePrimvar("displayOpacity", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.constant).Set(
                [0.7]
            )
            pv.CreatePrimvar("reba", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.uniform).Set(rebas)
        summary["heat_cells"] = len(cells)

    # ---- write
    if usdz:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "scene.usdc"
            stage.GetRootLayer().Export(str(src))
            if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(src)), str(out)):
                raise RuntimeError(f"could not write {out}")
    elif not stage.GetRootLayer().Export(str(out)):
        raise RuntimeError(f"could not write {out}")
    summary["path"] = str(out)
    log.info("usd export: %s", summary)
    return summary
