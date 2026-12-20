"""Export a reconstructed model to CAD / graphics formats.

  STL   binary, millimetres, Z up (CAD convention)            - 3D printing, CAD
  STEP  AP214 faceted B-rep solid, millimetres, Z up         - SolidWorks, Fusion, FreeCAD
  GLB   binary glTF 2.0 with vertex colours, metres, Y up     - web, Blender, PowerPoint, AR
  PLY   with vertex colours, millimetres                       - MeshLab, CloudCompare
  OBJ   millimetres                                            - general

All writers are dependency-free (numpy + open3d for reading/decimation only).
"""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np
import open3d as o3d

FORMATS = {"stl": "STL (mm)", "step": "STEP AP214 (mm)", "glb": "glTF binary (m)", "ply": "PLY (mm)", "obj": "OBJ (mm)"}


def load_mesh(path) -> o3d.geometry.TriangleMesh:
    m = o3d.io.read_triangle_mesh(str(path))
    if not len(m.triangles):
        raise ValueError(f"no triangles in {path}")
    m.remove_duplicated_vertices()
    m.remove_degenerate_triangles()
    m.compute_vertex_normals()
    return m


def decimate(mesh, max_faces: int):
    if max_faces and len(mesh.triangles) > max_faces:
        mesh = mesh.simplify_quadric_decimation(int(max_faces))
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_vertices()
        mesh.compute_vertex_normals()
    return mesh


# ----------------------------------------------------------------------------- STL
def write_stl(mesh, path):
    V = np.asarray(mesh.vertices, np.float32)
    F = np.asarray(mesh.triangles, np.int64)
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(F), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as f:
        f.write(b"STEREO//SCAN binary STL, units mm".ljust(80, b" "))
        f.write(struct.pack("<I", len(F)))
        f.write(rec.tobytes())


# ----------------------------------------------------------------------------- GLB
def write_glb(mesh, path, scale=0.001):
    """glTF 2.0 binary. glTF uses metres and +Y up -> (x, y, z)mm -> (x, z, -y)m."""
    V = np.asarray(mesh.vertices, np.float64) * scale
    V = np.column_stack([V[:, 0], V[:, 2], -V[:, 1]]).astype(np.float32)
    mesh.compute_vertex_normals()
    N = np.asarray(mesh.vertex_normals, np.float64)
    N = np.column_stack([N[:, 0], N[:, 2], -N[:, 1]]).astype(np.float32)
    F = np.asarray(mesh.triangles, np.uint32).ravel()
    has_c = mesh.has_vertex_colors()
    C = np.asarray(mesh.vertex_colors, np.float32) if has_c else None
    blobs, views, accs = [], [], []

    def add(arr, target, comp, typ, count, minmax=False):
        off = sum(len(b) for b in blobs)
        b = arr.tobytes()
        b += b"\0" * ((4 - len(b) % 4) % 4)
        blobs.append(b)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": arr.nbytes, "target": target})
        acc = {"bufferView": len(views) - 1, "componentType": comp, "count": count, "type": typ}
        if minmax:
            acc["min"] = arr.min(0).tolist()
            acc["max"] = arr.max(0).tolist()
        accs.append(acc)
        return len(accs) - 1

    a_pos = add(V, 34962, 5126, "VEC3", len(V), True)
    a_nrm = add(N, 34962, 5126, "VEC3", len(N))
    attrs = {"POSITION": a_pos, "NORMAL": a_nrm}
    if has_c:
        attrs["COLOR_0"] = add(C, 34962, 5126, "VEC3", len(C))
    a_idx = add(F, 34963, 5125, "SCALAR", len(F))
    binary = b"".join(blobs)
    gltf = {
        "asset": {"version": "2.0", "generator": "STEREO//SCAN"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "scan"}],
        "meshes": [{"name": "scan", "primitives": [{"attributes": attrs, "indices": a_idx, "material": 0}]}],
        "materials": [{"name": "scan", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1],
                                                                "metallicFactor": 0.0, "roughnessFactor": 0.8}}],
        "buffers": [{"byteLength": len(binary)}], "bufferViews": views, "accessors": accs,
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(binary)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(binary), 0x004E4942) + binary)


# ----------------------------------------------------------------------------- STEP
def write_step(mesh, path, name="scan"):
    """ISO 10303-21, AP214, faceted B-rep (closed shell of planar triangular faces).
    Opens as a solid body in SolidWorks / Fusion 360 / FreeCAD."""
    V = np.asarray(mesh.vertices, np.float64)
    F = np.asarray(mesh.triangles, np.int64)
    lines = []
    nid = [0]

    def ent(text):
        nid[0] += 1
        lines.append(f"#{nid[0]}={text};")
        return nid[0]

    app = ent("APPLICATION_CONTEXT('core data for automotive mechanical design processes')")
    ent(f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app})")
    pctx = ent(f"PRODUCT_CONTEXT('',#{app},'mechanical')")
    prod = ent(f"PRODUCT('{name}','{name}','3D scan',(#{pctx}))")
    pdf = ent(f"PRODUCT_DEFINITION_FORMATION('','',#{prod})")
    pdc = ent(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app},'design')")
    pd = ent(f"PRODUCT_DEFINITION('design','',#{pdf},#{pdc})")
    pds = ent(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")
    ent(f"PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#{prod}))")
    lu = ent("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
    au = ent("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
    su = ent("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")
    unc = ent(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-03),#{lu},'distance_accuracy_value','confusion accuracy')")
    ctx = ent(f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))"
              f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{lu},#{au},#{su}))REPRESENTATION_CONTEXT('Context','3D'))")
    o = ent("CARTESIAN_POINT('',(0.,0.,0.))")
    dz = ent("DIRECTION('',(0.,0.,1.))")
    dx = ent("DIRECTION('',(1.,0.,0.))")
    ax = ent(f"AXIS2_PLACEMENT_3D('',#{o},#{dz},#{dx})")
    pids = [ent(f"CARTESIAN_POINT('',({x:.5f},{y:.5f},{z:.5f}))") for x, y, z in V]
    tri = V[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    ref = tri[:, 1] - tri[:, 0]
    ref /= np.maximum(np.linalg.norm(ref, axis=1, keepdims=True), 1e-12)
    faces = []
    for k, (a, b, c) in enumerate(F):
        # every facet = planar FACE_SURFACE bounded by a POLY_LOOP (ISO 10303-42 faceted B-rep)
        loop = ent(f"POLY_LOOP('',(#{pids[a]},#{pids[b]},#{pids[c]}))")
        bound = ent(f"FACE_OUTER_BOUND('',#{loop},.T.)")
        n_, r_ = nrm[k], ref[k]
        dn = ent(f"DIRECTION('',({n_[0]:.6f},{n_[1]:.6f},{n_[2]:.6f}))")
        dr = ent(f"DIRECTION('',({r_[0]:.6f},{r_[1]:.6f},{r_[2]:.6f}))")
        pl = ent(f"PLANE('',#{ent(f'AXIS2_PLACEMENT_3D({chr(39)}{chr(39)},#{pids[a]},#{dn},#{dr})')})")
        faces.append(ent(f"FACE_SURFACE('',(#{bound}),#{pl},.T.)"))
    shell = ent("CLOSED_SHELL('',(" + ",".join(f"#{f}" for f in faces) + "))")
    brep = ent(f"FACETED_BREP('{name}',#{shell})")
    rep = ent(f"FACETED_BREP_SHAPE_REPRESENTATION('{name}',(#{ax},#{brep}),#{ctx})")
    ent(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep})")
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    header = ("ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('STEREO//SCAN faceted scan model'),'2;1');\n"
              f"FILE_NAME('{Path(path).name}','{stamp}',(''),(''),'STEREO//SCAN','STEREO//SCAN','');\n"
              "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n")
    with open(path, "w", encoding="ascii") as f:
        f.write(header)
        f.write("\n".join(lines))
        f.write("\nENDSEC;\nEND-ISO-10303-21;\n")


# ----------------------------------------------------------------------------- dispatcher
def export(mesh_path, fmt: str, out_dir, step_max_faces=20000, name=None) -> Path:
    fmt = fmt.lower().lstrip(".")
    if fmt not in FORMATS:
        raise ValueError(f"unknown format '{fmt}' (choose {', '.join(FORMATS)})")
    mesh = load_mesh(mesh_path)
    name = name or Path(mesh_path).parent.name
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.{fmt}"
    if fmt == "stl":
        write_stl(mesh, path)
    elif fmt == "glb":
        write_glb(mesh, path)
    elif fmt == "step":
        write_step(decimate(mesh, step_max_faces), path, name=name.replace("'", ""))
    elif fmt == "ply":
        o3d.io.write_triangle_mesh(str(path), mesh)
    elif fmt == "obj":
        o3d.io.write_triangle_mesh(str(path), mesh, write_vertex_colors=False)
    return path
