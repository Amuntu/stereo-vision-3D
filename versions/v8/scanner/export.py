"""Export a reconstructed model - with its COLOURS - to CAD / graphics / 3D-printing formats.

  GLB   glTF 2.0 binary, TEXTURED (photo atlas + material), metres, Y up  - Windows 3D Viewer,
        Blender, PowerPoint, web, AR: looks the same everywhere
  OBJ   .zip: OBJ + MTL + texture.png (textured), millimetres          - Blender, Maya, MeshLab...
  PLY   binary, per-vertex colours, millimetres                         - MeshLab, CloudCompare
  3MF   per-vertex colours (3MF Materials extension), millimetres       - Windows 3D Viewer,
        PrusaSlicer, Bambu Studio, Cura (colour 3D printing)
  STEP  AP214 faceted solid, every face coloured (STYLED_ITEM), mm        - SolidWorks, Fusion, FreeCAD
  STL   binary, mm; per-face colour in the attribute bytes (VisCAM/SolidView convention). The STL
        standard itself has no colour: most programs show it grey -> use 3MF/GLB/OBJ for colour.

Dependency-free writers (numpy; open3d only to read/decimate). The textured formats use
textured.npz + texture.png written by the reconstruction next to mesh.ply; older scans fall
back to vertex colours.
"""
from __future__ import annotations

import io
import json
import struct
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

FORMATS = {"glb": "glTF binary, textured (m)", "obj": "OBJ + MTL + texture (zip, mm)", "ply": "PLY colours (mm)",
           "3mf": "3MF colours (mm)", "step": "STEP AP214 coloured solid (mm)", "stl": "STL (mm)"}
STEP_DETAIL = {"fast": 20_000, "standard": 50_000, "detailed": 150_000}


# ============================================================================= loading
def load_mesh(path) -> o3d.geometry.TriangleMesh:
    m = o3d.io.read_triangle_mesh(str(path))
    if not len(m.triangles):
        raise ValueError(f"no triangles in {path}")
    m.remove_duplicated_vertices()
    m.remove_degenerate_triangles()
    m.compute_vertex_normals()
    return m


def load_textured(folder):
    """(V, F, uv (n,3,2) v-down, image RGB) or None."""
    folder = Path(folder)
    f, t = folder / "textured.npz", folder / "texture.png"
    if not (f.exists() and t.exists()):
        return None
    d = np.load(f)
    img = cv2.imread(str(t), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return d["vertices"].astype(np.float64), d["faces"].astype(np.int64), d["uv"].astype(np.float64), img[:, :, ::-1]


def decimate(mesh, max_faces: int):
    if max_faces and len(mesh.triangles) > max_faces:
        cols = mesh.has_vertex_colors()
        mesh = mesh.simplify_quadric_decimation(int(max_faces))
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_vertices()
        if not cols:
            mesh.vertex_colors = o3d.utility.Vector3dVector()
        mesh.compute_vertex_normals()
    return mesh


def _face_colours(mesh):
    C = np.asarray(mesh.vertex_colors)
    F = np.asarray(mesh.triangles)
    if not len(C):
        return np.full((len(F), 3), 0.7)
    return C[F].mean(1)


def _vertex_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for c in range(3):
        np.add.at(N, F[:, c], n)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


# ============================================================================= STL
def write_stl(mesh, path):
    V = np.asarray(mesh.vertices, np.float32)
    F = np.asarray(mesh.triangles, np.int64)
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(F), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    c = np.clip(np.round(_face_colours(mesh) * 31), 0, 31).astype(np.uint16)
    rec["a"] = 0x8000 | (c[:, 0] << 10) | (c[:, 1] << 5) | c[:, 2]       # VisCAM/SolidView 15-bit colour
    with open(path, "wb") as f:
        f.write(b"STEREO//SCAN binary STL, units mm, per-face colour (VisCAM)".ljust(80, b" "))
        f.write(struct.pack("<I", len(F)))
        f.write(rec.tobytes())


# ============================================================================= GLB
def write_glb(path, V, F, N, colors=None, uv=None, image=None, scale=0.001):
    """glTF 2.0 binary. glTF: metres, +Y up -> (x, y, z)mm -> (x, z, -y)m.
    Textured: uv per vertex (0..1, v down) + image (RGB uint8) embedded as JPEG."""
    P = np.column_stack([V[:, 0], V[:, 2], -V[:, 1]]).astype(np.float32) * scale
    Nn = np.column_stack([N[:, 0], N[:, 2], -N[:, 1]]).astype(np.float32)
    blobs, views, accs = [], [], []

    def add(arr, target=None, comp=5126, typ="VEC3", minmax=False):
        off = sum(len(b) for b in blobs)
        b = arr.tobytes()
        b += b"\0" * ((4 - len(b) % 4) % 4)
        blobs.append(b)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": arr.nbytes}
        if target:
            bv["target"] = target
        views.append(bv)
        if typ is None:
            return len(views) - 1
        acc = {"bufferView": len(views) - 1, "componentType": comp, "count": int(len(arr)), "type": typ}
        if minmax:
            acc["min"], acc["max"] = arr.min(0).tolist(), arr.max(0).tolist()
        accs.append(acc)
        return len(accs) - 1

    attrs = {"POSITION": add(P, 34962, minmax=True), "NORMAL": add(Nn, 34962)}
    material = {"name": "scan", "doubleSided": False,
                "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.85}}
    extra = {}
    if uv is not None and image is not None:
        attrs["TEXCOORD_0"] = add(uv.astype(np.float32), 34962, typ="VEC2")
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])
        bv_img = add(np.frombuffer(jpg.tobytes(), np.uint8), typ=None)
        extra = {"images": [{"bufferView": bv_img, "mimeType": "image/jpeg", "name": "scan_texture"}],
                 "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
                 "textures": [{"source": 0, "sampler": 0}]}
        material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0, "texCoord": 0}
    elif colors is not None:
        attrs["COLOR_0"] = add(np.asarray(colors, np.float32), 34962)
    a_idx = add(F.astype(np.uint32).ravel(), 34963, comp=5125, typ="SCALAR")
    binary = b"".join(blobs)
    gltf = {"asset": {"version": "2.0", "generator": "STEREO//SCAN"},
            "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "scan"}],
            "meshes": [{"name": "scan", "primitives": [{"attributes": attrs, "indices": a_idx, "material": 0}]}],
            "materials": [material], "buffers": [{"byteLength": len(binary)}], "bufferViews": views,
            "accessors": accs, **extra}
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(binary)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(binary), 0x004E4942) + binary)


def _unweld(V, F, uv):
    """Per-corner vertices for a per-triangle texture atlas."""
    Vc = V[F].reshape(-1, 3)
    Nc = _vertex_normals(V, F)[F].reshape(-1, 3)
    return Vc, np.arange(len(Vc)).reshape(-1, 3), Nc, uv.reshape(-1, 2)


# ============================================================================= OBJ (zip)
def write_obj_zip(path, name, V, F, N=None, colors=None, uv=None, image=None):
    lines = [f"# STEREO//SCAN - {name} - units mm", f"mtllib {name}.mtl", f"o {name}"]
    lines += [f"v {x:.4f} {y:.4f} {z:.4f}" + (f" {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" if colors is not None else "")
              for (x, y, z), c in zip(V, colors if colors is not None else [None] * len(V))]
    if N is not None:
        lines += [f"vn {a:.4f} {b:.4f} {c:.4f}" for a, b, c in N]
    files = {}
    if uv is not None:
        lines += [f"vt {u:.6f} {1.0 - v:.6f}" for u, v in uv]               # OBJ: v up
        lines.append("usemtl scan")
        f1 = F + 1
        lines += [f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}" for a, b, c in f1]
        ok, png = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        files[f"{name}_texture.png"] = png.tobytes()
        mtl = f"newmtl scan\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nd 1\nillum 1\nmap_Kd {name}_texture.png\n"
    else:
        lines.append("usemtl scan")
        lines += [f"f {a}//{a} {b}//{b} {c}//{c}" for a, b, c in F + 1]
        mtl = "newmtl scan\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nd 1\nillum 1\n"
    files[f"{name}.obj"] = ("\n".join(lines) + "\n").encode()
    files[f"{name}.mtl"] = mtl.encode()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for fn, data in files.items():
            z.writestr(fn, data)


# ============================================================================= 3MF
def write_3mf(path, V, F, colors):
    """3MF with per-vertex colours (Materials and Properties extension), millimetres, Z up."""
    C = np.clip(np.round(np.asarray(colors) * 255), 0, 255).astype(int)
    out = io.StringIO()
    out.write('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" '
              'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
              'xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02">\n'
              '<metadata name="Application">STEREO//SCAN</metadata>\n<resources>\n<m:colorgroup id="1">\n')
    out.write("".join(f'<m:color color="#{r:02X}{g:02X}{b:02X}"/>\n' for r, g, b in C))
    out.write('</m:colorgroup>\n<object id="2" type="model" pid="1" pindex="0"><mesh>\n<vertices>\n')
    out.write("".join(f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>\n' for x, y, z in V))
    out.write("</vertices>\n<triangles>\n")
    out.write("".join(f'<triangle v1="{a}" v2="{b}" v3="{c}" pid="1" p1="{a}" p2="{b}" p3="{c}"/>\n' for a, b, c in F))
    out.write('</triangles>\n</mesh></object>\n</resources>\n<build><item objectid="2"/></build>\n</model>\n')
    ct = ('<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/'
          'content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
          'relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.'
          '3dmanufacturing-3dmodel+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/'
            '2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.'
            'com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", out.getvalue())


# ============================================================================= STEP
def write_step(mesh, path, name="scan", colour=True, palette_levels=16):
    """ISO 10303-21, AP214, faceted B-rep (closed shell of planar triangular faces), every face
    coloured with STYLED_ITEMs (colours quantised to a palette to keep the file small).
    Opens as a coloured solid body in SolidWorks / Fusion 360 / FreeCAD."""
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
    if colour and mesh.has_vertex_colors():
        q = np.clip(np.round(_face_colours(mesh) * (palette_levels - 1)), 0, palette_levels - 1).astype(int)
        keys, inv = np.unique(q, axis=0, return_inverse=True)
        styles = []
        for r, g, b in keys / (palette_levels - 1):
            col = ent(f"COLOUR_RGB('',{r:.4f},{g:.4f},{b:.4f})")
            fac = ent(f"FILL_AREA_STYLE_COLOUR('',#{col})")
            fas = ent(f"FILL_AREA_STYLE('',(#{fac}))")
            ssfa = ent(f"SURFACE_STYLE_FILL_AREA(#{fas})")
            sss = ent(f"SURFACE_SIDE_STYLE('',(#{ssfa}))")
            ssu = ent(f"SURFACE_STYLE_USAGE(.BOTH.,#{sss})")
            styles.append(ent(f"PRESENTATION_STYLE_ASSIGNMENT((#{ssu}))"))
        items = [ent(f"STYLED_ITEM('color',(#{styles[i]}),#{f})") for f, i in zip(faces, np.ravel(inv))]
        ent("MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION('',(" + ",".join(f"#{i}" for i in items) +
            f"),#{ctx})")
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    header = ("ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('STEREO//SCAN faceted scan model'),'2;1');\n"
              f"FILE_NAME('{Path(path).name}','{stamp}',(''),(''),'STEREO//SCAN','STEREO//SCAN','');\n"
              "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n")
    with open(path, "w", encoding="ascii") as f:
        f.write(header)
        f.write("\n".join(lines))
        f.write("\nENDSEC;\nEND-ISO-10303-21;\n")


# ============================================================================= dispatcher
def export(mesh_path, fmt: str, out_dir, step_max_faces=None, name=None, step_detail="standard",
           max_faces=None) -> Path:
    """Write one format; returns the file path (OBJ: a .zip with obj+mtl+texture)."""
    fmt = fmt.lower().lstrip(".")
    if fmt not in FORMATS:
        raise ValueError(f"unknown format '{fmt}' (choose {', '.join(FORMATS)})")
    mesh_path = Path(mesh_path)
    mesh = load_mesh(mesh_path)
    if max_faces:
        mesh = decimate(mesh, int(max_faces))
    name = (name or mesh_path.parent.name).replace("'", "").replace(" ", "_")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tex = load_textured(mesh_path.parent) if mesh_path.name == "mesh.ply" else None
    if fmt == "stl":
        path = out / f"{name}.stl"
        write_stl(mesh, path)
    elif fmt == "glb":
        path = out / f"{name}.glb"
        if tex is not None:
            V, F, uv, img = tex
            Vc, Fc, Nc, uvc = _unweld(V, F, uv)
            write_glb(path, Vc, Fc, Nc, uv=uvc, image=img)
        else:
            write_glb(path, np.asarray(mesh.vertices), np.asarray(mesh.triangles), np.asarray(mesh.vertex_normals),
                      colors=np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None)
    elif fmt == "obj":
        path = out / f"{name}_obj.zip"
        if tex is not None:
            V, F, uv, img = tex
            Vc, Fc, Nc, uvc = _unweld(V, F, uv)
            write_obj_zip(path, name, Vc, Fc, Nc, uv=uvc, image=img)
        else:
            write_obj_zip(path, name, np.asarray(mesh.vertices), np.asarray(mesh.triangles),
                          np.asarray(mesh.vertex_normals),
                          colors=np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None)
    elif fmt == "ply":
        path = out / f"{name}.ply"
        o3d.io.write_triangle_mesh(str(path), mesh, write_ascii=False, write_vertex_colors=True)
    elif fmt == "3mf":
        path = out / f"{name}.3mf"
        C = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else np.full((len(mesh.vertices), 3), 0.7)
        write_3mf(path, np.asarray(mesh.vertices), np.asarray(mesh.triangles), C)
    else:                                                     # step
        faces = int(step_max_faces or STEP_DETAIL.get(str(step_detail), 50_000))
        path = out / f"{name}.step"
        write_step(decimate(o3d.geometry.TriangleMesh(mesh), faces), path, name=name)
    return path
