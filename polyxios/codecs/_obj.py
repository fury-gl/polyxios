from collections import Counter
import re
import warnings

import numpy as np

from polyxios._element_types import ELEMENT_TYPES
from polyxios._faces import report_flattened_faces
from polyxios._io import (
    Source,
    is_buffer,
    is_text_handle,
    read_bytes,
    read_text,
    source_name,
    write_text,
)
from polyxios._tags import member_values
from polyxios._types import PolyData
from polyxios.exceptions import LazyReadError

try:
    from polyxios.codecs import _obj_parse as parser
except ImportError:  # pragma: no cover - the compiled module is optional
    from polyxios.codecs import _obj_parse_fallback as parser

EXTENSION: str = ".obj"

_LONE_RETURN = re.compile(r"\r(?!\n)")


def read(path: Source, *, lazy: bool = False, split_seams: bool = False) -> PolyData:
    """Parse an OBJ file and return a PolyData.

    Parameters
    ----------
    path
        Path to the .obj file.
    lazy
        Not supported for OBJ - raises LazyReadError.
    split_seams
        Give a vertex its own copy for each distinct texture coordinate and
        normal its corners name, so a seam keeps both of its texture
        coordinates and a hard edge both of its normals. The mesh gains a
        vertex per extra pairing and loses none; a file whose corners agree
        reads exactly as it does without this.

    Returns
    -------
    PolyData
        Parsed mesh data. ``vn`` and ``vt`` records land in ``vertex_attrs``
        as ``normals`` and ``texcoords``.

    Raises
    ------
    LazyReadError
        Always, if lazy=True.
    CodecError
        On a face index naming a vertex, texture coordinate or normal the
        file has not declared, or on a ``v``, ``vn`` or ``vt`` record that
        does not carry the components its directive needs.

    Notes
    -----
    OBJ indexes normals and texture coordinates **per face corner**, so a
    file may hold more of either than it holds vertices - a cube with a
    seam has two texture coordinates for one corner. polyxios stores one
    value per vertex, so a corner assigns to its vertex and a vertex named
    twice with different values keeps the last, which is warned about.
    ``split_seams`` is the way to keep both: the vertex is copied once per
    distinct pairing its corners name, which is what a renderer wants and
    what changes the vertex count.

    A negative index counts back from what the file has declared so far, as
    the format defines; ``f -3 -2 -1`` is the last three vertices.

    A ``vt`` record may carry a third component, the depth of a volumetric
    texture. ``texcoords`` holds the two a surface uses, and the third is
    dropped.
    """
    if lazy:
        raise LazyReadError("OBJ format does not support lazy reads (ASCII only).")

    source = source_name(path)
    if is_buffer(path) and is_text_handle(path):
        # A str stream ends a line at "\n" only, so a bare "\r" stays inside
        # its line as the whitespace it is; the parsers end a line at it.
        text = _LONE_RETURN.sub(" ", read_text(path))
        data = text.encode("utf-8", "replace")
    else:
        data = read_bytes(path)
    (
        vertices,
        normals,
        texcoords,
        connectivity,
        offsets,
        corner_texcoords,
        corner_normals,
        events,
        dropped,
    ) = parser.parse_obj(data, source)

    if dropped:
        named = ", ".join(f"'{tag}' ({n})" for tag, n in sorted(dropped.items()))
        warnings.warn(
            f".obj: '{source}' carries {named} record(s), which name geometry"
            " this codec has no element for; they were dropped.",
            stacklevel=3,
        )

    n_source = len(vertices)
    if n_source == 0:
        return PolyData(
            vertices=np.zeros((0, 3), dtype=np.float64),
            connectivity=np.array([], dtype=np.int32),
            offsets=np.array([0], dtype=np.int32),
            element_types=np.array([], dtype=np.uint8),
        )

    origin: np.ndarray | None = None
    if split_seams:
        vertices, connectivity, origin = _split_corners(
            vertices, connectivity, corner_texcoords, corner_normals
        )

    counts = np.diff(offsets)
    element_types = np.full(len(counts), ELEMENT_TYPES["polygon"], dtype=np.uint8)
    element_types[counts == 3] = ELEMENT_TYPES["triangle"]
    element_types[counts == 4] = ELEMENT_TYPES["quad"]

    vertex_attrs: dict[str, np.ndarray] = {}
    folded = (
        ("normals", normals, corner_normals, "normal"),
        ("texcoords", texcoords, corner_texcoords, "texture coordinate"),
    )
    for key, records, corner_index, what in folded:
        if len(records) == 0:
            continue
        # _per_vertex gives up on records it cannot line up with the
        # vertices; an attribute that is not there is what a caller can
        # handle, a None sitting where an array belongs is not.
        array = _per_vertex(
            records,
            connectivity,
            corner_index,
            n_vertices=len(vertices),
            n_source=n_source,
            origin=origin,
            what=what,
        )
        if array is not None:
            vertex_attrs[key] = array

    materials, element_tags, global_attrs = _directives(events, len(counts))
    element_attrs: dict[str, np.ndarray] = {}
    if materials is not None:
        element_attrs["material"] = materials

    return PolyData(
        vertices=vertices,
        connectivity=connectivity.astype(np.int32, copy=False),
        offsets=offsets.astype(np.int32, copy=False),
        element_types=element_types,
        vertex_attrs=vertex_attrs,
        element_attrs=element_attrs,
        element_tags=element_tags,
        global_attrs=global_attrs,
    )


def write(poly: PolyData, path: Source, **opts: object) -> None:
    """Serialise PolyData to an OBJ file.

    Parameters
    ----------
    poly
        PolyData to write.
    path
        Output file path.
    **opts
        Unused; accepted for API uniformity.

    Notes
    -----
    ``vertex_attrs['normals']`` and ``vertex_attrs['texcoords']`` are written
    as ``vn`` and ``vt`` records, one per vertex, and each face corner names
    the record sharing its vertex index.

    Each ``element_tags`` group becomes a ``g`` directive covering the run of
    faces that carries it. A face in no group is preceded by a bare ``g``, so
    it does not inherit the group of the face above it.

    An ``f`` record is a flat ring of vertices and OBJ has no other shape, so
    an element that is not one - a ``tetra``, a ``quadratic_triangle`` - is
    written as a ring of its nodes in mesh order and reads back as whatever
    that many vertices name: a triangle at three, a quad at four, a polygon
    otherwise. The element it was is not in the file, so it is named in a
    warning rather than lost quietly.
    """
    n_elems = len(poly.element_types)
    # Reported before a byte is written, so a caller reading the warning
    # still has the mesh in hand.
    report_flattened_faces(
        offsets=poly.offsets,
        element_types=poly.element_types,
        face_indices=np.arange(n_elems, dtype=np.int64),
        fmt=".obj",
    )

    lines: list[str] = []

    lines.append("# Written by polyxios")

    global_attrs = poly.global_attrs
    if "object_name" in global_attrs:
        lines.append(f"o {global_attrs['object_name']}")
    if "mtl_file" in global_attrs:
        lines.append(f"mtllib {global_attrs['mtl_file']}")

    lines.extend(f"v {v[0]:.10g} {v[1]:.10g} {v[2]:.10g}" for v in poly.vertices)

    n_verts = len(poly.vertices)

    vn_rows = None
    if "normals" in poly.vertex_attrs:
        vn_rows = _record_rows(
            poly.vertex_attrs["normals"], width=3, n_vertices=n_verts, what="vn"
        )
    if vn_rows is not None:
        lines.extend(f"vn {vn[0]:.10g} {vn[1]:.10g} {vn[2]:.10g}" for vn in vn_rows)

    uv_rows = None
    if "texcoords" in poly.vertex_attrs:
        uv_rows = _record_rows(
            poly.vertex_attrs["texcoords"], width=2, n_vertices=n_verts, what="vt"
        )
    if uv_rows is not None:
        lines.extend(f"vt {row[0]:.10g} {row[1]:.10g}" for row in uv_rows)

    # Build reverse tag map: element_idx - set of group names
    idx_to_groups: dict[int, list[str]] = {}
    for g, idxs in poly.element_tags.items():
        for i in member_values(idxs).tolist():
            idx_to_groups.setdefault(i, []).append(g)

    # A corner names a record only when the record was written; an attribute
    # dropped above must not leave the faces indexing it.
    has_normals = vn_rows is not None
    has_uv = uv_rows is not None
    # Looked up once rather than per face, and only when it names every one
    # of them: a shorter attribute runs off the end partway through the
    # write, leaving a half-written file and an IndexError naming an axis.
    materials = poly.element_attrs.get("material")
    if materials is not None and len(materials) != n_elems:
        warnings.warn(
            f".obj: element attribute 'material' holds {len(materials)}"
            f" value(s) for {n_elems} face(s); not written.",
            stacklevel=3,
        )
        materials = None

    current_groups: list[str] | None = None
    current_material: str | None = None

    for i in range(n_elems):
        start = int(poly.offsets[i])
        end = int(poly.offsets[i + 1])
        face_verts = poly.connectivity[start:end]

        # Emit group changes. A face in no group closes the run with a bare
        # "g": without it the reader would keep the last group active and
        # hand back a tag naming faces the mesh never put in it.
        groups = sorted(idx_to_groups.get(i, []))
        if groups != current_groups and (groups or current_groups):
            lines.append(f"g {' '.join(groups)}" if groups else "g")
            current_groups = groups

        # Emit material changes
        if materials is not None:
            mat = str(materials[i])
            if mat != current_material:
                lines.append(f"usemtl {mat}")
                current_material = mat

        # Emit face (1-based indices). A corner names the uv and the normal
        # stored against its own vertex, which is what makes the file read
        # back into the arrays it was written from.
        corners = (int(vi) + 1 for vi in face_verts)
        if has_normals and has_uv:
            face_str = " ".join(f"{c}/{c}/{c}" for c in corners)
        elif has_normals:
            face_str = " ".join(f"{c}//{c}" for c in corners)
        elif has_uv:
            face_str = " ".join(f"{c}/{c}" for c in corners)
        else:
            face_str = " ".join(str(c) for c in corners)
        lines.append(f"f {face_str}")

    write_text(path, "\n".join(lines) + "\n", encoding="utf-8")


def _record_rows(
    values: object, *, width: int, n_vertices: int, what: str
) -> np.ndarray | None:
    """Shape a vertex attribute into rows an OBJ record can hold.

    Parameters
    ----------
    values
        A ``vertex_attrs`` entry, one row per vertex.
    width
        Components an OBJ record of this kind carries: 3 for ``vn``, 2 for
        ``vt``.
    n_vertices
        Rows the mesh needs: a face corner names the record sharing its own
        vertex index, so a shorter array leaves corners pointing past the
        end of the record list.
    what
        ``'vn'`` or ``'vt'``, for the warning.

    Returns
    -------
    numpy.ndarray or None
        An ``(n_vertices, width)`` array. A row too short is padded with
        zeros rather than indexed past its end, a row too long keeps the
        components the record carries and warns about the rest, and a value
        the format cannot spell - the NaN a reader leaves where no face
        named a record, an infinity - is written as zero: nothing indexes
        those rows, and ``vt nan nan`` is not a record another reader
        takes.

        None when the attribute holds no usable row per vertex, or holds
        something an OBJ record has no way to spell. Writing it anyway would
        emit faces indexing records that are not in the file, which no
        reader can take - this one included.
    """
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        # An attribute of strings or objects is a real thing to be carrying
        # - a label per vertex, say - and a vn record has no way to spell
        # it. Dropping it is the same answer as a wrong shape.
        warnings.warn(
            f".obj: vertex attribute for {what} holds values that are not"
            " numbers; not written.",
            stacklevel=4,
        )
        return None
    # A one-value-per-vertex attribute arrives one-dimensional; read it as a
    # column, which np.atleast_2d would turn into a single row instead.
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.shape[0] != n_vertices:
        warnings.warn(
            f".obj: vertex attribute for {what} has shape {arr.shape}, not one"
            f" row per vertex ({n_vertices}); not written.",
            stacklevel=4,
        )
        return None
    if arr.shape[1] < width:
        arr = np.pad(arr, ((0, 0), (0, width - arr.shape[1])))
    elif arr.shape[1] > width:
        warnings.warn(
            f".obj: vertex attribute for {what} has {arr.shape[1]} components;"
            f" a {what} record carries {width}, so the rest are not written.",
            stacklevel=4,
        )
    return np.nan_to_num(arr[:, :width], nan=0.0, posinf=0.0, neginf=0.0)


def _directives(
    events: list[tuple[int, list[str]]], n_faces: int
) -> tuple[np.ndarray | None, dict[str, np.ndarray], dict[str, object]]:
    """Fold ``g``, ``usemtl``, ``mtllib`` and ``o`` lines into what faces carry.

    Parameters
    ----------
    events
        ``(faces before it, tokens)`` per line, in file order.
    n_faces
        How many faces the file holds.

    Returns
    -------
    tuple
        The material of each face, None when no face has one; the faces each
        group holds; and ``mtl_file`` and ``object_name`` when named.
    """
    mtl_file: str | None = None
    object_name: str | None = None
    # The state in force from the face a line precedes: (first face, groups,
    # material). A bare ``g`` is the way back to no group at all.
    states: list[tuple[int, list[str], str]] = [(0, [], "")]
    for n_before, parts in events:
        directive = parts[0].lower()
        _, groups, material = states[-1]
        if directive == "g":
            states.append((n_before, parts[1:], material))
        elif directive == "usemtl":
            states.append((n_before, groups, parts[1] if len(parts) > 1 else ""))
        elif len(parts) > 1:
            # A bare mtllib or o names nothing, so it leaves what was there.
            if directive == "mtllib":
                mtl_file = " ".join(parts[1:])
            else:
                object_name = " ".join(parts[1:])

    ends = [start for start, _, _ in states[1:]] + [n_faces]
    runs: dict[str, list[np.ndarray]] = {}
    materials: list[str] = []
    lengths: list[int] = []
    for (start, groups, material), end in zip(states, ends, strict=True):
        if end <= start:
            continue
        materials.append(material)
        lengths.append(end - start)
        faces = np.arange(start, end, dtype=np.int32)
        # A group named twice on one line holds each of its faces twice.
        for group, times in Counter(groups).items():
            runs.setdefault(group, []).append(np.repeat(faces, times))

    per_face = (
        np.repeat(np.array(materials, dtype=object), lengths)
        if any(materials)
        else None
    )
    element_tags = {group: np.concatenate(run) for group, run in runs.items()}
    global_attrs: dict[str, object] = {}
    if mtl_file is not None:
        global_attrs["mtl_file"] = mtl_file
    if object_name is not None:
        global_attrs["object_name"] = object_name
    return per_face, element_tags, global_attrs


def _split_corners(
    vertices: np.ndarray,
    connectivity: np.ndarray,
    corner_texcoords: np.ndarray,
    corner_normals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Give a vertex one copy per distinct pair of records its corners name.

    Parameters
    ----------
    vertices
        The ``v`` records, in file order.
    connectivity
        Vertex index per face corner.
    corner_texcoords, corner_normals
        Index into the ``vt`` and ``vn`` records per face corner, -1 where
        the corner named none.

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray, numpy.ndarray or None)
        The vertices with the copies appended, the corners reindexed onto
        them, and the ``v`` record each vertex came from. The originals keep
        the indices they had, so a vertex no face names survives and a file
        whose corners agree comes back unchanged - and comes back with None
        for the map, which is what says nothing was copied.

    Notes
    -----
    A vertex is copied rather than moved: the first corner to name it keeps
    its index and every later pairing takes a fresh one off the end. That
    makes the split a no-op where there is nothing to split, which is what
    lets a caller leave it on for a whole directory of files.
    """
    if len(connectivity) == 0:
        return vertices, connectivity, None

    # Corners that name neither record have nothing to disagree about, and a
    # mesh carrying neither is the common case: settle it before sorting
    # anything.
    max_tex = int(corner_texcoords.max())
    max_nrm = int(corner_normals.max())
    if max_tex < 0 and max_nrm < 0:
        return vertices, connectivity, None

    # The keys below multiply indices, which overflow int32 on a large mesh.
    connectivity = connectivity.astype(np.int64)
    corner_texcoords = corner_texcoords.astype(np.int64)
    corner_normals = corner_normals.astype(np.int64)

    # A corner is identified by (v, vt, vn). Ranking the (vt, vn) pairs first
    # bounds the combined key by len(vertices) * n_corners, which stays inside
    # int64 for any mesh that fits in memory, and sorting one integer column
    # is several times cheaper than a lexsort of three.
    pairs, pair_rank = np.unique(
        (corner_texcoords + 1) * (max_nrm + 2) + (corner_normals + 1),
        return_inverse=True,
    )
    unique, first_occ, inverse = np.unique(
        connectivity * len(pairs) + pair_rank, return_index=True, return_inverse=True
    )

    # The vertex is the key's high digit, so the sorted keys name the vertices
    # in order too and one pass counts the distinct ones. As many pairings as
    # vertices means every vertex was named the same way throughout.
    sorted_vert = unique // len(pairs)
    if len(unique) == 1 + int(np.count_nonzero(np.diff(sorted_vert))):
        return vertices, connectivity, None

    # First-occurrence order, so which copy keeps the original index is the
    # file's own order rather than whatever np.unique sorted them into.
    order = np.argsort(first_occ)
    named = sorted_vert[order]
    _, firsts = np.unique(named, return_index=True)
    keeps = np.zeros(len(named), dtype=bool)
    keeps[firsts] = True

    n_source = len(vertices)
    ordered_id = np.empty(len(named), dtype=np.int64)
    ordered_id[keeps] = named[keeps]
    extra = ~keeps
    copied = named[extra]
    ordered_id[extra] = n_source + np.arange(len(copied), dtype=np.int64)

    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order), dtype=np.int64)
    corner_id = ordered_id[rank][inverse]

    split_vertices = np.concatenate((vertices, vertices[copied]))
    origin = np.concatenate((np.arange(n_source, dtype=np.int64), copied))
    return split_vertices, corner_id, origin


def _per_vertex(
    records: np.ndarray,
    connectivity: np.ndarray,
    corner_index: np.ndarray,
    *,
    n_vertices: int,
    n_source: int,
    origin: np.ndarray | None,
    what: str,
) -> np.ndarray | None:
    """Fold per-corner OBJ records into one value per vertex.

    Parameters
    ----------
    records
        The ``vt`` or ``vn`` records, in file order.
    connectivity
        Vertex index per face corner.
    corner_index
        Index into ``records`` per face corner, -1 where the corner named
        none.
    n_vertices
        How many vertices the mesh has.
    n_source
        How many ``v`` records the file held, which is what records nothing
        indexes have to line up with; the same as ``n_vertices`` unless
        ``split_seams`` copied a vertex.
    origin
        The ``v`` record each vertex came from, None when none was copied.
        Records nothing indexes are gathered through it, so a copy carries
        what the vertex it came from carries.
    what
        'texture coordinate' or 'normal', for the warning.

    Returns
    -------
    numpy.ndarray or None
        One row per vertex, NaN where no corner named a value. None when the
        file declares records that nothing indexes and that cannot be paired
        with the vertices one for one either - there is no honest way to
        line them up, and inventing one is how a mesh ends up with someone
        else's texture.
    """
    keeps = corner_index >= 0

    if not keeps.any():
        # Records nothing indexes are matched against the file's own vertex
        # count: the copies a split made are not records the file declared,
        # and pairing them off one for one would line the array up with a
        # count the file never wrote.
        if len(records) != n_source:
            warnings.warn(
                f".obj: {len(records)} {what}(s) for {n_source} vertices and no"
                f" face indexes them, so they cannot be matched up; dropped.",
                stacklevel=4,
            )
            return None
        return records if origin is None else records[origin]

    corners = connectivity[keeps]
    rows = records[corner_index[keeps]]

    out = np.full((n_vertices, records.shape[1]), np.nan, dtype=np.float64)
    # Duplicate indices resolve in order, so the last corner to name a
    # vertex is the one whose value stays - which is the rule this documents.
    out[corners] = rows

    # A vertex named twice with the same value is not a conflict, so the
    # question is whether what survived is what each corner asked for. NaN
    # never equals itself, and a record may legitimately hold one.
    final = out[corners]
    differs = final != rows
    if bool(np.any(differs & ~(np.isnan(final) & np.isnan(rows)))):
        warnings.warn(
            f".obj: a vertex is given more than one {what}, which a per-vertex"
            " array cannot hold; the last one written wins. Pass"
            " split_seams=True to keep them all.",
            stacklevel=4,
        )
    return out
