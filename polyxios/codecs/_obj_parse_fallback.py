"""OBJ record parser in pure Python, the fallback for ``_obj_parse``.

Reads the numeric records of an OBJ file - ``v``, ``vn``, ``vt`` and ``f`` -
into flat arrays, and hands back the lines that change what a face means
(``g``, ``usemtl``, ``mtllib``, ``o``) with the face count they came after.
The compiled module gives the same answer for every file it reads, and hands
any it does not take to this one, which names the line a bad record is on.
"""

from __future__ import annotations

import io

import numpy as np

from polyxios.exceptions import CodecError


def parse_obj(
    data: bytes, source: str
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[tuple[int, list[str]]],
    dict[str, int],
]:
    """Parse the records of an OBJ file.

    Parameters
    ----------
    data
        The file's bytes, read as UTF-8 with undecodable bytes replaced.
    source
        File name, for an error message.

    Returns
    -------
    vertices
        ``(n, 3)`` float64.
    normals
        ``(n, 3)`` float64.
    texcoords
        ``(n, 2)`` float64.
    connectivity
        0-based vertex index per face corner, int64.
    offsets
        Start of each face in ``connectivity``, int64, ending at its length.
    corner_texcoords
        ``vt`` index per corner, int64, -1 where the corner names none.
    corner_normals
        ``vn`` index per corner, int64, -1 where the corner names none.
    events
        ``(faces before it, tokens)`` per ``g``, ``usemtl``, ``mtllib`` and
        ``o`` line.
    dropped
        Count of ``l`` and ``p`` records, by directive.

    Raises
    ------
    CodecError
        If a record carries too few values or a value that is not a number,
        or a face index is not an integer or names a record not yet declared.
    """
    vertices: list[list[float]] = []
    normals: list[list[float]] = []
    texcoords: list[list[float]] = []
    connectivity: list[int] = []
    offsets: list[int] = [0]
    corner_texcoords: list[int] = []
    corner_normals: list[int] = []
    events: list[tuple[int, list[str]]] = []
    dropped: dict[str, int] = {}

    with io.TextIOWrapper(
        io.BytesIO(data), encoding="utf-8", errors="replace"
    ) as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            directive = parts[0].lower()

            if directive == "v":
                vertices.append(
                    _record(parts, width=3, needs=3, source=source, line_no=line_no)
                )

            elif directive == "vn":
                normals.append(
                    _record(parts, width=3, needs=3, source=source, line_no=line_no)
                )

            elif directive == "vt":
                texcoords.append(
                    _record(parts, width=2, needs=1, source=source, line_no=line_no)
                )

            elif directive == "f":
                v_idx, vt_idx, vn_idx = _parse_face(
                    parts[1:],
                    n_vertices=len(vertices),
                    n_texcoords=len(texcoords),
                    n_normals=len(normals),
                    source=source,
                    line_no=line_no,
                )
                connectivity.extend(v_idx)
                corner_texcoords.extend(vt_idx)
                corner_normals.extend(vn_idx)
                offsets.append(offsets[-1] + len(v_idx))

            elif directive in ("g", "usemtl", "mtllib", "o"):
                events.append((len(offsets) - 1, parts))

            elif directive in ("l", "p"):
                dropped[directive] = dropped.get(directive, 0) + 1

    return (
        np.array(vertices, dtype=np.float64).reshape(-1, 3),
        np.array(normals, dtype=np.float64).reshape(-1, 3),
        np.array(texcoords, dtype=np.float64).reshape(-1, 2),
        np.array(connectivity, dtype=np.int64),
        np.array(offsets, dtype=np.int64),
        np.array(corner_texcoords, dtype=np.int64),
        np.array(corner_normals, dtype=np.int64),
        events,
        dropped,
    )


def _record(
    parts: list[str], *, width: int, needs: int, source: str, line_no: int
) -> list[float]:
    """Read a ``v``, ``vn`` or ``vt`` record into a fixed-width row.

    Parameters
    ----------
    parts
        The line's whitespace-separated tokens, directive included.
    width
        Components the row must end up with, so every record of a kind is
        the same width - which is what folding them into a per-vertex array
        needs, and what keeps a ragged file from reaching numpy as a
        broadcast error naming nothing.
    needs
        Components the directive cannot do without. A ``vt`` may carry one
        value and mean zero for the other; a ``v`` carrying two is a
        truncated file, not a point.
    source
        File name, for an error message.
    line_no
        Line the record is on, for an error message.

    Returns
    -------
    list of float
        Exactly ``width`` values, zero-padded when the record carried fewer
        and truncated when it carried more - a ``vt`` may hold a third
        component that a surface has no use for.

    Raises
    ------
    CodecError
        If the record carries fewer than ``needs`` values, or one of them is
        not a number.
    """
    # A well-formed record carries exactly the components its directive
    # spells, so the common line needs neither the padding below nor the
    # slice that feeds it.
    if len(parts) == width + 1:
        try:
            return [float(text) for text in parts[1:]]
        except ValueError:
            pass

    values = parts[1 : width + 1]
    if len(values) < needs:
        raise CodecError(
            f".obj: '{source}' line {line_no}: {parts[0]!r} carries"
            f" {len(parts) - 1} value(s); it needs at least {needs}."
        )
    try:
        row = [float(text) for text in values]
    except ValueError as exc:
        raise CodecError(
            f".obj: '{source}' line {line_no}: {parts[0]!r} carries"
            f" {' '.join(values)!r}, which is not a row of numbers."
        ) from exc
    row.extend([0.0] * (width - len(row)))
    return row


def _resolve_index(
    token: str, *, declared: int, what: str, source: str, line_no: int
) -> int:
    """Turn one OBJ index token into a 0-based index into what it names.

    Parameters
    ----------
    token
        The index as written: 1-based, or negative to count back from the
        last record declared so far.
    declared
        How many records of this kind the file has declared up to this line.
    what
        'vertex', 'texture coordinate' or 'normal', for the error message.
    source
        File name, for the error message.
    line_no
        Line the index is on, for the error message.

    Returns
    -------
    int
        The 0-based index.

    Raises
    ------
    CodecError
        If the token is not an integer, or names a record the file has not
        declared. Left alone it would index a numpy array from the end and
        put a different vertex in the mesh without a word.
    """
    try:
        value = int(token)
    except ValueError as exc:
        raise CodecError(
            f".obj: '{source}' line {line_no}: {what} index {token!r} is not a number."
        ) from exc

    if value == 0:
        raise CodecError(
            f".obj: '{source}' line {line_no}: {what} index 0 is not valid;"
            " the format numbers from 1, and counts back from -1."
        )

    idx = value - 1 if value > 0 else declared + value
    if not 0 <= idx < declared:
        raise CodecError(
            f".obj: '{source}' line {line_no}: {what} index {value} names a"
            f" record the file has not declared ({declared} so far)."
        )
    return idx


def _parse_face(
    tokens: list[str],
    *,
    n_vertices: int,
    n_texcoords: int,
    n_normals: int,
    source: str,
    line_no: int,
) -> tuple[list[int], list[int], list[int]]:
    """Parse OBJ face tokens into 0-based vertex, uv and normal index lists.

    Parameters
    ----------
    tokens
        Face token list after the 'f' directive.
    n_vertices, n_texcoords, n_normals
        How many of each record the file has declared so far, which is what
        a negative index counts back from and what an index is checked
        against.
    source
        File name, for an error message.
    line_no
        Line the face is on, for an error message.

    Returns
    -------
    tuple[list[int], list[int], list[int]]
        (vertex_indices, texcoord_indices, normal_indices), 0-based, with
        -1 where the corner named none.
    """
    v_idx: list[int] = []
    vt_idx: list[int] = []
    vn_idx: list[int] = []

    for tok in tokens:
        parts = tok.split("/")
        n_parts = len(parts)
        # A corner is a plain 1-based index inside what has been declared far
        # more often than it is anything else, and settling that is a digit
        # test and a comparison. Every other shape - negative, zero, not a
        # number, past the end - goes to _resolve_index, which is where the
        # message naming the line lives; a mesh of any size has millions of
        # corners, and the call this saves is most of what reading them cost.
        # The test is isdecimal rather than isdigit: isdigit admits the
        # superscripts, which int() then refuses, and the ValueError that
        # escapes from here names neither the file nor the line.
        token = parts[0]
        value = int(token) if token.isdecimal() else 0
        v_idx.append(
            value - 1
            if 0 < value <= n_vertices
            else _resolve_index(
                token,
                declared=n_vertices,
                what="vertex",
                source=source,
                line_no=line_no,
            )
        )

        token = parts[1] if n_parts >= 2 else ""
        if not token:
            vt_idx.append(-1)
        else:
            value = int(token) if token.isdecimal() else 0
            vt_idx.append(
                value - 1
                if 0 < value <= n_texcoords
                else _resolve_index(
                    token,
                    declared=n_texcoords,
                    what="texture coordinate",
                    source=source,
                    line_no=line_no,
                )
            )

        token = parts[2] if n_parts >= 3 else ""
        if not token:
            vn_idx.append(-1)
        else:
            value = int(token) if token.isdecimal() else 0
            vn_idx.append(
                value - 1
                if 0 < value <= n_normals
                else _resolve_index(
                    token,
                    declared=n_normals,
                    what="normal",
                    source=source,
                    line_no=line_no,
                )
            )

    return v_idx, vt_idx, vn_idx
