# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""OBJ record parser, the compiled twin of ``_obj_parse_fallback``.

Scans the file's bytes once, parsing ``v``, ``vn``, ``vt`` and ``f`` records
straight into growing C buffers, and gives the same answer as the fallback.
A file it cannot read the way Python would - a number or index it does not
spell the same way, a byte outside ASCII where a record is - is handed to
the fallback whole, which reads it the slow way and names the line of any
record that is wrong. ``_obj`` imports whichever of the two is present.
"""

from cpython cimport array
from cpython.conversion cimport PyOS_string_to_double

import array

import numpy as np

from polyxios.codecs import _obj_parse_fallback


cdef class _Doubles:
    cdef array.array arr
    cdef double *data
    cdef Py_ssize_t n, cap

    def __cinit__(self):
        self.arr = array.array("d")
        self.cap = 4096
        array.resize(self.arr, self.cap)
        self.data = self.arr.data.as_doubles
        self.n = 0

    cdef inline int push(self, double value) except -1:
        if self.n == self.cap:
            self.cap *= 2
            array.resize(self.arr, self.cap)
            self.data = self.arr.data.as_doubles
        self.data[self.n] = value
        self.n += 1
        return 0

    cdef object finish(self):
        array.resize(self.arr, self.n)
        return np.asarray(self.arr)


cdef class _Ints:
    cdef array.array arr
    cdef long long *data
    cdef Py_ssize_t n, cap

    def __cinit__(self):
        self.arr = array.array("q")
        self.cap = 4096
        array.resize(self.arr, self.cap)
        self.data = self.arr.data.as_longlongs
        self.n = 0

    cdef inline int push(self, long long value) except -1:
        if self.n == self.cap:
            self.cap *= 2
            array.resize(self.arr, self.cap)
            self.data = self.arr.data.as_longlongs
        self.data[self.n] = value
        self.n += 1
        return 0

    cdef object finish(self):
        array.resize(self.arr, self.n)
        return np.asarray(self.arr)


# What str.split() splits on among ASCII bytes, line breaks apart.
cdef inline bint is_blank(unsigned char c) noexcept nogil:
    return c == 32 or c == 9 or c == 11 or c == 12 or (28 <= c <= 31)


cdef inline bint is_eol(unsigned char c) noexcept nogil:
    return c == 10 or c == 13


cdef inline bint ends_token(unsigned char c) noexcept nogil:
    return is_blank(c) or is_eol(c)


cdef inline bint is_word(
    const unsigned char *s, const char *word, Py_ssize_t length
) noexcept nogil:
    cdef Py_ssize_t j
    for j in range(length):
        if (s[j] | 0x20) != <unsigned char> word[j]:
            return False
    return True


cdef inline int to_double(
    const unsigned char *p, Py_ssize_t start, Py_ssize_t end, double *out
) except -1:
    cdef char *stop
    try:
        out[0] = PyOS_string_to_double(<const char *> p + start, &stop, NULL)
    except ValueError:
        return 0
    return 1 if stop == <char *> p + end else 0


# Reads up to ``width`` numbers off the rest of the line; -1 on a token that is
# not one. A record carries the ones its directive spells and the rest of the
# line is ignored, as the fallback does.
cdef Py_ssize_t read_numbers(
    const unsigned char *p, Py_ssize_t n, Py_ssize_t *pos, double *out, int width
) except -2:
    cdef Py_ssize_t i = pos[0], start
    cdef int k = 0
    while k < width:
        while i < n and is_blank(p[i]):
            i += 1
        if i >= n or is_eol(p[i]):
            break
        start = i
        while i < n and not ends_token(p[i]):
            i += 1
        if to_double(p, start, i, &out[k]) == 0:
            return -1
        k += 1
    while i < n and not is_eol(p[i]):
        i += 1
    pos[0] = i
    return k


# One field of a face corner. 1: an index, 0-based, in ``out``; 0: the field
# is empty; -1: anything the fallback would have to judge - a sign other than
# '-', a letter, zero, an index past what is declared.
cdef inline int read_index(
    const unsigned char *p,
    Py_ssize_t n,
    Py_ssize_t *pos,
    Py_ssize_t declared,
    long long *out,
) noexcept nogil:
    cdef Py_ssize_t i = pos[0], first
    cdef bint negative = False
    cdef long long value = 0
    if i < n and p[i] == 45:
        negative = True
        i += 1
    first = i
    while i < n and 48 <= p[i] <= 57:
        value = value * 10 + (p[i] - 48)
        i += 1
    pos[0] = i
    if i == first:
        if negative:
            return -1
        return 0 if (i >= n or p[i] == 47 or ends_token(p[i])) else -1
    # Eighteen digits cannot overflow a long long.
    if i - first > 18 or (i < n and p[i] != 47 and not ends_token(p[i])):
        return -1
    if negative:
        value = -value
    if value > 0:
        value -= 1
        if value >= declared:
            return -1
    elif value < 0:
        value += declared
        if value < 0:
            return -1
    else:
        return -1
    out[0] = value
    return 1


cdef Py_ssize_t read_face(
    const unsigned char *p,
    Py_ssize_t n,
    Py_ssize_t *pos,
    Py_ssize_t n_v,
    Py_ssize_t n_t,
    Py_ssize_t n_n,
    _Ints conn,
    _Ints corner_uv,
    _Ints corner_vn,
) except -2:
    cdef Py_ssize_t i = pos[0], count = 0
    cdef long long idx, uv, vn
    cdef int status
    while True:
        while i < n and is_blank(p[i]):
            i += 1
        if i >= n or is_eol(p[i]):
            break
        status = read_index(p, n, &i, n_v, &idx)
        if status != 1:
            return -1
        conn.push(idx)
        uv = -1
        vn = -1
        if i < n and p[i] == 47:
            i += 1
            status = read_index(p, n, &i, n_t, &idx)
            if status < 0:
                return -1
            if status == 1:
                uv = idx
            if i < n and p[i] == 47:
                i += 1
                status = read_index(p, n, &i, n_n, &idx)
                if status < 0:
                    return -1
                if status == 1:
                    vn = idx
                # A fourth part is not an index to any reader of this format,
                # and is skipped, as the fallback skips it.
                if i < n and p[i] == 47:
                    while i < n and not ends_token(p[i]):
                        i += 1
        if i < n and not ends_token(p[i]):
            return -1
        corner_uv.push(uv)
        corner_vn.push(vn)
        count += 1
    pos[0] = i
    return count


cdef object scan(bytes data):
    cdef const unsigned char *p = data
    cdef Py_ssize_t n = len(data), i = 0, start, length
    cdef _Doubles verts = _Doubles(), norms = _Doubles(), texs = _Doubles()
    cdef _Ints conn = _Ints(), offsets = _Ints()
    cdef _Ints corner_uv = _Ints(), corner_vn = _Ints()
    cdef Py_ssize_t n_v = 0, n_t = 0, n_n = 0, n_f = 0, got, k
    cdef long long n_lines = 0, n_points = 0
    cdef double row[3]
    cdef unsigned char c, d
    cdef list events = []

    offsets.push(0)
    while i < n:
        c = p[i]
        if ends_token(c):
            i += 1
            continue
        if c == 35:
            while i < n and not is_eol(p[i]):
                i += 1
            continue
        start = i
        while i < n and not ends_token(p[i]):
            # A non-ASCII byte may be whitespace to Python's str.split(), so
            # the file is the fallback's to read.
            if p[i] >= 128:
                return None
            i += 1
        length = i - start
        c = p[start] | 0x20

        if length == 1 and c == 118:
            got = read_numbers(p, n, &i, row, 3)
            if got < 3:
                return None
            for k in range(3):
                verts.push(row[k])
            n_v += 1
        elif length == 2 and c == 118:
            d = p[start + 1] | 0x20
            if d == 110:
                got = read_numbers(p, n, &i, row, 3)
                if got < 3:
                    return None
                for k in range(3):
                    norms.push(row[k])
                n_n += 1
            elif d == 116:
                got = read_numbers(p, n, &i, row, 2)
                if got < 1:
                    return None
                texs.push(row[0])
                texs.push(row[1] if got > 1 else 0.0)
                n_t += 1
            else:
                while i < n and not is_eol(p[i]):
                    i += 1
        elif length == 1 and c == 102:
            got = read_face(
                p, n, &i, n_v, n_t, n_n, conn, corner_uv, corner_vn
            )
            if got < 0:
                return None
            offsets.push(offsets.data[offsets.n - 1] + got)
            n_f += 1
        elif (
            (length == 1 and (c == 103 or c == 111))
            or (length == 6 and (is_word(p + start, b"usemtl", 6)
                                 or is_word(p + start, b"mtllib", 6)))
        ):
            k = i
            while k < n and not is_eol(p[k]):
                k += 1
            events.append(
                (n_f, data[start:k].decode("utf-8", "replace").split())
            )
            i = k
        elif length == 1 and c == 108:
            n_lines += 1
            while i < n and not is_eol(p[i]):
                i += 1
        elif length == 1 and c == 112:
            n_points += 1
            while i < n and not is_eol(p[i]):
                i += 1
        else:
            while i < n and not is_eol(p[i]):
                i += 1

    dropped = {}
    if n_lines:
        dropped["l"] = n_lines
    if n_points:
        dropped["p"] = n_points
    return (
        verts.finish().reshape(-1, 3),
        norms.finish().reshape(-1, 3),
        texs.finish().reshape(-1, 2),
        conn.finish(),
        offsets.finish(),
        corner_uv.finish(),
        corner_vn.finish(),
        events,
        dropped,
    )


def parse_obj(bytes data, str source):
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
    result = scan(data)
    if result is None:
        return _obj_parse_fallback.parse_obj(data, source)
    return result
