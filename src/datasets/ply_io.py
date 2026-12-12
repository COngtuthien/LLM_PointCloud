"""Minimal, memory-efficient binary PLY reader (memory-mapped vertex element)."""
from __future__ import annotations

import numpy as np

_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
              "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
              "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def read_header(path):
    with open(path, "rb") as f:
        lines, nbytes = [], 0
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no end_header")
            nbytes += len(line)
            s = line.decode("ascii", errors="replace").strip()
            lines.append(s)
            if s == "end_header":
                break
    fmt, elements, cur = None, [], None
    for s in lines:
        tok = s.split()
        if not tok:
            continue
        if tok[0] == "format":
            fmt = tok[1]
        elif tok[0] == "element":
            cur = {"name": tok[1], "count": int(tok[2]), "props": []}
            elements.append(cur)
        elif tok[0] == "property":
            if tok[1] == "list":
                raise ValueError("list properties not supported")
            cur["props"].append((tok[2], _PLY_TYPES[tok[1]]))
    return {"format": fmt, "elements": elements, "header_bytes": nbytes, "header_lines": lines}


def memmap_vertices(path):
    h = read_header(path)
    if h["format"] not in ("binary_little_endian", "binary_big_endian"):
        raise ValueError(f"{path}: unsupported PLY format {h['format']}")
    end = "<" if h["format"] == "binary_little_endian" else ">"
    v = h["elements"][0]
    assert v["name"] == "vertex", "first PLY element must be 'vertex'"
    dtype = np.dtype([(n, end + t) for n, t in v["props"]])
    mm = np.memmap(path, dtype=dtype, mode="r", offset=h["header_bytes"], shape=(v["count"],))
    return mm, h
