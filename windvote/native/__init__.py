"""Builds the C++ kernels on first use and loads them with ctypes.

A compiler (g++ or clang++) is the only requirement.  The library is cached next to the
sources, or in ~/.cache/windvote when that folder is read-only, under a name that contains
a hash of the sources and flags, so that an edit triggers a rebuild.
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCES = ("field.cpp", "graph.cpp", "tracks.cpp", "sheet.cpp")
FLAGS = ["-O3", "-march=native", "-fno-math-errno", "-std=c++17", "-shared", "-fPIC"]


def _build():
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not cxx:
        raise RuntimeError("windvote needs a C++17 compiler (g++ or clang++); set CXX to its path")
    digest = hashlib.sha256(" ".join([cxx, *FLAGS]).encode())
    for name in SOURCES:
        digest.update((HERE / name).read_bytes())
    file_name = f"_windvote_{digest.hexdigest()[:16]}.so"
    folders = [HERE, Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "windvote"]
    for folder in folders:
        if (folder / file_name).exists():
            return folder / file_name
    for folder in folders:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            handle, tmp = tempfile.mkstemp(suffix=".so", dir=folder)
        except OSError:
            continue
        os.close(handle)
        for openmp in (["-fopenmp"], []):  # Apple clang has no OpenMP: slower, same result
            done = subprocess.run([cxx, *FLAGS, *openmp, "-o", tmp, *[str(HERE / s) for s in SOURCES]],
                                  capture_output=True, text=True)
            if done.returncode == 0:
                os.replace(tmp, folder / file_name)
                return folder / file_name
        os.unlink(tmp)
        raise RuntimeError("the C++ kernels did not compile:\n" + done.stderr[-4000:])
    raise RuntimeError("no writable folder for the compiled kernels")


_lib = ctypes.CDLL(str(_build()))

_ptr = lambda dtype: np.ctypeslib.ndpointer(dtype, flags="C_CONTIGUOUS")
u8, i8, i32, i64, f32, f64 = [_ptr(t) for t in (np.uint8, np.int8, np.int32, np.int64, np.float32, np.float64)]
size, integer, real, double = ctypes.c_int64, ctypes.c_int, ctypes.c_float, ctypes.c_double


def _function(name, result, *arguments):
    fn = getattr(_lib, name)
    fn.restype, fn.argtypes = result, list(arguments)
    return fn


_grid = (size, size, size)
_normal = (f32, f32, f32)
orient = _function("wv_orient", size, *_grid, u8, *_normal, f32, f32, real, i8)
local_phase = _function("wv_local_phase", None, *_grid, u8, f32, *_normal, f32, f32)
fit_phase = _function("wv_fit_phase", None, *_grid, u8, f32, *_normal, real, f32, f32)
smooth_phase = _function("wv_smooth_phase", None, *_grid, f32, *_normal, f32, f32, real, integer)
patches = _function("wv_patches", size, *_grid, f32, *_normal, f32, real, f32, f32, real, real, real, real, real, real,
                    size, i32, i32, size, i32, i32, i32, f32, f32, i64)
fill = _function("wv_fill", size, *_grid, u8, *_normal, real, i32, f32, integer)
bridge_votes = _function("wv_bridge_votes", size, *_grid, u8, *_normal, real, i32, f32, i32, real, real, size,
                         i32, i32, i32, f32, f32)
sheet_tensor = _function("wv_sheet_tensor", None, *_grid, f32, *_normal, f32, f32, real, real, real, f32, f32)
edges = _function("wv_edges", None, *_grid, f32, *_normal, f32, f32, real, real, f32, f32)
solve = _function("wv_solve", integer, *_grid, f32, f32, f32, f32, f32, f32, f32, integer, double)
reduce = _function("wv_reduce", size, size, size, i32, i32, i32, f64, f64, i32, i32)
mincut = _function("wv_mincut", integer, integer, i32, i32, i32, f64, f64, i64, size, i32, i32, integer, integer, integer,
                   f64)
trace = _function("wv_trace", size, *_grid, u8, integer, *_grid, *_normal, integer, integer, integer, real, integer,
                  integer, size, f32, i32, i32)
track_median = _function("wv_track_median", None, size, f32, i32, integer, f32, f32)
at_points = _function("wv_at_points", None, *_grid, f32, f32, size, f32, f32)
spread_points = _function("wv_spread_points", None, *_grid, size, f32, f32, f32, f32, f32)
inpaint = _function("wv_inpaint", None, *_grid, f32, f32, integer, integer, f32)
sheet_curve = _function("wv_sheet_curve", size, *_grid, f32, f32, f32, f32, double, double, double, double, double,
                        double, integer, integer, double, size, f64, f64)
sheet_extend = _function("wv_sheet_extend", None, *_grid, f32, f32, f32, f32, double, size, size, size, double,
                         integer, f64, f64)
sheet_level = _function("wv_sheet_level", double, *_grid, f32, f32, f32, f32, double, f64, double)
sheet_snap = _function("wv_sheet_snap", None, *_grid, f32, f32, f32, f32, double, size, size, double, integer, f64, f64)
flat_targets = _function("wv_flat_targets", None, size, size, u8, f32, f32, f32, f32, f32, f32, f32)
flat_solve = _function("wv_flat_solve", size, size, size, u8, f32, f32, f64, integer, double)
flat_resample = _function("wv_flat_resample", size, size, size, u8, f32, f64, f64, double, size, size, f32, double)
sample = _function("wv_sample", None, *_grid, u8, size, f32, f32, size, f32, u8)
match = _function("wv_match", None, size, size, size, f32, real, real, f32)
