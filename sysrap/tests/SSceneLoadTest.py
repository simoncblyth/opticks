#!/usr/bin/env python
"""
SSceneLoadTest.py
==================

pyvista presentation of MeshGroup mesh for a solid together
with the CSGPrim analytic bbox::

   SIDX=0 PIDX=0 ~/o/sysrap/tests/SSceneLoadTest.sh pdb
   SIDX=1 PIDX=0 ~/o/sysrap/tests/SSceneLoadTest.sh pdb
   SIDX=11 PIDX=0 ~/o/sysrap/tests/SSceneLoadTest.sh pdb


"""
import os
import numpy as np
import pyvista as pv
from pathlib import Path
from opticks.ana.fold import Fold

SIZE = np.array([1280, 720])
SIDX = int(os.environ["SIDX"])
PIDX = int(os.environ["PIDX"])
FD = Path(os.path.expandvars("$CFB/CSGFoundry"))

if __name__  == '__main__':
    f = Fold.Load(symbol="f")
    print(repr(f))

    lvid = int(f.NPFold_meta.lvid)
    lvns = np.array((FD/"meshname.txt").read_text().split("\n"))
    prim = np.load(FD/"prim.npy")
    solid = np.load(FD/"solid.npy")
    numPrim_primOffset = solid[:,1,:2]

    lvn = str(lvns[lvid])

    assert SIDX < len(numPrim_primOffset)
    numPrim, primOffset = numPrim_primOffset[SIDX] 
    assert PIDX < numPrim  # PIDX is local to the SIDX compound solid

    pr = prim[primOffset + PIDX]
    bb = pr.ravel()[8:8+6]
    bb_bounds = (bb[0],bb[3],bb[1],bb[4],bb[2],bb[5])  # rearrange into (xMin, xMax, yMin, yMax, zMin, zMax) 

    label = f"SSceneLoadTest.py lvid {lvid} lvn {lvn} SIDX {SIDX} PIDX {PIDX}"
    print(label)
    
    # Prepend '3' to each triangle row and flatten to 1D for VTK/PyVista faces
    n_tris = f.tri.shape[0]
    faces = np.hstack([np.full((n_tris, 1), 3, dtype=f.tri.dtype), f.tri]).ravel()
    mesh = pv.PolyData(f.vtx, faces)
    bbox_mesh = pv.Box(bounds=bb_bounds)


    # Plot with triangle edges visible
    pl = pv.Plotter()
    pl.add_text(label, position="upper_left")
    pl.add_mesh(mesh, color="lightblue", show_edges=True, line_width=1.5)
    pl.add_mesh(bbox_mesh, style="wireframe", color="crimson", line_width=2.5)  #

    if "PARA" in os.environ:pl.enable_parallel_projection()
    if "GRID" in os.environ:pl.show_grid()

    pl.add_axes()
    pl.show()
pass




