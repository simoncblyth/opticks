#!/usr/bin/env python
"""
SSceneLoadTest.py
==================

pyvista presentation of MeshGroup mesh for a solid together
with the CSGPrim analytic bbox::

   SIDX=0 PIDX=0 ~/o/sysrap/tests/SSceneLoadTest.sh pdb
   SIDX=1 PIDX=0 ~/o/sysrap/tests/SSceneLoadTest.sh pdb
   SIDX=11 PIDX=0 ~/o/sysrap/tests/SSceneLoadTest.sh pdb

   SIDX=5 PIDX=2 ~/o/sysrap/tests/SSceneLoadTest.sh pdb

   GPI=3102 ~/o/sysrap/tests/SSceneLoadTest.sh pdb

Investigating issue revealed by this in::

   ~/j/PMT_8inch_inner1_solid/PMT_8inch_inner1_solid.rst


"""
import os
import numpy as np
import pyvista as pv
from pathlib import Path
from opticks.ana.fold import Fold

SIZE = np.array([1280, 720])

GPI = int(os.environ.get("GPI",-1))
SIDX = int(os.environ.get("SIDX",-1))
PIDX = int(os.environ.get("PIDX",-1))


if __name__  == '__main__':

    FD = Path(os.path.expandvars("$CFB/CSGFoundry"))
    solid = np.load(FD/"solid.npy")
    prim = np.load(FD/"prim.npy")
    lvns = np.array((FD/"meshname.txt").read_text().split("\n"))
    numPrim_primOffset = solid[:,1,:2]

    if SIDX > -1 and PIDX > -1:
        assert SIDX < len(numPrim_primOffset)
        numPrim, primOffset = numPrim_primOffset[SIDX]
        assert PIDX < numPrim  # PIDX is local to the SIDX compound solid
        gpi = primOffset + PIDX
        print(f" SIDX {SIDX} (soIdx), PIDX {PIDX} (localPrimIdx) => gpi {gpi} ")
    elif GPI > -1:
        gpi = GPI
        SIDX = int(np.where( gpi < numPrim_primOffset[:,1] )[0][0]) - 1
        numPrim, primOffset = numPrim_primOffset[SIDX]
        PIDX = int(gpi - primOffset)
        print(f" GPI {GPI} gpi {gpi} => SIDX {SIDX} (soIdx), PIDX {PIDX} (localPrimIdx) ")
    else:
        gpi = 0
    pass
    assert gpi < len(prim)

    MG = FD/f"SSim/scene/meshgroup/{SIDX}/{PIDX}"

    f = Fold.Load(str(MG),symbol="f")
    print(repr(f))
    lvid = int(f.NPFold_meta.lvid)
    lvn = str(lvns[lvid])

    pr = prim[gpi]
    bb = pr.ravel()[8:8+6]
    bb_bounds = (bb[0],bb[3],bb[1],bb[4],bb[2],bb[5])  # rearrange into (xMin, xMax, yMin, yMax, zMin, zMax)

    label = f"SSceneLoadTest.py lvid {lvid} lvn {lvn} SIDX {SIDX} PIDX {PIDX} gpi {gpi} "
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




