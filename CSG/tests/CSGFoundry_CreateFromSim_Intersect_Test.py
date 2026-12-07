#!/usr/bin/env python
"""
CSGFoundry_CreateFromSim_Intersect_Test.py
===========================================

To visually compare different CSG impl intersects - use multiple instances
of ipython and the python script, eg::

   J=0 LVN=base_steel ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh pdb
   J=1 LVN=base_steel ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh pdb
   J=2 LVN=base_steel ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh pdb


"""
import os, sys, logging
import numpy as np
import pyvista as pv

from pathlib import Path
from opticks.ana.fold import Fold, IsRemoteSession
MODE = int(os.environ.get("MODE","3"))

log = logging.getLogger(__name__)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)

    LVN = os.environ.get("LVN", None)
    if LVN is None or LVN == "ALL":
        print(f"rerun pdb with a specific LVN - not {LVN}")
        sys.exit(0)
    pass


    f = Fold.Load("$FOLD/$LVN", symbol="f")
    base = Path(f.base)

    print(repr(f))

    a = f.simtrace
    l = f.simtrace_labels

    j=int(os.environ.get("J","0"))
    j_label = str(l[j])

    nrm = a[:,j,0,:3]
    pos = a[:,j,1,:3]
    ori = a[:,j,2,:3]
    mom = a[:,j,3,:3]

    topline = f"CSGFoundry_CreateFromSim_Intersect_Test.py {base.name} j:{j} {j_label} "

    hit = np.any(pos != 0, axis=1)
    hpos = pos[hit]
    print(hpos)

    if len(hpos) > 0 and not "NOPLOT" in os.environ:

        cx, cy, cz = hpos.mean(axis=0)

        #slab = hpos[np.abs(hpos[:, 2] - cz) < 0.5]


        cloud = pv.PolyData(hpos)
        # Store a scalar array for coloring (e.g. z height or radial distance from center)
        cloud["z"] = hpos[:, 2]
        cloud["r"] = np.linalg.norm(hpos - hpos.mean(axis=0), axis=1)

        # Cut away everything with x > center_x to expose the interior

        if "CLIP" in os.environ:
            use_cloud = cloud.clip(normal=(1.0, 0.0, 0.0), origin=(cx, cy, cz), invert=False)
        else:
            use_cloud = cloud
        pass


        pl = pv.Plotter()
        pl.add_text(topline, position="upper_left")
        #pl.enable_eye_dome_lighting()

        interactive = "INTERACTIVE" in os.environ
        if interactive:
            # Initial half-cut mesh updated by the interactive plane widget
            actor = pl.add_points(
                cloud.clip(normal=(0.0, 1.0, 0.0), origin=(cx, cy, cz)),
                scalars="z",
                cmap="turbo",
                point_size=4.0,
                render_points_as_spheres=True,
            )

            def on_plane(normal, origin):
                clipped = cloud.clip(normal=normal, origin=origin, invert=False)
                actor.mapper.SetInputData(clipped)

            pl.add_plane_widget(
                on_plane,
                normal=(0.0, 1.0, 0.0),
                origin=(cx, cy, cz),
                assign_to_axis=None,  # or "x", "y", "z" to lock slice axis
                tubing=False,
            )

        else:
            pl.add_points(
                use_cloud,
                scalars="z",
                cmap="viridis",
                point_size=4.0,
                render_points_as_spheres=True,
                lighting=True,
            )


        pl.add_axes()
        pl.show()


