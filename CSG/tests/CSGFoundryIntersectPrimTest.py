#!/usr/bin/env python
"""
CSGFoundryIntersectPrimTest.py
================================

GPI -1
   compare the three favors of bbox, looking for unexpected diffs
   across all(sometimes with tri ones skipped) prim

GPI > -1
   visualize simtrace point cloud 3D positions for a single prim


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

    GPI = int(os.environ.get("GPI", -1))
    print(f" GPI {GPI} ")
    fold = "$FOLD" if GPI == -1 else "$FOLD/$GPI"
    f = Fold.Load(fold, symbol="f")
    base = Path(f.base)

    if GPI == -1:
        print(repr(f))

        ana_ = f.aabb[:,0] # CSGPrim
        tri_ = f.aabb[:,1] # tri vtx
        xrt_ = f.aabb[:,2] # axial ray trace
        names_ = f.meta_names

        numIsect = f.meta[:,9]

        np.all( np.where( numIsect == 0 )[0] == np.arange(3246,3650) )
        sli = slice(0,3245)  # dont include the tri at the end
        ## TODO: NOT HARDCODED WAY TO SKIP THE TRI ?


        ana = ana_[sli]
        tri = tri_[sli]
        xrt = xrt_[sli]
        names = names_[sli]

        cut = float(os.environ.get("CUT", "100"))
        dif = np.abs(tri - xrt)  ## between vtx bbox and raytrace bbox
        msk = (dif > cut).any(axis=1)

        idx = np.where(msk)[0]           # shape indices
        ana_bad = ana[msk]
        tri_bad = tri[msk]
        xrt_bad = xrt[msk]
        dif_bad = dif[msk]
        names_bad = names[msk]

        print("CUT\n", cut)
        print("idx\n", idx)
        print("ana_bad\n", ana_bad)
        print("tri_bad\n", tri_bad)
        print("xrt_bad\n", xrt_bad)
        print("dif_bad (compare tri and xrt bbox)\n", dif_bad)
        print("names_bad\n", names_bad)

        sys.exit(0)
    pass

    a = f.simtrace

    j=int(os.environ.get("J","0"))

    nrm = a[:,j,0,:3]
    pos = a[:,j,1,:3]
    ori = a[:,j,2,:3]
    mom = a[:,j,3,:3]

    topline = f"CSGFoundryIntersectPrimTest.sh {base.name} GPI:{GPI}"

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


