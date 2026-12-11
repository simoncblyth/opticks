/**
CSGOptiX7_alt.cu
===================

NB: ONLY CODE THAT MUST BE HERE DUE TO OPTIX DEPENDENCY SHOULD BE HERE
everything else should be located elsewhere : mostly in qudarap: sevent, qsim
or the sysrap basis types sphoton quad4 quad2 etc.. where the code is reusable
and more easily tested.

Functions
-----------

trace
    populate quad2 prd by call to optixTrace

make_normal_pixel
    minimal normal "shader"

make_zdepth_pixel
    minimal greyscale depth

to_float3
    float4 to float3

render
    raygen function : calling trace and "shading" pixels

simulate
    raygen function : qsim::generate_photon, bounce while loop, qsim::propagate

    * ifndef PRODUCTION sctx::trace sctx::point record the propagation point-by-point

simtrace
    raygen function : qsim.h generate_photon_simtrace, trace, sevent::add_simtrace

__raygen__rg
    calls one of the above raygen functions depending on params.raygenmode

__miss_ms
    default quad2 prd OR payload for rays that miss

__closesthit__ch
    populate quad2 prd OR payload for rays that intersect

__intersection__is
    converts OptiX HitGroupData into corresponding CSGNode and calls intersect_prim
    giving float4 isect: (normal_at_intersect, distance)

**/

#include <optix.h>

#include "SRG.h"
#include "scuda.h"
#include "squad.h"
#include "sqat4.h"
#include "sphoton.h"
#include "sphotonlite.h"
#include "scerenkov.h"
#include "sstate.h"

#ifndef PRODUCTION
#include "stag.h"
#include "sseq.h"
#include "srec.h"
#endif

#include "sevent.h"
#include "sctx.h"

// simulation
#include <curand_kernel.h>

#include "qrng.h"
#include "qsim.h"

#include "csg_intersect_leaf_alt.h"
#include "csg_intersect_node_alt.h"
#include "csg_intersect_tree_alt.h"

#include "Binding.h"
#include "Params.h"

#include "scuda_pointer.h"
#include "SOPTIX_getPRD.h"

#ifdef WITH_KERNEL_PROFILE
#include "skernel_profile.h"
#endif


extern "C"  __constant__ Params params ;

#include "CSGOptiX_RG.h"
#include "CSGOptiX_MS.h"
#include "CSGOptiX_CH.h"

#include "CSGOptiX_IS_alt.h"



