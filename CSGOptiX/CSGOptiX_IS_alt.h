#pragma once
/**
CSGOptiX_IS_alt.h
===================

**/


template <typename Traits>
__forceinline__ __device__ void intersect_is_(
    const typename Traits::NodePtr first,
    const typename Traits::NodePtr last,
    const float4* plan,
    const qat4* itra,
    const sparm* parm,
    unsigned globalPrimIdx_boundary)
{
#if defined(DEBUG_PIDXYZ)
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    bool dumpxyz = idx.x == params.pidxyz.x && idx.y == params.pidxyz.y && idx.z == params.pidxyz.z;
#else
    bool dumpxyz = false;
#endif

    const float t_min = optixGetRayTmin();
    const float3 ray_origin = optixGetObjectRayOrigin();
    const float3 ray_direction = optixGetObjectRayDirection();

    float4 isect = make_float4(0.f, 0.f, 0.f, 0.f); // .xyz normal .w distance
    bool valid_isect = false;

    intersect_prim_alt<Traits>(
        valid_isect,
        isect,
        first,
        last,
        plan,
        itra,
        parm,
        t_min,
        ray_origin,
        ray_direction,
        dumpxyz);

    if (valid_isect)
    {
        const float3 lpos = ray_origin + isect.w * ray_direction;
        const float lposcost = normalize_cost(lpos); // scuda.h cosTheta z/len of local(aka Object) frame position
        const float lposfphi = normalize_fphi(lpos);
        const unsigned hitKind = 0u ;     // only up to 127:0x7f : could use to customize how attributes interpreted
        if (optixReportIntersection(isect.w, hitKind))
        {
            quad2* prd = SOPTIX_getPRD<quad2>(); // access prd addr from RG program
            prd->q0.f = isect ;  // .w:distance and .xyz:normal which starts as the local frame one (transformed in CH)
            prd->set_globalPrimIdx_boundary_(globalPrimIdx_boundary);
            prd->set_lpos(lposcost, lposfphi);
        }
    }
#if defined(DEBUG_PIDXYZ)
    //if(dumpxyz) printf("//__intersection__is_  idx(%u,%u,%u) dim(%u,%u,%u) dumpxyz:%d valid_isect:%d\n", idx.x, idx.y, idx.z, dim.x, dim.y, dim.z, dumpxyz, valid_isect);
#endif
}


/**
__intersection__is_cbt
----------------------

HitGroupData provides the numNode and nodeOffset of the intersected CSGPrim.
Which Prim gets intersected relies on the CSGPrim::setSbtIndexOffset

Note that optixReportIntersection returns a bool, but that is
only relevant when using anyHit as it provides a way to ignore hits.
But Opticks does not use anyHit so the returned bool should
always be true.

The attributes passed into optixReportIntersection are
available within the CH (and AH) programs.

**/


extern "C" __global__ void __intersection__is_cbt()
{
    HitGroupData* hg = reinterpret_cast<HitGroupData*>(optixGetSbtDataPointer());
    int nodeOffset = hg->prim.nodeOffset; // NB CBT and RPN prim are distinct - from separate foundry
    int numNode    = hg->prim.numNode;
    unsigned globalPrimIdx_boundary = hg->globalPrimIdx_boundary ;

    const CSGNode* first = params.geom.node + nodeOffset; // root of tree - first in CBT
    const CSGNode* last = first + numNode - 1 ;

    intersect_is_<CSGNode_traits>(
        first, 
        last,
        params.geom.plan,
        params.geom.itra,
        params.geom.parm_rpn,  // nullptr for CBT geom
        globalPrimIdx_boundary);
}

extern "C" __global__ void __intersection__is_rpn()
{
    HitGroupData* hg = reinterpret_cast<HitGroupData*>(optixGetSbtDataPointer());
    int nodeOffset = hg->prim.nodeOffset; // NB CBT and RPN prim are distinct - from separate foundry
    int numNode = hg->prim.numNode;
    unsigned globalPrimIdx_boundary = hg->globalPrimIdx_boundary ;


    const srpn* first = params.geom.node_rpn + nodeOffset; // separate foundry buffer
    const srpn* last = first + numNode - 1 ;

    intersect_is_<srpn_traits>(
        first,
        last,
        params.geom.plan,
        params.geom.itra,
        params.geom.parm_rpn,
        globalPrimIdx_boundary);
}


// story begins with intersection
