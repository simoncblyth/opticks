#pragma once

/**
CSGOptiX_IS.h 
===============


__intersection__is
----------------------

HitGroupData provides the numNode and nodeOffset of the intersected CSGPrim.
Which Prim gets intersected relies on the CSGPrim::setSbtIndexOffset

Note that optixReportIntersection returns a bool, but that is
only relevant when using anyHit as it provides a way to ignore hits.
But Opticks does not use anyHit so the returned bool should
always be true.

The attributes passed into optixReportIntersection are
available within the CH (and AH) programs.

HMM: notice that HitGroupData::numNode is not used here, must be looking that up ?
COULD: reduce HitGroupData to just the nodeOffset

**/

extern "C" __global__ void __intersection__is()
{

#if defined(DEBUG_PIDXYZ)
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    bool dumpxyz = idx.x == params.pidxyz.x && idx.y == params.pidxyz.y && idx.z == params.pidxyz.z ;
    //if(dumpxyz) printf("//__intersection__is  idx(%u,%u,%u) dim(%u,%u,%u) dumpxyz:%d \n", idx.x, idx.y, idx.z, dim.x, dim.y, dim.z, dumpxyz);
#else
    bool dumpxyz = false ;
#endif


    HitGroupData* hg  = (HitGroupData*)optixGetSbtDataPointer();
    int nodeOffset = hg->prim.nodeOffset ;
    //int globalPrimIdx = hg->prim.globalPrimIdx ;
    const unsigned globalPrimIdx_boundary = hg->globalPrimIdx_boundary ;


    const CSGNode* node = params.geom.node + nodeOffset ;  // root of tree
    const float4* plan = params.geom.plan ;
    const qat4*   itra = params.geom.itra ;

    const float  t_min = optixGetRayTmin() ;
    const float3 ray_origin = optixGetObjectRayOrigin();
    const float3 ray_direction = optixGetObjectRayDirection();

    float4 isect ; // .xyz normal .w distance
    isect.x = 0.f ;
    isect.y = 0.f ;
    isect.z = 0.f ;
    isect.w = 0.f ;

    bool valid_isect = intersect_prim(isect, node, plan, itra, t_min , ray_origin, ray_direction, dumpxyz );
    if(valid_isect)
    {
        const float3 lpos = ray_origin + isect.w*ray_direction ;
        const float lposcost = normalize_cost(lpos);  // scuda.h cosTheta z/len of local(aka Object) frame position
        const float lposfphi = normalize_fphi(lpos);

        const unsigned hitKind = 0u ;     // only up to 127:0x7f : could use to customize how attributes interpreted
        //const unsigned boundary = node->boundary() ;  // all CSGNode in the tree for one CSGPrim tree have same boundary
        //const unsigned globalPrimIdx_boundary = (( globalPrimIdx & 0xffffu ) << 16 ) | ( boundary & 0xffffu ) ;

        if(optixReportIntersection( isect.w, hitKind))
        {
            quad2* prd = SOPTIX_getPRD<quad2>(); // access prd addr from RG program
            prd->q0.f = isect ;  // .w:distance and .xyz:normal which starts as the local frame one
            prd->set_globalPrimIdx_boundary_(globalPrimIdx_boundary) ;
            prd->set_lpos(lposcost, lposfphi);
        }
   }

#if defined(DEBUG_PIDXYZ)
    //if(dumpxyz) printf("//__intersection__is  idx(%u,%u,%u) dim(%u,%u,%u) dumpxyz:%d valid_isect:%d\n", idx.x, idx.y, idx.z, dim.x, dim.y, dim.z, dumpxyz, valid_isect);
#endif

}
// story begins with intersection
