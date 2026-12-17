#pragma once
/**
CSGFoundryIntersectPrim.h
==========================

This currently encapsulates four types of CPU intersect:

1. OLD analytic CSG (CBT)
2. CBT analytic using CSGNode_traits
3. RPN analytic using srpn_traits
4. slow CPU triangulated intersect, looping over triangles

Aiming to use this for automated bbox tightening

**/


#include "CSGFoundry.h"
#include "s_RPN.h"
#include "sbbox_axis_rays.h"
#include "SCSGMode.h"
#include "SScene.h"

#include "csg_intersect_leaf_alt.h"
#include "csg_intersect_node_alt.h"
#include "csg_intersect_tree_alt.h"

#include "csg_intersect_leaf.h"
#include "csg_intersect_node.h"
#include "csg_intersect_tree.h"

#include "stri.h"



struct CSGFoundryIntersectPrim
{
    const CSGFoundry* fd ;
    const SScene*     sc ;
    int   csg ;
    const float4* plan0 ;
    const qat4*   itra0 ;
    const sparm*  parm0 ;

    int               globalPrimIdx ;  // setting globalPrimIdx changes the below
    const CSGPrim*    prim ;

    const CSGSolid*   solid ;
    int               ridx ;
    int               primOffset ;
    int               numPrim ;
    int               localPrimIdx ; // local to the solid
    const SMeshGroup* mg ;
    const SMesh*      ms ;

    const char*     sol ;
    char            intent ;
    int             lvid ;
    const char*     lvn ;
    const float*    bb ;
    int             nodeOffset ;
    int             numNode ;

    const CSGNode* first ;
    const CSGNode* last ;
    const srpn*    first_rpn ;
    const srpn*    last_rpn ;

    sbbox_axis_rays* axial ;


    CSGFoundryIntersectPrim(const CSGFoundry* fd);

    void         setPrim(int globalPrimIdx );
    std::string getPrimLabel() const ;
    std::string descPrim() const ;
    void        savePrim(const char* base);

    size_t  intersect_axial(size_t num_rays=1'000'000);
    size_t  intersect( quad4* rays, size_t num_rays );
    bool    intersect( quad4& p );
    bool    intersect_csg( quad4& p );
    bool    intersect_tri( quad4& p );

};


inline CSGFoundryIntersectPrim::CSGFoundryIntersectPrim(const CSGFoundry* fd_)
    :
    fd(fd_),
    sc(fd->getScene()),
    csg(fd->getCSGMode()),
    plan0( fd->rpn ? fd->rpn->plan.data() : fd->plan.data() ),
    itra0( fd->rpn ? fd->rpn->itra.data() : fd->itra.data() ),
    parm0( fd->rpn ? fd->rpn->parm.data() : nullptr ),
    globalPrimIdx(-1),
    prim( nullptr ),
    solid(nullptr),
    ridx(-1),
    primOffset(-1),
    numPrim(-1),
    localPrimIdx(-1),
    mg(nullptr),
    ms(nullptr),
    sol(nullptr),
    intent('?'),
    lvid(-1),
    lvn(nullptr),
    bb( nullptr ),
    nodeOffset(-1),
    numNode(-1),
    first( nullptr ),
    last( nullptr ),
    first_rpn( nullptr ),
    last_rpn( nullptr ),
    axial( nullptr )
{
}



inline void CSGFoundryIntersectPrim::setPrim( int globalPrimIdx_ )
{
    globalPrimIdx = globalPrimIdx_ ;

    prim = fd->getPrim(globalPrimIdx) ;
    solid = fd->findSolidWithPrim(prim);
    ridx = solid->get_ridx();
    primOffset = solid->primOffset ;
    numPrim = solid->numPrim ;
    localPrimIdx = globalPrimIdx - primOffset ;

    mg   = sc->getMeshGroup(ridx);
    const std::vector<const SMesh*>& subs = mg->subs ;
    ms = subs[localPrimIdx];

    sol = solid->getLabel();
    intent = solid->getIntent();

    lvid = prim->meshIdx();
    assert( ms->lvid == lvid );


    lvn = fd->getLVName(lvid);
    bb = prim->AABB();

    nodeOffset = prim->nodeOffset() ;
    numNode = prim->numNode() ;

    first = fd->getNode(nodeOffset) ;
    last  = nullptr ;

    if(fd->rpn)
    {
        first_rpn = fd->rpn->node.data() + nodeOffset ;
        last_rpn  = first_rpn + numNode - 1 ;
    }
}


inline std::string CSGFoundryIntersectPrim::getPrimLabel() const
{
    assert(globalPrimIdx > -1);
    std::stringstream ss ;
    ss << globalPrimIdx ;
    std::string str = ss.str() ;
    return str ;
}

inline std::string CSGFoundryIntersectPrim::descPrim() const
{
    std::stringstream ss ;
    if( globalPrimIdx < 0 )
    {
        ss << "setPrim not called" ;
    }
    else
    {
        ss
           << " sol " << std::setw(4) << ( sol ? sol : "-" )
           << " globalPrimIdx " << std::setw(5) << globalPrimIdx
           << " lvid " << std::setw(3) << lvid
           << " numNode " << std::setw(3) << numNode
           << " nodeOffset " << std::setw(6) << nodeOffset
           << " lvn [" << ( lvn ? lvn : "-" ) << "]"
           ;
    }

    std::string str = ss.str() ;
    return str ;
}

inline void CSGFoundryIntersectPrim::savePrim(const char* base)
{
    if(!axial) return ;

    std::string label = getPrimLabel();
    NPFold* fold = axial->serialize();

    fold->set_meta<std::string>("sol", sol);
    fold->set_meta<int>("lvid", lvid);
    fold->set_meta<std::string>("lvn", lvn);

    fold->set_meta<int>("ridx", ridx);
    fold->set_meta<int>("primOffset", primOffset);
    fold->set_meta<int>("numPrim", numPrim);
    fold->set_meta<int>("globalPrimIdx", globalPrimIdx);
    fold->set_meta<int>("localPrimIdx", localPrimIdx);

    fold->set_meta<int>("nodeOffset", nodeOffset);
    fold->set_meta<int>("numNode", numNode);

    fold->save(base, label.c_str());
}


inline size_t CSGFoundryIntersectPrim::intersect_axial(size_t num_rays)
{
    assert( bb );
    delete axial ;
    axial = new sbbox_axis_rays( bb, num_rays );

    std::vector<quad4>& rays = axial->rays ;
    assert( rays.size() == num_rays );
    size_t count = intersect( rays.data(), rays.size() );

    return count ;
}

inline size_t CSGFoundryIntersectPrim::intersect( quad4* rays, size_t num_rays )
{
    assert( globalPrimIdx > -1 );
    size_t count = 0;
    for(size_t i = 0 ; i < num_rays ; i++) if(intersect(rays[i])) count += 1 ;
    return count ;
}

inline bool CSGFoundryIntersectPrim::intersect( quad4& p )
{
    return intent == 'T' ? intersect_tri(p) : intersect_csg(p) ;
}

inline bool CSGFoundryIntersectPrim::intersect_csg( quad4& p )
{
    float4& isect         = p.q0.f ;
    float3* ipos          = p.v1() ;  float t_min = p.q1.f.w ;
    float3* ray_origin    = p.v2() ;
    float3* ray_direction = p.v3() ;

    bool dumpxyz = false ;
    bool valid_isect = false ;
    switch(csg)
    {
        case CSGMode_OLD:  valid_isect                    = intersect_prim(isect, first,               plan0, itra0,        t_min, *ray_origin, *ray_direction, dumpxyz ) ; break ;
        case CSGMode_CBT:  intersect_prim_alt<CSGNode_traits>(valid_isect, isect, first,     last,     plan0, itra0, parm0, t_min, *ray_origin, *ray_direction, dumpxyz ) ; break ;
        case CSGMode_RPN:  intersect_prim_alt<srpn_traits>(   valid_isect, isect, first_rpn, last_rpn, plan0, itra0, parm0, t_min, *ray_origin, *ray_direction, dumpxyz ) ; break ;
    }
    if( valid_isect ) *ipos = (*ray_origin) + isect.w*(*ray_direction) ;
    return valid_isect ;
}

inline bool CSGFoundryIntersectPrim::intersect_tri( quad4& p )
{
    float4& isect         = p.q0.f ;
    float3* ipos          = p.v1() ;  float t_min = p.q1.f.w ;
    float3* ray_origin    = p.v2() ;
    float3* ray_direction = p.v3() ;

    bool valid_isect = false ;
    stri_hit hit = stri_cpu::trace_closest<int32_t>(ms->tri, ms->vtx, ms->nrm, *ray_origin, *ray_direction, t_min);
    valid_isect = hit.hit ;
    if( valid_isect )
    {
        isect.x = hit.nrm.x ;
        isect.y = hit.nrm.y ;
        isect.z = hit.nrm.z ;
        isect.w = hit.t ;
        *ipos = hit.pos ;
    }
    return valid_isect ;
}




