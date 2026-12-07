/**
CSGFoundry_CreateFromSim_Intersect_Test.cc
===========================================

~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh


Creates CSGFoundry from SSim and SSim/stree

1. SSim::Load
2. populates CSGFoundry with CSGFoundry::CreateFromSim using
   the SSim that CSGFoundry instanciation adopts
3. saves CSGFoundry to $FOLD

**/

#include <csignal>
#include "OPTICKS_LOG.hh"
#include "SSim.hh"
#include "spath.h"
#include "stree.h"
#include "CSGFoundry.h"

#include "s_bb.h"
#include "sbbox_rays.h"

#include "sparm.h"
#include "csg_intersect_leaf_alt.h"
#include "csg_intersect_node_alt.h"
#include "csg_intersect_tree_alt.h"

#include "csg_intersect_leaf.h"
#include "csg_intersect_node.h"
#include "csg_intersect_tree.h"



struct CSGFoundry_CreateFromSim_Intersect_Test
{
    SSim*       sim ;
    CSGFoundry* fd ;
    CSGFoundry* fd_alt ;

    const char* LVN ;
    int         NUM ;

    const CSGPrim* prim ;
    const CSGPrim* alt_prim ;
    bool           samebb ;

    enum { NJ = 3 } ;

    sbbox_rays*  bbrays ;
    std::array<size_t, NJ> isect_count ;

    CSGFoundry_CreateFromSim_Intersect_Test();
    std::string desc() const ;

    void intersect();
    size_t compare();

    void intersect_alt_rpn(size_t j);
    void intersect_alt_cbt(size_t j);
    void intersect_std_cbt(size_t j);


};




inline CSGFoundry_CreateFromSim_Intersect_Test::CSGFoundry_CreateFromSim_Intersect_Test()
    :
    sim(SSim::Load()),
    fd(CSGFoundry::CreateFromSim()), // adopts SSim::INSTANCE
    fd_alt(fd ? fd->getAlt() : nullptr),
    LVN(ssys::getenvvar("LVN")),
    NUM(ssys::getenvint("NUM", 1'000'000)),
    prim(     (fd     && LVN) ?     fd->findPrimWithLVN(LVN) : nullptr ),
    alt_prim( (fd_alt && LVN) ? fd_alt->findPrimWithLVN(LVN) : nullptr ),
    samebb( s_bb::AllClose( prim ? prim->AABB() : nullptr, alt_prim ? alt_prim->AABB() : nullptr, 1e-6f )),
    bbrays( prim ? new sbbox_rays(prim->AABB(), NUM, NJ ) : nullptr)
{
}


inline std::string CSGFoundry_CreateFromSim_Intersect_Test::desc() const
{
    std::stringstream ss ;
    ss
        << "[CSGFoundry_CreateFromSim_Intersect_Test\n"
        << "     LVN[" << ( LVN ? LVN : "-" ) << "]\n"
        << "    prim[" << ( prim ? prim->desc() : "-" ) << "]\n"
        << "alt_prim[" << ( alt_prim ? alt_prim->desc() : "-" ) << "]\n"
        << "  samebb[" << ( samebb ? "Y" : "N" ) << "]\n"
        << "  bbrays[" << ( bbrays ? bbrays->desc() : "-" ) << "]\n"
        << "]CSGFoundry_CreateFromSim_Intersect_Test\n"
        ;
    std::string str = ss.str() ;
    return str ;
}


inline void CSGFoundry_CreateFromSim_Intersect_Test::intersect()
{
    LOG_IF(fatal, !bbrays) << " LVN envvar is required to pick a CSGPrim " ;
    if(!bbrays) return ;

    intersect_alt_rpn(0);
    intersect_alt_cbt(1);
    intersect_std_cbt(2);

    std::cout << bbrays->desc() << "\n" ;
    for(size_t j=0 ; j < isect_count.size() ; j++) std::cout << " isect_count[" << j << "] :"  << isect_count[j] << "\n" ;
    size_t diffcount = compare();
    std::cout << "diffcount " << diffcount << "\n" ;

    NPFold* fold = bbrays->serialize();
    fold->set_meta<size_t>("diffcount", diffcount);
    fold->save("$FOLD", LVN);
}

inline size_t CSGFoundry_CreateFromSim_Intersect_Test::compare()
{
    size_t ni = bbrays->ni ;
    size_t nj = bbrays->nj ;
    size_t diffcount = 0 ;

    for(size_t i=0 ; i < ni ; i++)
    {
        const quad4& a = bbrays->rays[i*nj + 0];
        const quad4& b = bbrays->rays[i*nj + 1];
        const quad4& c = bbrays->rays[i*nj + 2];

        int ii = -1;
        int jj = -1;
        int kk = -1;
        float abc = quad4::maxdiff(a,b,c,&ii,&jj,&kk);

        if(abc > 0.f) diffcount += 1;

        if(abc > 0.f) std::cout
            << " diffcount " <<  std::setw(10) << i
            << " abc " << abc
            << "\n"
            ;
    }
    return diffcount ;
}



inline void CSGFoundry_CreateFromSim_Intersect_Test::intersect_std_cbt(size_t j)
{
    if(!fd) return ;
    CSGNode* first = fd->node.data() + prim->nodeOffset()  ;
    //CSGNode* last  = first         + prim->numNode() - 1 ;

    float4*  plan0 = fd->plan.data();
    qat4*    itra0 = fd->itra.data();

    bool dumpxyz = false ;
    size_t ni = bbrays->ni ;
    size_t nj = bbrays->nj ;


    for(size_t i=0 ; i < ni ; i++)
    {
        size_t idx =  i*nj + j ;
        quad4& p = bbrays->rays[idx];

        float4& isect         = p.q0.f ;  // see sevent::add_simtrace for simtrace layout
        float3* ipos          = p.v1() ; float t_min = p.q1.f.w ;
        float3* ray_origin    = p.v2() ;
        float3* ray_direction = p.v3() ;

        bool valid_isect = intersect_prim(isect, first, plan0, itra0, t_min, *ray_origin, *ray_direction, dumpxyz ) ;
        if( valid_isect )
        {
            isect_count[j] += 1 ;
            *ipos = (*ray_origin) + isect.w*(*ray_direction) ;
        }
    }
}

/**
CSGFoundry_CreateFromSim_Intersect_Test::intersect_alt_cbt
----------------------------------------------------------

This is using the CBT foundry with CSGNode_traits specializations
doing CBT intersection.  The motivation for this is to keep one
foot in the CBT tree without needing an entirely separate impl
from the RPN one.

**/


inline void CSGFoundry_CreateFromSim_Intersect_Test::intersect_alt_cbt(size_t j)
{
    if(!fd) return ;
    CSGNode* first = fd->node.data() + prim->nodeOffset()  ;
    CSGNode* last  = nullptr ;

    float4*  plan0 = fd->plan.data();
    qat4*    itra0 = fd->itra.data();
    sparm*   parm0 = nullptr ;

    bool dumpxyz = false ;
    size_t ni = bbrays->ni ;
    size_t nj = bbrays->nj ;


    for(size_t i=0 ; i < ni ; i++)
    {
        size_t idx =  i*nj + j ;
        quad4& p = bbrays->rays[idx];

        float4& isect         = p.q0.f ;  // see sevent::add_simtrace for simtrace layout
        float3* ipos          = p.v1() ; float t_min = p.q1.f.w ;
        float3* ray_origin    = p.v2() ;
        float3* ray_direction = p.v3() ;

        bool valid_isect = false ;
        intersect_prim_alt<CSGNode_traits>(valid_isect, isect, first, last, plan0, itra0, parm0, t_min, *ray_origin, *ray_direction, dumpxyz ) ;
        if( valid_isect )
        {
            isect_count[j] += 1 ;
            *ipos = (*ray_origin) + isect.w*(*ray_direction) ;
        }
    }
}

inline void CSGFoundry_CreateFromSim_Intersect_Test::intersect_alt_rpn(size_t j)
{
    // TODO: encapsulate some of this
    // HMM: how can an alt_prim know that it is from alt ?
    // it cannot - so need to add methods at the CSGFoundry level
    // to avoid fragility
    if(!fd_alt) return ;

    s_RPN* rpn = fd_alt->rpn ;
    srpn*    first = rpn->node.data() + alt_prim->nodeOffset()  ;
    srpn*    last  = first            + alt_prim->numNode() - 1 ;

    float4*  plan0 = rpn->plan.data();
    qat4*    itra0 = rpn->itra.data();
    sparm*   parm0 = rpn->parm.data();

    bool dumpxyz = false ;

    size_t ni = bbrays->ni ;
    size_t nj = bbrays->nj ;

    for(size_t i=0 ; i < ni ; i++)
    {
        size_t idx =  i*nj + j ;
        quad4& p = bbrays->rays[idx];

        float4& isect         = p.q0.f ;  // see sevent::add_simtrace for simtrace layout
        float3* ipos          = p.v1() ; float t_min = p.q1.f.w ;
        float3* ray_origin    = p.v2() ;
        float3* ray_direction = p.v3() ;

        bool valid_isect = false ;
        intersect_prim_alt<srpn_traits>(valid_isect, isect, first, last, plan0, itra0, parm0, t_min, *ray_origin, *ray_direction, dumpxyz ) ;
        if( valid_isect )
        {
            isect_count[j] += 1 ;
            *ipos = (*ray_origin) + isect.w*(*ray_direction) ;
        }
    }
}







int main(int argc, char** argv)
{
    OPTICKS_LOG(argc, argv);

    CSGFoundry_CreateFromSim_Intersect_Test t ;
    t.intersect();

    std::cout << t.desc() ;

    return 0 ;
}


