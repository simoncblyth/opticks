
/**
CSGFoundry_CreateFromSim_Intersect_Test.cc
===============================================

~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh


Creates CSGFoundry from SSim and SSim/stree

1. SSim::Load
2. populates CSGFoundry with CSGFoundry::CreateFromSim using
   the SSim that CSGFoundry instanciation adopts
3. saves CSGFoundry to $FOLD

**/

#include <csignal>
#include <cstring>
#include <string>
#include <array>
#include <iomanip>
#include <iostream>
#include <sstream>

#include "OPTICKS_LOG.hh"
#include "SSim.hh"
#include "spath.h"
#include "stree.h"
#include "CSGFoundry.h"

#include "s_bb.h"
#include "sbbox_rays.h"
#include "sstr.h"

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

    const char* LVN_SKIP ;
    const char* LVN ;
    int         NUM ;

    std::vector<std::string> lvn_skip ;

    const char*    current_lvn ;
    const CSGPrim* prim ;
    const CSGPrim* alt_prim ;
    bool           samebb ;

    enum { NJ = 3 } ;

    sbbox_rays*  bbrays ;
    std::array<size_t, NJ> isect_count ;
    size_t total_diff_lvs ;

    CSGFoundry_CreateFromSim_Intersect_Test();
    void init();
    std::string desc() const ;

    void intersect_all();
    void intersect_lv(unsigned lvid, const char* lvn);
    int4 compare();

    void intersect_alt_rpn(size_t j);
    void intersect_alt_cbt(size_t j);
    void intersect_std_cbt(size_t j);
};

inline CSGFoundry_CreateFromSim_Intersect_Test::CSGFoundry_CreateFromSim_Intersect_Test()
    :
    sim(SSim::Load()),
    fd(CSGFoundry::CreateFromSim()), // adopts SSim::INSTANCE
    fd_alt(fd ? fd->getAlt() : nullptr),
    LVN_SKIP(ssys::getenvvar("LVN_SKIP")),
    LVN(ssys::getenvvar("LVN")),
    NUM(ssys::getenvint("NUM", 10'000)),
    current_lvn(nullptr),
    prim(nullptr),
    alt_prim(nullptr),
    samebb(false),
    bbrays(nullptr),
    isect_count{{0, 0, 0}},
    total_diff_lvs(0)
{
    init();
}


inline void CSGFoundry_CreateFromSim_Intersect_Test::init()
{
    if(!LVN_SKIP) return ;
    sstr::Split(LVN_SKIP,',', lvn_skip);
}


inline std::string CSGFoundry_CreateFromSim_Intersect_Test::desc() const
{
    std::stringstream ss ;
    ss
        << "[CSGFoundry_CreateFromSim_Intersect_Test\n"
        << "         num_lv[" << ( fd ? fd->getNumLV() : 0 ) << "]\n"
        << "       LVN_SKIP[" << ( LVN_SKIP  ? LVN_SKIP : "-" ) << "]\n"
        << "            LVN[" << ( LVN       ? LVN      : "-" ) << "]\n"
        << "            NUM[" << NUM << "]\n"
        << " total_diff_lvs[" << total_diff_lvs << "]\n"
        << "]CSGFoundry_CreateFromSim_Intersect_Test\n"
        ;
    return ss.str() ;
}


inline void CSGFoundry_CreateFromSim_Intersect_Test::intersect_all()
{
    LOG_IF(fatal, !fd)     << "CSGFoundry fd is null" ;
    LOG_IF(fatal, !fd_alt) << "CSGFoundry fd_alt is null" ;
    if(!fd || !fd_alt)
    {
        LOG(fatal) << "ABORT - THIS TEST REQUIRES BOTH STANDARD AND ALT CSGFoundry" ;
        return ;
    }

    unsigned num_lv = fd->getNumLV();
    LOG(info) << "iterating over num_lv=" << num_lv ;

    for(unsigned lvid = 0 ; lvid < num_lv ; lvid++)
    {
        const char* lvn = fd->getLVName(lvid);
        if(!lvn || lvn[0] == '\0')
        {
            LOG(warning) << "skipping lvid=" << lvid << " with empty/null LV name" ;
            continue ;
        }

        if(lvn_skip.size() > 0 && sstr::MatchesElem(lvn, lvn_skip ))
        {
            LOG(warning) << "skipping lvid=" << lvid << " as matches LVN_SKIP name " << ( lvn ? lvn : "-" )  ;
            continue ;
        }


        if(LVN && LVN[0] != '\0' && std::strcmp(LVN, "ALL") != 0 && std::strcmp(lvn, LVN) != 0)
        {
            // when LVN envvar is not "ALL" and it does match lvn for this lvid - skip
            continue ;
        }

        intersect_lv(lvid, lvn);
    }
}

inline void CSGFoundry_CreateFromSim_Intersect_Test::intersect_lv(unsigned lvid, const char* lvn)
{
    current_lvn = lvn ;
    prim = fd->findPrimWithLVN(lvn);
    alt_prim = fd_alt ? fd_alt->findPrimWithLVN(lvn) : nullptr ;

    if(!prim)
    {
        LOG(warning) << "lvid=" << lvid << " lvn=" << lvn << " has no CSGPrim in fd" ;
        return ;
    }

    const float* bb = prim->AABB();
    const float* alt_bb = alt_prim ? alt_prim->AABB() : nullptr ;
    samebb = s_bb::AllClose(bb, alt_bb, 1e-6f);

    if(!bb)
    {
        LOG(warning) << "lvid=" << lvid << " lvn=" << lvn << " has null AABB" ;
        return ;
    }

    isect_count.fill(0);
    bbrays = new sbbox_rays(bb, NUM, NJ);

    intersect_alt_rpn(0);
    intersect_alt_cbt(1);
    intersect_std_cbt(2);
    std::vector<std::string>* j_labels = new std::vector<std::string> {"ALT_RPN", "ALT_CBT", "STD_CBT" } ;

    int4 diff = compare();
    if(diff.w > 0) total_diff_lvs += 1 ;

    assert(samebb);
    // << "samebb[" << ( samebb ? "Y" : "N" ) << "]"


    bool consistent_isect =
          isect_count[0] > 0 && isect_count[1] > 0 && isect_count[2] > 0 &&
          isect_count[0] == isect_count[1] && isect_count[1] == isect_count[2] ;
    bool zero_diff = diff.x == 0 && diff.y == 0 && diff.z == 0 && diff.w == 0 ;
    bool looks_fine = consistent_isect && zero_diff ;

    if(!looks_fine) std::cout
        << "--- lvid[" << std::setw(3) << lvid << "]"
        << "isect("
        << (*j_labels)[0]
        << ","
        << (*j_labels)[1]
        << ","
        << (*j_labels)[2]
        << ")["
        << " " << std::setw(8) << isect_count[0]
        << " " << std::setw(8) << isect_count[1]
        << " " << std::setw(8) << isect_count[2]
        << "]"
        << " diff(ab,bc,ac,abc)["
        << " " << std::setw(8) << diff.x
        << " " << std::setw(8) << diff.y
        << " " << std::setw(8) << diff.z
        << " " << std::setw(8) << diff.w
        << "]"
        << " LVN[" << lvn << "] "
        << "\n"
        ;


    NPFold* fold = bbrays->serialize();
    NP* simtrace = fold->get_("simtrace");
    simtrace->labels = j_labels ;

    fold->set_meta<unsigned>("lvid", lvid);
    fold->set_meta<std::string>("lvn", lvn);
    fold->set_meta<int>("diff_ab", diff.x);
    fold->set_meta<int>("diff_bc", diff.y);
    fold->set_meta<int>("diff_ac", diff.z);
    fold->set_meta<int>("diff_abc", diff.w);

    fold->save("$FOLD", lvn);

    delete fold ;
    delete bbrays ;
    bbrays = nullptr ;
}

inline int4 CSGFoundry_CreateFromSim_Intersect_Test::compare()
{
    size_t ni = bbrays->ni ;
    size_t nj = bbrays->nj ;

    int4 diff = make_int4(0,0,0,0) ;
    float eps = 0.f ;

    for(size_t i = 0 ; i < ni ; i++)
    {
        const quad4& a = bbrays->rays[i*nj + 0];
        const quad4& b = bbrays->rays[i*nj + 1];
        const quad4& c = bbrays->rays[i*nj + 2];

        float ab = quad4::maxdiff(a,b);
        float bc = quad4::maxdiff(b,c);
        float ac = quad4::maxdiff(a,c);
        float abc = quad4::maxdiff(a,b,c);

        if(ab > eps) diff.x += 1 ;
        if(bc > eps) diff.y += 1 ;
        if(ac > eps) diff.z += 1 ;
        if(abc > eps) diff.w += 1;
    }
    return diff ;
}

inline void CSGFoundry_CreateFromSim_Intersect_Test::intersect_std_cbt(size_t j)
{
    if(!fd || !prim) return ;
    CSGNode* first = fd->node.data() + prim->nodeOffset() ;

    float4*  plan0 = fd->plan.data();
    qat4*    itra0 = fd->itra.data();

    bool dumpxyz = false ;
    size_t ni = bbrays->ni ;
    size_t nj = bbrays->nj ;

    for(size_t i = 0 ; i < ni ; i++)
    {
        size_t idx = i*nj + j ;
        quad4& p = bbrays->rays[idx];

        float4& isect         = p.q0.f ;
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

inline void CSGFoundry_CreateFromSim_Intersect_Test::intersect_alt_cbt(size_t j)
{
    if(!fd || !prim) return ;
    CSGNode* first = fd->node.data() + prim->nodeOffset() ;
    CSGNode* last  = nullptr ;

    float4*  plan0 = fd->plan.data();
    qat4*    itra0 = fd->itra.data();
    sparm*   parm0 = nullptr ;

    bool dumpxyz = false ;
    size_t ni = bbrays->ni ;
    size_t nj = bbrays->nj ;

    for(size_t i = 0 ; i < ni ; i++)
    {
        size_t idx = i*nj + j ;
        quad4& p = bbrays->rays[idx];

        float4& isect         = p.q0.f ;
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
    if(!fd_alt || !alt_prim) return ;

    s_RPN* rpn   = fd_alt->rpn ;
    srpn*  first = rpn->node.data() + alt_prim->nodeOffset() ;
    srpn*  last  = first            + alt_prim->numNode() - 1 ;

    float4*  plan0 = rpn->plan.data();
    qat4*    itra0 = rpn->itra.data();
    sparm*   parm0 = rpn->parm.data();

    bool dumpxyz = false ;

    size_t ni = bbrays->ni ;
    size_t nj = bbrays->nj ;

    for(size_t i = 0 ; i < ni ; i++)
    {
        size_t idx = i*nj + j ;
        quad4& p = bbrays->rays[idx];

        float4& isect         = p.q0.f ;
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
    t.intersect_all();

    std::cout << t.desc() ;

    return 0 ;
}


