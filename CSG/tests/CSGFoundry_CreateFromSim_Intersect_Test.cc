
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


// enable copious debug in csg_intersect_tree_alt.h -- DO NOT COMMIT WITH DEBUG_ALT defined
//#define DEBUG_ALT 1

#include "csg_intersect_leaf_alt.h"
#include "csg_intersect_node_alt.h"
#include "csg_intersect_tree_alt.h"

#include "csg_intersect_leaf.h"
#include "csg_intersect_node.h"
#include "csg_intersect_tree.h"

struct CSGFoundry_CreateFromSim_Intersect_Test
{
    SSim*       sim ;
    CSGFoundry* fd_cbt ;
    CSGFoundry* fd_rpn ;

    const char* LVN_SKIP ;
    const char* LVN ;
    int         NUM ;

    std::vector<std::string> lvn_skip ;

    const char*    current_lvn ;
    const CSGPrim* prim_cbt ;
    const CSGPrim* prim_rpn ;
    bool           samebb ;

    enum { NJ = 3 } ;

    sbbox_rays*  bbrays ;
    std::array<size_t, NJ> isect_count ;

    size_t total_diff_lvs ;
    size_t total_skip_tri ;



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
    fd_cbt(CSGFoundry::CreateFromSim()), // adopts SSim::INSTANCE
    fd_rpn(fd_cbt ? fd_cbt->getAlt() : nullptr),
    LVN_SKIP(ssys::getenvvar("LVN_SKIP")),
    LVN(ssys::getenvvar("LVN")),
    NUM(ssys::getenvint("NUM", 10'000)),
    current_lvn(nullptr),
    prim_cbt(nullptr),
    prim_rpn(nullptr),
    samebb(false),
    bbrays(nullptr),
    isect_count{{0, 0, 0}},
    total_diff_lvs(0),
    total_skip_tri(0)
{
    init();
}


inline void CSGFoundry_CreateFromSim_Intersect_Test::init()
{
    if(LVN_SKIP) sstr::Split(LVN_SKIP,',', lvn_skip);

    LOG(info) << " fd_cbt \n" << ( fd_cbt ? fd_cbt->desc_findSolidWithPrim() : "-" ) ;
    LOG(info) << " fd_rpn \n" << ( fd_rpn ? fd_rpn->desc_findSolidWithPrim() : "-" ) ;

}


inline std::string CSGFoundry_CreateFromSim_Intersect_Test::desc() const
{
    std::stringstream ss ;
    ss
        << "[CSGFoundry_CreateFromSim_Intersect_Test\n"
        << "         num_lv[" << ( fd_cbt ? fd_cbt->getNumLV() : 0 ) << "]\n"
        << "       LVN_SKIP[" << ( LVN_SKIP  ? LVN_SKIP : "-" ) << "]\n"
        << "            LVN[" << ( LVN       ? LVN      : "-" ) << "]\n"
        << "            NUM[" << NUM << "]\n"
        << " total_diff_lvs[" << total_diff_lvs << "]\n"
        << " total_skip_tri[" << total_skip_tri << "]\n"
        << "]CSGFoundry_CreateFromSim_Intersect_Test\n"
        ;
    return ss.str() ;
}


inline void CSGFoundry_CreateFromSim_Intersect_Test::intersect_all()
{
    LOG_IF(fatal, !fd_cbt) << "CSGFoundry fd_cbt is null" ;
    LOG_IF(fatal, !fd_rpn) << "CSGFoundry fd_rpn is null" ;
    if(!fd_cbt || !fd_rpn)
    {
        LOG(fatal) << "ABORT - THIS TEST REQUIRES BOTH CBT AND RPN CSGFoundry" ;
        return ;
    }

    unsigned num_lv = fd_cbt->getNumLV();
    unsigned num_lv_2 = fd_rpn->getNumLV();
    LOG(info) << "iterating over num_lv=" << num_lv ;
    assert( num_lv == num_lv_2 );

    for(unsigned lvid = 0 ; lvid < num_lv ; lvid++)
    {
        const char* lvn = fd_cbt->getLVName(lvid);
        const char* lvn_2 = fd_rpn->getLVName(lvid);
        assert( lvn && lvn_2 && strcmp( lvn, lvn_2 ) == 0 );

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
    prim_cbt = fd_cbt->findPrimWithLVN(lvn);
    prim_rpn = fd_rpn->findPrimWithLVN(lvn);

    const CSGSolid* so_cbt = fd_cbt->findSolidWithPrim(prim_cbt);
    const CSGSolid* so_rpn = fd_rpn->findSolidWithPrim(prim_rpn);

    char intent_cbt = so_cbt->getIntent();
    char intent_rpn = so_rpn->getIntent();
    assert( intent_cbt == intent_rpn );
    char intent = intent_cbt ;

    bool skip_triangulated = true ;
    if(skip_triangulated && intent == 'T')
    {
        total_skip_tri += 1 ;
        return ;
    }

    LOG_IF(fatal, !prim_cbt) << "lvid=" << lvid << " lvn=" << lvn << " has no CSGPrim in fd_cbt" ;
    LOG_IF(fatal, !prim_rpn) << "lvid=" << lvid << " lvn=" << lvn << " has no CSGPrim in fd_rpn" ;
    assert(prim_cbt);
    assert(prim_rpn);

    const float* bb_cbt = prim_cbt->AABB();
    const float* bb_rpn = prim_rpn->AABB();

    LOG_IF(fatal, !bb_cbt ) << "lvid=" << lvid << " lvn=" << lvn << " has null AABB" ;
    LOG_IF(fatal, !bb_rpn ) << "lvid=" << lvid << " lvn=" << lvn << " has null AABB" ;
    assert(bb_cbt);
    assert(bb_rpn);

    samebb = s_bb::AllClose(bb_cbt, bb_rpn, 1e-6f);
    assert(samebb);

    isect_count.fill(0);
    bbrays = new sbbox_rays(bb_cbt, NUM, NJ);

    intersect_alt_rpn(0);
    intersect_alt_cbt(1);
    intersect_std_cbt(2);

    std::vector<std::string>* j_labels = new std::vector<std::string> {"ALT_RPN", "ALT_CBT", "STD_CBT" } ;

    int4 diff = compare();
    if(diff.w > 0) total_diff_lvs += 1 ;

    // << "samebb[" << ( samebb ? "Y" : "N" ) << "]"


    bool consistent_isect =
          isect_count[0] > 0 && isect_count[1] > 0 && isect_count[2] > 0 &&
          isect_count[0] == isect_count[1] && isect_count[1] == isect_count[2] ;
    bool zero_diff = diff.x == 0 && diff.y == 0 && diff.z == 0 && diff.w == 0 ;
    bool looks_good = consistent_isect && zero_diff ;

    //if(!looks_good)
    std::cout
        << "--- lvid[" << std::setw(3) << lvid << "]"
        << " [" << intent << "] "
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
        << " looks_good [" <<( looks_good ? "YES" : "NO ") << "]"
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
    if(!fd_cbt || !prim_cbt) return ;

    CSGNode* first = fd_cbt->node.data() + prim_cbt->nodeOffset() ;
    float4*  plan0 = fd_cbt->plan.data();
    qat4*    itra0 = fd_cbt->itra.data();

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
    if(!fd_cbt || !prim_cbt) return ;
    CSGNode* first = fd_cbt->node.data() + prim_cbt->nodeOffset() ;
    CSGNode* last  = nullptr ;

    float4*  plan0 = fd_cbt->plan.data();
    qat4*    itra0 = fd_cbt->itra.data();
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
    if(!fd_rpn || !prim_rpn) return ;

    s_RPN* rpn   = fd_rpn->rpn ;
    srpn*  first = rpn->node.data() + prim_rpn->nodeOffset() ;
    srpn*  last  = first            + prim_rpn->numNode() - 1 ;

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


