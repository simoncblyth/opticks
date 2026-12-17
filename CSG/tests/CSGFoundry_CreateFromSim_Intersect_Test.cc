
/**
CSGFoundry_CreateFromSim_Intersect_Test.cc
===============================================

::

    ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh

    SELECT=mis_exceeds_5 DUMP=1 ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh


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
#include "SCSGMode.h"

#include "s_bb.h"
#include "sbbox_rays.h"
#include "sstr.h"
#include "sn.h"

#include "sparm.h"

// DEBUG_ALT enables asserts in csg_intersect_tree_alt.h -- DO NOT COMMIT WITH DEBUG_ALT defined
#define DEBUG_ALT 1
#define DEBUG_STACK 1
//#define DEBUG_RECORD 1

#ifdef DEBUG_STACK
#include "CSGRec.h"
#endif

#include "s_RPN.h"
#include "srpn.h"
#include "srpn_traits.h"


#include "csg_intersect_leaf_alt.h"
#include "csg_intersect_node_alt.h"
#include "csg_intersect_tree_alt.h"

#include "csg_intersect_leaf.h"
#include "csg_intersect_node.h"
#include "csg_intersect_tree.h"

struct CSGFoundry_CreateFromSim_Intersect_Test
{
    const char* SELECT ;
    SSim*       sim ;

    CSGFoundry* fd_old ;
    CSGFoundry* fd_cbt ;
    CSGFoundry* fd_rpn ;

    const char* LVN_SKIP ;
    const char* LVN ;
    int         NUM ;

    std::vector<std::string> lvn_skip ;

    const sn*      current_root ;
    const char*    current_lvn ;
    int            current_idx ; // count of non-skipped intersected shapes

    const CSGPrim* prim_old ;
    const CSGPrim* prim_cbt ;
    const CSGPrim* prim_rpn ;

    bool           samebb ;

    enum { NJ = 3 } ;

    sbbox_rays*  bbrays ;
    std::array<size_t, NJ> isect_count ;

    size_t total_diff_lvs ;
    size_t total_skip_tri ;


    int4         stackmax = {} ;  // stack entry maxima (measured and heuristic) across all shapes tested
    std::vector<const sn*> select_root ;


    CSGFoundry_CreateFromSim_Intersect_Test();
    void init();
    std::string desc() const ;

    void intersect_all();
    void dump();
    void intersect_lv(unsigned lvid, const char* lvn);
    int4 compare();

    const srpn*    intersect_alt_rpn(size_t j);
    const CSGNode* intersect_alt_cbt(size_t j);
    const CSGNode* intersect_old_cbt(size_t j);
};

inline CSGFoundry_CreateFromSim_Intersect_Test::CSGFoundry_CreateFromSim_Intersect_Test()
    :
    SELECT(ssys::getenvvar("SELECT")),
    sim(SSim::Load()),   // adopted by CSGFoundry
    fd_old(CSGFoundry::CreateFromSim_(CSGMode_OLD)),
    fd_cbt(CSGFoundry::CreateFromSim_(CSGMode_CBT)),
    fd_rpn(CSGFoundry::CreateFromSim_(CSGMode_RPN)),
    LVN_SKIP(ssys::getenvvar("LVN_SKIP")),
    LVN(ssys::getenvvar("LVN")),
    NUM(ssys::getenvint("NUM", 10'000)),
    current_root(nullptr),
    current_lvn(nullptr),
    current_idx(0),
    prim_old(nullptr),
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

    LOG(info) << " fd_old \n" << ( fd_old ? fd_old->desc_findSolidWithPrim() : "-" ) ;
    LOG(info) << " fd_cbt \n" << ( fd_cbt ? fd_cbt->desc_findSolidWithPrim() : "-" ) ;
    LOG(info) << " fd_rpn \n" << ( fd_rpn ? fd_rpn->desc_findSolidWithPrim() : "-" ) ;

}


inline std::string CSGFoundry_CreateFromSim_Intersect_Test::desc() const
{
    std::stringstream ss ;
    ss
        << "[CSGFoundry_CreateFromSim_Intersect_Test\n"
        << "     old/num_lv[" << ( fd_old ? fd_old->getNumLV() : 0 ) << "]\n"
        << "     cbt/num_lv[" << ( fd_cbt ? fd_cbt->getNumLV() : 0 ) << "]\n"
        << "     rpn/num_lv[" << ( fd_rpn ? fd_rpn->getNumLV() : 0 ) << "]\n"
        << "       LVN_SKIP[" << ( LVN_SKIP  ? LVN_SKIP : "-" ) << "]\n"
        << "            LVN[" << ( LVN       ? LVN      : "-" ) << "]\n"
        << "            NUM[" << NUM << "]\n"
        << " total_diff_lvs[" << total_diff_lvs << "]\n"
        << " total_skip_tri[" << total_skip_tri << "]\n"
#ifdef DEBUG_ALT
        << "      DEBUG_ALT[YES]\n"
#else
        << "      DEBUG_ALT[NO]\n"
#endif
#ifdef DEBUG_RECORD
        << "   DEBUG_RECORD[YES]\n"
#else
        << "   DEBUG_RECORD[NO]\n"
#endif
#ifdef DEBUG_STACK
        << "    DEBUG_STACK[YES]\n"
#else
        << "    DEBUG_STACK[NO]\n"
#endif
        << "]CSGFoundry_CreateFromSim_Intersect_Test\n"
        ;
    return ss.str() ;
}


inline void CSGFoundry_CreateFromSim_Intersect_Test::intersect_all()
{
    LOG_IF(fatal, !fd_old) << "CSGFoundry fd_old is null" ;
    LOG_IF(fatal, !fd_cbt) << "CSGFoundry fd_cbt is null" ;
    LOG_IF(fatal, !fd_rpn) << "CSGFoundry fd_rpn is null" ;

    if(!fd_cbt || !fd_rpn || !fd_old )
    {
        LOG(fatal) << "ABORT - THIS TEST REQUIRES CBT+RPN+OLD CSGFoundry" ;
        return ;
    }

    [[maybe_unused]] unsigned num_lv_cbt = fd_cbt->getNumLV();
    [[maybe_unused]] unsigned num_lv_rpn= fd_rpn->getNumLV();
    [[maybe_unused]] unsigned num_lv_old = fd_old->getNumLV();

    assert( num_lv_old == num_lv_cbt );
    assert( num_lv_old == num_lv_rpn );
    unsigned num_lv = num_lv_old ;


    LOG(info) << "iterating over num_lv=" << num_lv << " SELECT [" << ( SELECT ? SELECT : "ALL" ) << "]"  ;
    for(unsigned lvid = 0 ; lvid < num_lv ; lvid++)
    {
        [[maybe_unused]] const char* lvn_cbt = fd_cbt->getLVName(lvid);
        [[maybe_unused]] const char* lvn_rpn = fd_rpn->getLVName(lvid);
        [[maybe_unused]] const char* lvn_old = fd_old->getLVName(lvid);

        assert( lvn_cbt && lvn_rpn && strcmp( lvn_cbt, lvn_rpn ) == 0 );
        assert( lvn_cbt && lvn_old && strcmp( lvn_cbt, lvn_old ) == 0 );
        const char* lvn = lvn_old  ;

        bool skip = false ;
        if(!lvn || lvn[0] == '\0')
        {
            LOG(warning) << "skipping lvid=" << lvid << " with empty/null LV name" ;
            skip = true ;
        }

        if(lvn_skip.size() > 0 && sstr::MatchesElem(lvn, lvn_skip ))
        {
            LOG(warning) << "skipping lvid=" << lvid << " as matches LVN_SKIP name " << ( lvn ? lvn : "-" )  ;
            skip = true ;
        }


        if(LVN && LVN[0] != '\0' && std::strcmp(LVN, "ALL") != 0 && std::strcmp(lvn, LVN) != 0)
        {
            // when LVN envvar is not "ALL" and it does match lvn for this lvid - skip
            skip = true ;
        }

        if(!skip)
        {
            intersect_lv(lvid, lvn);
        }
    }


    std::cout
        << " [stackmax_over_all "
        << " a_mis/a_mts/mis/mts "
        << " " << std::setw(2) << stackmax.x
        << " " << std::setw(2) << stackmax.y
        << " " << std::setw(2) << stackmax.z
        << " " << std::setw(2) << stackmax.w
        << "]\n"
        ;


    if(ssys::getenvbool("DUMP")) dump();

}

/**
CSGFoundry_CreateFromSim_Intersect_Test::intersect_lv
-------------------------------------------------------


**/


inline void CSGFoundry_CreateFromSim_Intersect_Test::intersect_lv(unsigned lvid, const char* lvn)
{
    current_root = sn::GetLVRoot(lvid);
    current_lvn = lvn ;

    prim_rpn = fd_rpn->findPrimWithLVN(lvn);
    prim_cbt = fd_cbt->findPrimWithLVN(lvn);
    prim_old = fd_old->findPrimWithLVN(lvn);

    [[maybe_unused]] const CSGSolid* so_rpn = fd_rpn->findSolidWithPrim(prim_rpn);
    [[maybe_unused]] const CSGSolid* so_cbt = fd_cbt->findSolidWithPrim(prim_cbt);
    [[maybe_unused]] const CSGSolid* so_old = fd_old->findSolidWithPrim(prim_old);

    [[maybe_unused]] const char* so_cbt_label = so_cbt->getLabel();
    [[maybe_unused]] const char* so_rpn_label = so_rpn->getLabel();
    [[maybe_unused]] const char* so_old_label = so_old->getLabel();

    assert( strcmp(so_cbt_label, so_rpn_label) == 0 );
    assert( strcmp(so_old_label, so_rpn_label) == 0 );
    const char* label = so_cbt_label ;

    [[maybe_unused]] char intent_rpn = so_rpn->getIntent();
    [[maybe_unused]] char intent_cbt = so_cbt->getIntent();
    [[maybe_unused]] char intent_old = so_old->getIntent();

    assert( intent_cbt == intent_rpn );
    assert( intent_old == intent_rpn );
    char intent = intent_cbt ;
    assert( intent == 'R' || intent == 'F' || intent == 'T' );

    bool skip_triangulated = true ;
    if(skip_triangulated && intent == 'T')
    {
        total_skip_tri += 1 ;
        return ;
    }

    LOG_IF(fatal, !prim_cbt) << "lvid=" << lvid << " lvn=" << lvn << " has no CSGPrim in fd_cbt" ;
    LOG_IF(fatal, !prim_rpn) << "lvid=" << lvid << " lvn=" << lvn << " has no CSGPrim in fd_rpn" ;
    LOG_IF(fatal, !prim_old) << "lvid=" << lvid << " lvn=" << lvn << " has no CSGPrim in fd_old" ;

    assert(prim_cbt);
    assert(prim_rpn);
    assert(prim_old);

    const float* bb_cbt = prim_cbt->AABB();
    const float* bb_rpn = prim_rpn->AABB();
    const float* bb_old = prim_old->AABB();

    LOG_IF(fatal, !bb_cbt ) << "lvid=" << lvid << " lvn=" << lvn << " has null AABB" ;
    LOG_IF(fatal, !bb_rpn ) << "lvid=" << lvid << " lvn=" << lvn << " has null AABB" ;
    LOG_IF(fatal, !bb_old ) << "lvid=" << lvid << " lvn=" << lvn << " has null AABB" ;

    assert(bb_cbt);
    assert(bb_rpn);
    assert(bb_old);

    samebb = s_bb::AllClose(bb_cbt, bb_rpn, 1e-6f);
    assert(samebb);

    [[maybe_unused]] bool samebb_2 = s_bb::AllClose(bb_cbt, bb_old, 1e-6f);
    assert(samebb_2);

    isect_count.fill(0);
    bbrays = new sbbox_rays(bb_cbt, NUM, NJ);


    // perform three implementations of CSG intersection with the same rays

    const srpn*    root_rpn = intersect_alt_rpn(0);
    const CSGNode* root_cbt = intersect_alt_cbt(1);
    const CSGNode* root_old = intersect_old_cbt(2);

    std::vector<std::string>* j_labels = new std::vector<std::string> {"ALT_RPN", "ALT_CBT", "OLD_CBT" } ;
    //assert( root_cbt == root_old ); // NOPE THEY ARE FROM DIFFERENT FOUNDRY

    [[maybe_unused]] int typecode_rpn = root_rpn->typecode();
    [[maybe_unused]] int typecode_cbt = root_cbt->typecode();
    [[maybe_unused]] int typecode_old = root_old->typecode();

    assert( typecode_rpn == typecode_cbt );
    assert( typecode_rpn == typecode_old );

    int typecode = typecode_rpn ;
    std::string tc_tag = CSG::Tag(typecode);

    // compare intersects from the three impl
    int4 diff = compare();
    if(diff.w > 0) total_diff_lvs += 1 ;

    bool zero_diff = diff.x == 0 && diff.y == 0 && diff.z == 0 && diff.w == 0 ;
    bool consistent_isect =
          isect_count[0] > 0 && isect_count[1] > 0 && isect_count[2] > 0 &&
          isect_count[0] == isect_count[1] && isect_count[1] == isect_count[2] ;
    bool good = consistent_isect && zero_diff ;

#ifdef DEBUG_STACK
    int mis = current_root->max_isect_stack();
    int mts = current_root->max_tranche_stack();

    CSGRec::summarize_and_compact();
    int a_mis = CSGRec::max_entry[current_idx].i.x ;
    int a_mts = CSGRec::max_entry[current_idx].i.y ;
    int x_mis = CSGRec::max_entry[current_idx].i.z ;
    int x_mts = CSGRec::max_entry[current_idx].i.w ;

    [[maybe_unused]] bool a_mis_exceeds_mis = a_mis > mis ;
    [[maybe_unused]] bool a_mts_exceeds_mts = a_mts > mts ;
    [[maybe_unused]] bool mis_exceeds_5 = mis > 5 ;
    [[maybe_unused]] bool mts_exceeds_5 = mts > 5 ;

    stackmax.x = max(stackmax.x, a_mis );
    stackmax.y = max(stackmax.y, a_mts );
    stackmax.z = max(stackmax.z, mis );
    stackmax.w = max(stackmax.w, mts );

    bool select = false ;
    if(     SELECT == nullptr)                     select = true ;
    else if(strcmp(SELECT,"ALL")==0)               select = true ;
    else if(strcmp(SELECT,"all")==0)               select = true ;
    else if(strcmp(SELECT,"a_mis_exceeds_mis")==0) select = a_mis_exceeds_mis ;
    else if(strcmp(SELECT,"a_mts_exceeds_mts")==0) select = a_mts_exceeds_mts ;
    else if(strcmp(SELECT,"exceeds")==0)           select = a_mts_exceeds_mts || a_mis_exceeds_mis ;
    else if(strcmp(SELECT,"mis_exceeds_5")==0)     select = mis_exceeds_5 ;
    else if(strcmp(SELECT,"mts_exceeds_5")==0)     select = mts_exceeds_5 ;
#else
    bool select = true ;
#endif
    if(select) select_root.push_back(current_root);

    if(select) std::cout
        << " idx[" << std::setw(3) << current_idx << "]"
        << " lvid[" << std::setw(3) << lvid << "]"
        << " [" << std::setw(3) << label << "] "
        << "isect("
        << (*j_labels)[0]
        << ","
        << (*j_labels)[1]
        << ","
        << (*j_labels)[2]
        << ")["
        << " " << std::setw(6) << isect_count[0]
        << " " << std::setw(6) << isect_count[1]
        << " " << std::setw(6) << isect_count[2]
        << "]"
#ifdef DIFF_SPLIT
        << " diff(ab,bc,ac,abc)["
        << " " << std::setw(6) << diff.x
        << " " << std::setw(6) << diff.y
        << " " << std::setw(6) << diff.z
        << " " << std::setw(6) << diff.w
        << "]"
#else
        << " diff [" << std::setw(6) << diff.w << "]"
#endif
        << " good [" <<( good ? "Y" : "N") << "]"
#ifdef DEBUG_STACK
        << " CSGRec::max_entry a_mis/mts,x_mis/mts ["
        <<  " " << std::setw(2) << a_mis
        <<  " " << std::setw(2) << a_mts
        <<  " " << std::setw(6) << x_mis
        <<  " " << std::setw(6) << x_mts
        << "]"
        << " mis/mts  ["
        << " " << std::setw(2) << mis
        << " " << std::setw(2) << mts
        << "]"
#endif
        << " tag " << std::setw(2) << tc_tag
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

    current_idx += 1 ;
}

inline void CSGFoundry_CreateFromSim_Intersect_Test::dump()
{
    for(size_t i=0 ; i < select_root.size() ; i++)
    {
        const sn* root = select_root[i];
        std::cout << root->render_typetag() << "\n" ;
    }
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

inline const CSGNode* CSGFoundry_CreateFromSim_Intersect_Test::intersect_old_cbt(size_t j)
{
    if(!fd_old || !prim_old) return nullptr ;

    const CSGNode* first = fd_old->node.data() + prim_old->nodeOffset() ;
    const CSGNode* root = first ;

    float4*  plan0 = fd_old->plan.data();
    qat4*    itra0 = fd_old->itra.data();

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
    return root ;
}

inline const CSGNode* CSGFoundry_CreateFromSim_Intersect_Test::intersect_alt_cbt(size_t j)
{
    if(!fd_cbt || !prim_cbt) return nullptr ;
    const CSGNode* first = fd_cbt->node.data() + prim_cbt->nodeOffset() ;
    const CSGNode* last  = nullptr ;
    const CSGNode* root = CSGNode_traits::GetRoot(first, last);
    assert( root == first );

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
    return root ;
}

inline const srpn* CSGFoundry_CreateFromSim_Intersect_Test::intersect_alt_rpn(size_t j)
{
    if(!fd_rpn || !prim_rpn || !fd_rpn->rpn ) return nullptr ;

    const srpn*  first = fd_rpn->rpn->node.data() + prim_rpn->nodeOffset() ;
    const srpn*  last  = first                    + prim_rpn->numNode() - 1 ;
    const srpn*  root = srpn_traits::GetRoot(first, last);
    assert( root == last ); // NOT EXPECTING ANY BARE LISTNODE

    float4*  plan0 = fd_rpn->rpn->plan.data();
    qat4*    itra0 = fd_rpn->rpn->itra.data();
    sparm*   parm0 = fd_rpn->rpn->parm.data();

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
    return root ;
}

int main(int argc, char** argv)
{
    OPTICKS_LOG(argc, argv);

    CSGFoundry_CreateFromSim_Intersect_Test t ;
    t.intersect_all();

    std::cout << t.desc() ;

    return 0 ;
}


