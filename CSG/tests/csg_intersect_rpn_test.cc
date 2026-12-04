/**
csg_intersect_rpn_test.cc : CPU test of CUDA RPN intersect impl
=================================================================

* loads stree.h
* populate s_RPN with the CSG nodes of a single LVID volume - picked via envvar
* intersect ray with the RPN serialized nodes

TODO:

1. access bbox somehow to automate disposition of testing intersect rays - allow 2D and 3D modes
2. use simtrace format for the intersects
3. script to make pyvista 3D and 2D presentations of intersect positions


**/

#include "ssys.h"
#include "sstr.h"
#include "stree.h"
#include "sn.h"
#include "sprim.h"
#include "s_RPN.h"

#include "sparm.h"
#include "csg_intersect_leaf_alt.h"
#include "csg_intersect_node_alt.h"
#include "csg_intersect_tree_alt.h"

#include "sbbox_rays.h"


struct csg_intersect_rpn_test
{
    enum { NJ = 1 } ;

    const stree* st ;
    s_RPN*      rpn ;
    std::vector<sprim> prim ;

    csg_intersect_rpn_test(const stree* st_);

    void add_lvid(int lvid);
    void intersect_one(int primIdx);
    void intersect(int primIdx);
};


inline csg_intersect_rpn_test::csg_intersect_rpn_test(const stree* st_)
    :
    st(st_),
    rpn(new s_RPN)
{
}

/**
csg_intersect_rpn_test::add_lvid
----------------------------------

Add CSG nodes of first lvid volume into the s_RPN geometry

1. find first structural snode.h with provided lvid
2. find sn.h root csg node with lvid
3. get constituent sn nodes in postfixorder (like postorder with listnode special cased)
4. add constituent sn nodes including root to s_RPN which converts to srpn.h

**/

inline void csg_intersect_rpn_test::add_lvid(int lvid)
{
    bool strip = true ;
    std::string soname = st->get_lvid_soname(lvid, strip);

    std::vector<snode> nodes ;                 // structural volume nodes with the LVID, could be thousands
    st->find_lvid_nodes_(nodes, lvid, 'N') ;   // N:all R:rem-subset T:tri-subset
    int ns = nodes.size();
    assert( ns > 0 );
    const snode& node = nodes[0] ;

    // CSGImport::importPrim_RPN
    const sn* rt = sn::GetLVRoot(lvid);
    assert(rt);

    std::vector<const sn*> nds ;
    rt->postfixorder(nds);   // postfix order is like postorder but with special handling of listnode
    int nn = nds.size();

    std::cout
        << "csg_intersect_rpn_test::add_lvid"
        << " lvid " << std::setw(3) << lvid
        << " soname [" << soname << "]"
        << " ns " << ns << "(total structural nodes, aka volumes)"
        << " nn " << nn << "(total constituent csg nodes)"
        << "\n"
        ;

    std::ostream* out = nullptr ;

    sprim pr = {};
    pr.lvid = lvid ;
    pr.soname = soname ;
    pr.numNode = nn ;
    pr.nodeOffset = rpn->node.size();

    for(int i=0 ; i < nn ; i++)
    {
        const sn* nd = nds[i];
        assert(nd);
        int  typecode = nd->typecode ;
        bool leaf = CSG::IsLeaf(typecode) ;  // primitive (ie not operator or listnode)

        //  CSGImport::importNode
        std::array<double,6> bb ;
        double* aabb = leaf ? bb.data() : nullptr ;

        std::ostream* out = nullptr ;
        stree::VTR* t_stack = nullptr ;

        const Tran<double>* tv = leaf ? st->get_combined_tran_and_aabb( aabb, node, nd, out, t_stack ) : nullptr ;
        const double* v_data = tv ? glm::value_ptr(tv->v) : nullptr ;

        rpn->add_node( nd, v_data );

        if(aabb && !nd->is_complement_primitive()) s_bb::IncludeAABB( pr.bbox.data(), aabb, out );

    }
    std::cout << rpn->desc() << "\n" ;
    std::cout << pr.desc() << "\n" ;
    prim.push_back(pr);
}


inline void csg_intersect_rpn_test::intersect_one(int primIdx)
{
    const sprim& pr = prim[primIdx];

    srpn*    node0 = rpn->node.data();
    srpn*    first = node0 + pr.nodeOffset ;
    srpn*    last  = first + pr.numNode - 1 ;

    // in RPN serialization root node is last, unlike CBT where root is first
    // HMM: s_RPN should collect sprim perhaps ?

    float4*  plan0 = rpn->plan.data();
    qat4*    itra0 = rpn->itra.data();
    sparm*   parm0 = rpn->parm.data();
    bool dumpxyz = false ;


    float t_min = 0.f ;
    float3 ray_origin    = make_float3(0.f, 0.f, 0.f);
    float3 ray_direction = make_float3(0.f, 0.f, 1.f);
    bool valid_isect = false ;
    float4 isect = make_float4( 0.f, 0.f, 0.f, 0.f);

    intersect_tree_alt<srpn_traits>(valid_isect, isect, first, last, plan0, itra0, parm0, t_min, ray_origin, ray_direction, dumpxyz ) ;

    std::cout
        << " isect " << ( valid_isect ? "Y" : "N" )
        << " ( "
        << std::setw(10) << std::fixed << std::setprecision(3) << isect.x
        << std::setw(10) << std::fixed << std::setprecision(3) << isect.y
        << std::setw(10) << std::fixed << std::setprecision(3) << isect.z
        << std::setw(10) << std::fixed << std::setprecision(3) << isect.w
        << " ) "
        << "\n"
        ;
}

inline void csg_intersect_rpn_test::intersect(int primIdx)
{
    const sprim& pr = prim[primIdx];

    int NI = ssys::getenvint("NUM", 1'000'000 );

    sbbox_rays bbr(pr.bbox.data(), NI, NJ );

    srpn*    node0 = rpn->node.data();
    srpn*    first = node0 + pr.nodeOffset ;
    srpn*    last  = first + pr.numNode - 1 ;

    // in RPN serialization root node is last, unlike CBT where root is first
    // HMM: s_RPN should collect sprim perhaps ?

    float4*  plan0 = rpn->plan.data();
    qat4*    itra0 = rpn->itra.data();
    sparm*   parm0 = rpn->parm.data();

    bool dumpxyz = false ;
    std::array<size_t, 1> isect_count = {} ;

    for(size_t i=0 ; i < bbr.ni ; i++)
    {
        for(size_t j=0 ; j < bbr.nj ; j++)
        {
            size_t idx = i*bbr.nj + j ;
            quad4& p = bbr.rays[idx];

            float4& isect = p.q0.f ; // see sevent::add_simtrace for simtrace layout
            float3* ipos = p.v1();  float t_min = p.q1.f.w ;
            float3* ray_origin = p.v2() ;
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

    std::cout << bbr.desc() << "\n" ;
    for(size_t j=0 ; j < bbr.nj ; j++) std::cout << "isect_count[" << j << "] " << isect_count[j] << "\n" ;
    bbr.save("$FOLD", pr.soname.c_str());
}


int main()
{
    stree* st = stree::Load();
    assert(st);

    const char* LVN = ssys::getenvvar("LVN");
    bool starting = false ; // false:exact name
    int lvid = st->find_lvid(LVN, starting );
    assert( lvid > -1);

    csg_intersect_rpn_test t(st) ;
    t.add_lvid(lvid);

    t.intersect(0);

    return 0 ;
}


