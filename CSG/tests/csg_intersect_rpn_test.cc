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
#include "s_RPN.h"

#include "sparm.h"
#include "csg_intersect_leaf_alt.h"
#include "csg_intersect_node_alt.h"
#include "csg_intersect_tree_alt.h"


struct csg_intersect_rpn_test
{
    const stree* st ;
    s_RPN*      rpn ;

    csg_intersect_rpn_test();

    void add_lvid(int lvid);
    void intersect();
};


inline csg_intersect_rpn_test::csg_intersect_rpn_test()
    :
    st(stree::Load()),
    rpn(new s_RPN)
{
    assert(st);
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
    }
    std::cout << rpn->desc() << "\n" ;
}


inline void csg_intersect_rpn_test::intersect()
{
    bool valid_isect = false ;
    float4 isect = make_float4( 0.f, 0.f, 0.f, 0.f);

    srpn*    node = rpn->node.data();
    float4*  plan = rpn->plan.data();
    qat4*    itra = rpn->itra.data();
    sparm*   parm = rpn->parm.data();

    float t_min = 0.f ;
    float3 ray_origin    = make_float3(0.f, 0.f, 0.f);
    float3 ray_direction = make_float3(0.f, 0.f, 1.f);
    bool dumpxyz = false ;

    intersect_tree_alt<srpn_traits>(valid_isect, isect, node, plan, itra, parm, t_min, ray_origin, ray_direction, dumpxyz ) ;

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

int main()
{
    int LVID = ssys::getenvint("LVID", 0);

    csg_intersect_rpn_test t ;
    t.add_lvid(LVID);
    t.intersect();

    return 0 ;
}


