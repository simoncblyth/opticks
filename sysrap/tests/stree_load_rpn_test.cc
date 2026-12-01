/**
stree_load_rpn_test.cc
========================

::

    ~/o/sysrap/tests/stree_load_rpn_test.sh

    LVID=269 ~/o/sysrap/tests/stree_load_rpn_test.sh run


**/

#include "ssys.h"
#include "sstr.h"
#include "stree.h"
#include "sn.h"

#include "s_RPN.h"


struct stree_load_rpn_test
{
    const stree* st ;

    stree_load_rpn_test();
    void init();

    int desc() const ;
    int desc_prim() const ;
    int lvid(int lvid) const ;

    int test() const ;

};


inline stree_load_rpn_test::stree_load_rpn_test()
    :
    st(stree::Load())
{
    init();
}

inline void stree_load_rpn_test::init()
{
    if( st == nullptr ) std::cout << "stree_load_rpn_test::init FAILED TO LOAD TREE \n" ;

    std::cout << "[stree_load_test::init\n" ;
    std::cout << ( st ? st->desc_id() : "-" ) << "\n" ;
    std::cout << "]stree_load_test::init\n" ;
}

inline int stree_load_rpn_test::desc() const
{
    std::cout << st->desc() << "\n" ;
    return 0 ;
}

inline int stree_load_rpn_test::desc_prim() const
{
     std::cout << st->desc_prim();
     return 0 ;
}


inline int stree_load_rpn_test::lvid(int lvid) const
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
         << " lvid " << std::setw(3) << lvid
         << " soname [" << soname << "]"
         << " ns " << ns << "(total structural nodes, aka volumes)"
         << " nn " << nn << "(total constituent csg nodes)"
         << "\n"
         ;


    s_RPN* rpn = new s_RPN ;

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


    return 0 ;
}







inline int stree_load_rpn_test::test() const
{
    int LVID = ssys::getenvint("LVID",  0);
    int rc = 0 ;
    const char* test = "lvid" ;
    const char* TEST = ssys::getenvvar("TEST", test) ;
    bool ALL = strcmp(TEST, "ALL") == 0 ;

    if(ALL||strcmp(TEST, "desc") == 0)       rc += desc();
    if(ALL||strcmp(TEST, "desc_prim") == 0)  rc += desc_prim();
    if(ALL||strcmp(TEST, "lvid") == 0)       rc += lvid(LVID);

    return rc ;
}

int main()
{
    stree_load_rpn_test t ;
    return t.test() ;
}


