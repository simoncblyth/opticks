/**
CSGFoundry_CreateFromSim_CSGPrim_Test.cc
=========================================

Creates CSGFoundry from SSim and SSim/stree

bbox_primspec_prim_consistency_test
    Check that bbox floats from SCSGPrimSpec match those from CSGPrim

bbox_compare_test
    Check bbox by comparison of CSGPrim bbox and Geant4 triangulated vtx range


**/

#include <csignal>
#include "OPTICKS_LOG.hh"
#include "SSim.hh"
#include "spath.h"
#include "stree.h"
#include "CSGFoundry.h"
#include "SScene.h"
#include "s_bb.h"
#include "ssys.h"


struct CSGFoundry_CreateFromSim_CSGPrim_Test
{
    const char* SELECT ;
    SSim*         sim ;
    CSGFoundry*    fd ;
    SScene*        sc ;

    CSGFoundry_CreateFromSim_CSGPrim_Test();
    void init();

    int bbox_test();
    int bbox_test(unsigned gas_idx);

    int bbox_primspec_prim_consistency_test();
    int bbox_primspec_prim_consistency_test(unsigned gas_idx);

    //int bbox_tighten_test();
    //int bbox_tighten_test(unsigned gas_idx);

    int bbox_compare_test();
    int bbox_compare_test(unsigned gas_idx, int* meta, float* bbs, int nj, int nk );

};


inline CSGFoundry_CreateFromSim_CSGPrim_Test::CSGFoundry_CreateFromSim_CSGPrim_Test()
    :
    SELECT(ssys::getenvvar("SELECT")),
    sim(SSim::Load()),              // below CSGFoundry adopts SSim::INSTANCE
    fd(CSGFoundry::CreateFromSim()), // CSGMode of the foundry depends on OPTICKS_CSG_MODE
    sc(fd->getScene())
{
    init();
}

void CSGFoundry_CreateFromSim_CSGPrim_Test::init()
{
    assert(sim);
    assert(fd);
    assert(sc);

    //std::cout << "sim.tree.desc" << std::endl << sim->tree->desc() ;
    //fd->save("$FOLD") ;
    //std::cout << fd->descPrim() ;
}


int CSGFoundry_CreateFromSim_CSGPrim_Test::bbox_test()
{
    int rc = 0 ;
    rc += bbox_primspec_prim_consistency_test();
    //rc += bbox_tighten_test();
    rc += bbox_compare_test();
    return rc;
}


/**
CSGFoundry_CreateFromSim_CSGPrim_Test::bbox_primspec_prim_consistency_test
-----------------------------------------------------------------------------

Check that bbox floats from SCSGPrimSpec match those from CSGPrim

**/


int CSGFoundry_CreateFromSim_CSGPrim_Test::bbox_primspec_prim_consistency_test()
{
    int rc = 0 ;
    for(unsigned i=0 ; i < fd->getNumSolid() ; i++) rc += bbox_primspec_prim_consistency_test(i);
    return rc ;
}
int CSGFoundry_CreateFromSim_CSGPrim_Test::bbox_primspec_prim_consistency_test(unsigned gas_idx)
{
    bool trimesh = fd->isSolidTrimesh(gas_idx);
    const std::string& mmlabel = fd->getSolidMMLabel(gas_idx);
    const SMeshGroup* mg = sc->getMeshGroup(gas_idx);
    SCSGPrimSpec ps = fd->getPrimSpecHost(gas_idx);


    {
        std::vector<float> ps_bb ;
        ps.gather(ps_bb);

        std::vector<float> fd_bb ;
        fd->gather_prim_bbox_float(fd_bb, gas_idx);

        assert( ps_bb.size() > 0 );
        assert( fd_bb.size() > 0 );
        assert( ps_bb.size() == fd_bb.size() );
        assert( ps_bb == fd_bb );

        size_t mismatch = 0 ;
        for(size_t i=0 ; i < ps_bb.size() ; i++)
        {
            assert( ps_bb[i] == fd_bb[i] );
            if( ps_bb[i] != fd_bb[i] ) mismatch += 1 ;
        }
        assert( mismatch == 0 );
    }


    std::cout
      << " gas_idx " << std::setw(2) << gas_idx
      << " " << ( trimesh ? "T" : "A" )
      << " mml " << std::setw(40) << mmlabel
      << " mg " << ( mg ? "Y" : "N" )
      << " " << ps.desc()
      << " " << mg->desc()
      << "\n"
      ;

   std::cout << ps.descDetail(0) ;

   return 0 ;
}




/**
int CSGFoundry_CreateFromSim_CSGPrim_Test::bbox_tighten_test()
{
    int rc = 0 ;
    for(unsigned i=0 ; i < fd->getNumSolid() ; i++) rc += bbox_tighten_test(i);
    return rc ;
}

int CSGFoundry_CreateFromSim_CSGPrim_Test::bbox_tighten_test(unsigned gas_idx)
{
    const CSGSolid* so = fd->getSolid(soIdx);
    const char* sol = so->getLabel();
    int primOffset = so->primOffset ;
    int numPrim = so->numPrim  ;

    for(int i=0 ; i < numPrim ; i++)
    {
        int primIdx = primOffset + i ;  //  absolute primIdx
        const CSGPrim* pr = fd->getPrim(primIdx) ;

        // HMM - NEED ISECT ENCAPSULATION THAT HIDES THE NODE TYPES

    }

}
**/





int CSGFoundry_CreateFromSim_CSGPrim_Test::bbox_compare_test()
{
    int ni = fd->getNumPrim_sumOverSolids() ;
    int nj = 2 ;
    int nk = 6 ;

    NP* _meta = NP::Make<int>(ni,4);
    NP* _bbs = NP::Make<float>(ni, nj, nk);

    NPFold* fold = new NPFold ;
    fold->add("bbs",  _bbs );
    fold->add("meta", _meta );

    int*  meta = _meta->values<int>();
    float* bbs = _bbs->values<float>();

    int rc = 0 ;
    for(unsigned i=0 ; i < fd->getNumSolid() ; i++) rc += bbox_compare_test(i, meta, bbs, nj, nk );

    fold->save("$FOLD");
    return rc ;
}

/**
CSGFoundry_CreateFromSim_CSGPrim_Test::bbox_compare_test
---------------------------------------------------------

Compare ana and tri bbox

**/

int CSGFoundry_CreateFromSim_CSGPrim_Test::bbox_compare_test(unsigned soIdx, int* meta, float* bbs, int nj, int nk )
{
    const CSGSolid* so = fd->getSolid(soIdx);
    const char* sol = so->getLabel();
    int primOffset = so->primOffset ;
    int numPrim = so->numPrim  ;

    const SMeshGroup* mg = sc->getMeshGroup(soIdx);
    const std::vector<const SMesh*>& subs = mg->subs ;
    assert( int(subs.size()) == numPrim );

    bool select_mxd100 = SELECT != nullptr && 0==strcmp(SELECT,"mxd100") ;


    for(int i=0 ; i < numPrim ; i++)
    {
        int primIdx = primOffset + i ;  //  absolute primIdx
        const CSGPrim* pr = fd->getPrim(primIdx) ;

        int lvid = pr->meshIdx();
        const char* lvn = fd->getMeshName(lvid);
        [[maybe_unused]] sn* root = sn::GetLVRoot(lvid);
        assert(root);

        int globalPrimIdx = pr->globalPrimIdx();
        assert( primIdx == globalPrimIdx );

        const SMesh* ms = subs[i];
        assert( ms->lvid == lvid );

        std::array<float,6> _msbb = {} ;
        float* msbb = _msbb.data();
        ms->get_aabb(msbb);

        const float* prbb = pr->AABB();
        float mxd = s_bb::MaxAbsoluteDiff<float>(prbb, msbb);

        meta[primIdx*4 + 0] = soIdx ;
        meta[primIdx*4 + 1] = i ;       // local
        meta[primIdx*4 + 2] = primIdx ; // global
        meta[primIdx*4 + 3] = lvid ;

        for(int j = 0 ; j < nj ; j++)
        {
            float*       dst = bbs + primIdx*nj*nk + j*nk ;  // NB using absolute primIdx
            const float* src = j == 0 ? prbb : msbb ;
            memcpy( dst, src, nk*sizeof(float) );
        }


        bool select = true ;
        if( select_mxd100 && mxd < 100.f ) select = false ;

        if(select)
        {
             std::cout
                 << " sol " << std::setw(4) << sol
                 << " gpi " << std::setw(6) << globalPrimIdx
                 << " prbb " << s_bb::Desc<float>(prbb)
                 << " msbb " << s_bb::Desc<float>(msbb)
                 << " mxd " << std::setw(10) << std::fixed << std::setprecision(3) << mxd
                 << " lvid " << std::setw(3) << lvid
                 << " " << ( lvn ? lvn : "-" )
                 << "\n"
                 ;

            //std::cout << root->render_typetag() << "\n";
        }
    }
    return 0 ;
}




int main(int argc, char** argv)
{
    OPTICKS_LOG(argc, argv);
    CSGFoundry_CreateFromSim_CSGPrim_Test t ;
    return t.bbox_test() ;
}



