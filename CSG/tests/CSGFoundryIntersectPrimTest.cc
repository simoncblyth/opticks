/**
CSGFoundryIntersectPrimTest.cc
===============================

Axial ray intersects onto all prim or a single prim,
aiming to use CSGFoundryIntersectPrim.h to auto tighten
bounding boxes.

**/

#include "SSim.hh"
#include "CSGFoundry.h"
#include "CSGFoundryIntersectPrim.h"
#include "ssys.h"

struct CSGFoundryIntersectPrimTest
{
    int                      NUM ;
    int                      GPI ;
    SSim*                    sim ;
    CSGFoundry*              fd ;
    CSGFoundryIntersectPrim* ip ;

    CSGFoundryIntersectPrimTest();
    int scan();
};

inline CSGFoundryIntersectPrimTest::CSGFoundryIntersectPrimTest()
    :
    NUM(ssys::getenvint("NUM", 10000)),
    GPI(ssys::getenvint("GPI", -1)),
    sim(SSim::Load()),
    fd(CSGFoundry::CreateFromSim()), // CSGMode of the foundry depends on OPTICKS_CSG_MODE
    ip(fd ? new CSGFoundryIntersectPrim(fd) : nullptr)
{
}

inline int CSGFoundryIntersectPrimTest::scan()
{
    if(fd == nullptr) std::cerr << "CSGFoundryIntersectPrimTest::scan - ABORT - fd null \n" ;
    if(fd == nullptr) return 0 ;

    int totalPrim = fd->getNumPrim();
    std::cout
        << "[CSGFoundryIntersectPrimTest::scan"
        << " totalPrim " << totalPrim
        << " GPI " << GPI
        << " NUM " << NUM
        << "\n"
        ;

    for(int i=0 ; i < totalPrim ; i++)
    {
        int globalPrimIdx = i ;
        if( GPI > -1 && globalPrimIdx != GPI ) continue ;

        ip->setPrim(globalPrimIdx);
        std::string descPrim = ip->descPrim();

        size_t num_rays = NUM ;
        size_t num_isect = ip->intersect_axial(num_rays);
        float frac_isect = float(num_isect) / float(num_rays);
        std::cout
            << " i " << std::setw(5) << i
            << " num_rays  " << std::setw(7) << num_rays
            << " num_isect " << std::setw(7) << num_isect
            << " frac_isect " << std::setw(7) << std::fixed << std::setprecision(3) << frac_isect
            << " descPrim " << descPrim
            << "\n"
            ;

        if( GPI > -1 ) ip->savePrim("$FOLD");
    }

    std::cout
        << "]CSGFoundryIntersectPrimTest::scan"
        << " totalPrim " << totalPrim
        << " GPI " << GPI
        << " NUM " << NUM
        << "\n"
        ;

    return 0 ;
}


int main()
{
    CSGFoundryIntersectPrimTest ipt ;
    return ipt.scan();
}


