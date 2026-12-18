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

struct CSGFoundryIntersectPrimTest
{
    static int Scan();

    SSim*                    sim ;
    CSGFoundry*              fd ;
    CSGFoundryIntersectPrim* ip ;

    CSGFoundryIntersectPrimTest();
};

inline CSGFoundryIntersectPrimTest::CSGFoundryIntersectPrimTest()
    :
    sim(SSim::Load()),
    fd(CSGFoundry::CreateFromSim()), // CSGMode of the foundry depends on OPTICKS_CSG_MODE
    ip(fd ? new CSGFoundryIntersectPrim(fd) : nullptr)
{
}

inline int CSGFoundryIntersectPrimTest::Scan() // static
{
    CSGFoundryIntersectPrimTest ipt ;
    return ipt.ip ? ipt.ip->scan() : 0 ;
}

int main()
{
    return CSGFoundryIntersectPrimTest::Scan() ;
}


