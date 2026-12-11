#pragma once

/**
CSGOptiX_MS.h
==============


__miss__ms
-------------

* missing "normal" is somewhat render specific and this is used for
  all raygenmode but Miss should never happen with real simulations
* Miss can happen with simple geometry testing however when shoot
  rays from outside the "world"

**/


extern "C" __global__ void __miss__ms()
{
    MissData* ms  = reinterpret_cast<MissData*>( optixGetSbtDataPointer() );
    const unsigned ii_id = 0xffffffffu ;
    const unsigned gp_bd = 0xffffffffu ;
    const float lposcost = 0.f ;
    const float lposfphi = 0.f ;

    quad2* prd = SOPTIX_getPRD<quad2>();

    prd->q0.f.x = ms->r ;
    prd->q0.f.y = ms->g ;
    prd->q0.f.z = ms->b ;
    prd->q0.f.w = 1.f ;     // attempt to allow rendering infront of miss pixels, but dont work

    prd->q1.u.x = 0u ;
    prd->q1.u.y = 0u ;
    prd->q1.u.z = 0u ;
    prd->q1.u.w = 0u ;

    prd->set_iindex_identity_(ii_id);
    prd->set_globalPrimIdx_boundary_(gp_bd);
    prd->set_lpos(lposcost, lposfphi);
}









