#pragma once
/**
csg_old_LUT.h
==============

Include this after csg_classify.h

* NB csg_Kensler_LUT.h is an updated version of this

Extract from ~/o/optixrap/cu/intersect_boolean.py::

    _pak0 = np.array([[0x22121141, 0x14014, 0x141141, 0x0],
                      [0x22115122, 0x22055, 0x133155, 0x0]], dtype=np.uint32)


**/


#if defined(__CUDACC__) || defined(__CUDABE__)
   #define LUT_METHOD __device__ __forceinline__
#else
   #define LUT_METHOD inline
#endif


struct LUT
{
    // generated from /Users/blyth/opticks/optixrap/cu by boolean_h.py on Sat Mar  4 20:37:03 2017
    unsigned packed_boolean_lut_ACloser[4] = { 0x22121141, 0x00014014, 0x00141141, 0x00000000 } ;
    unsigned packed_boolean_lut_BCloser[4] = { 0x22115122, 0x00022055, 0x00133155, 0x00000000 } ;

    LUT_METHOD
    int lookup( OpticksCSG_t operation, IntersectionState_t stateA, IntersectionState_t stateB, bool ACloser ) const
    {
        const unsigned* lut = ACloser ? packed_boolean_lut_ACloser : packed_boolean_lut_BCloser ;
        unsigned offset = 3*(unsigned)stateA + (unsigned)stateB ;
        unsigned index = (unsigned)operation - (unsigned)CSG_UNION ;
        return offset < 8 ? (( lut[index] >> (offset*4)) & 0xf) : CTRL_RETURN_MISS ;
    }

};



