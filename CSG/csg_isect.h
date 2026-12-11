#pragma once

#if defined(__CUDACC__) || defined(__CUDABE__)
#    define CSG_FUNC __forceinline__ __device__ __host__
#else
#    define CSG_FUNC inline
#endif


/**
csg_isect.h : struct csg_isect, csg_isect_push, csg_isect_pop
---------------------------------------------------------------

Small stack of float4 isect (surface normals and t:distance_to_intersect).

csg_isect_push
    push float4 isect onto stack

csg_isect_pop
    pop float4 isect off stack

csg_isect_pop0
    pop float4 isect off stack without returning anything


**/

//#define CSG_ISECT_SIZE 15
//#define CSG_ISECT_SIZE 4    // try agressively small stack - on edge of what can work for JUNO solids
#define CSG_ISECT_SIZE 5      // one notch from the edge

struct csg_isect
{
    float4 data[CSG_ISECT_SIZE] ;
    int    side[CSG_ISECT_SIZE] ;
    int curr ;
#ifdef DEBUG_STACK
    int currmax ;
#endif
};

CSG_FUNC
void csg_isect_init(csg_isect& csg)
{
    csg.curr = -1 ;
#ifdef DEBUG_STACK
    csg.currmax = csg.curr ;
#endif
}


CSG_FUNC
int csg_isect_push(csg_isect& csg, const float4& isect, int side )
{
#ifdef DEBUG_ALT
     assert( csg.curr < CSG_STACK_SIZE );
#endif
    if(csg.curr >= CSG_STACK_SIZE - 1) return ERROR_OVERFLOW ;
    csg.curr++ ;
    csg.data[csg.curr] = isect ;
    csg.side[csg.curr] = side ;

#ifdef DEBUG_STACK
    csg.currmax = max(csg.currmax, csg.curr);
#endif

    return 0 ;
}
CSG_FUNC
int csg_isect_pop(csg_isect& csg, float4& isect, int& side )
{
#ifdef DEBUG_ALT
    assert( csg.curr >= 0);
#endif
    if(csg.curr < 0) return ERROR_POP_EMPTY ;
    isect = csg.data[csg.curr] ;
    side  = csg.side[csg.curr] ;
    csg.curr-- ;
    return 0 ;
}

CSG_FUNC
int csg_isect_pop0(csg_isect& csg)
{
#ifdef DEBUG_ALT
    assert( csg.curr >= 0);
#endif
    if(csg.curr < 0) return ERROR_POP_EMPTY ;
    csg.curr-- ;
    return 0 ;
}

CSG_FUNC
int csg_isect_pop0_pair(csg_isect& csg)
{
#ifdef DEBUG_ALT
    assert( csg.curr >= 1);
#endif
    if(csg.curr < 1) return ERROR_POP_EMPTY ;
    csg.curr -= 2 ;
    return 0 ;
}




