#pragma once
/**
csg_span.h
===========

Replacement for the old csg_tranche.h

**/


#if defined(__CUDACC__) || defined(__CUDABE__)
#    define SPAN_FUNC __forceinline__ __device__
#else
#    define SPAN_FUNC inline
#endif


#if defined(__CUDACC__) || defined(__CUDABE__)
#else
#include <cassert>
#endif

#include "csg_error.h"
#include <cstdint>

#ifndef SPAN_STACK_SIZE
#define SPAN_STACK_SIZE 4
#endif

SPAN_FUNC
uint32_t csg_span_pack16(int16_t beginIdx, int16_t endIdx)
{
    uint32_t lo = static_cast<uint32_t>(static_cast<uint16_t>(beginIdx));
    uint32_t hi = static_cast<uint32_t>(static_cast<uint16_t>(endIdx));
    return (hi << 16) | lo;
}

SPAN_FUNC
void csg_span_unpack16(uint32_t packed, int16_t& beginIdx, int16_t& endIdx)
{
    beginIdx = static_cast<int16_t>(static_cast<uint16_t>(packed & 0xffffu));
    endIdx   = static_cast<int16_t>(static_cast<uint16_t>((packed >> 16) & 0xffffu));
}


struct csg_span
{
    uint32_t span[SPAN_STACK_SIZE]; // bits [15:0] = int16_t beginIdx, bits [31:16] = int16_t endIdx
    float    tmin[SPAN_STACK_SIZE];
    int      curr; // -1 when empty
#ifdef DEBUG_STACK
    int      currmax ;
#endif
};

SPAN_FUNC
void csg_span_init(csg_span& tr)
{
    tr.curr = -1;
#ifdef DEBUG_STACK
    tr.currmax = tr.curr ;
#endif
}

SPAN_FUNC
int csg_span_push(
    csg_span& tr,
    const int16_t beginIdx,
    const int16_t endIdx,
    const float tmin)
{
#ifdef DEBUG_ALT
    assert( tr.curr + 1 < SPAN_STACK_SIZE );
#endif
    if (tr.curr >= SPAN_STACK_SIZE - 1) return ERROR_SPAN_OVERFLOW;
    const int idx = ++tr.curr;
    tr.span[idx] = csg_span_pack16(beginIdx, endIdx);
    tr.tmin[idx] = tmin;

#ifdef DEBUG_STACK
    tr.currmax = max(tr.currmax, tr.curr);
#endif
    return 0;
}



#if defined(__CUDACC__) || defined(__CUDABE__)
#else
SPAN_FUNC
constexpr bool csg_span_in_int16_range(int v)
{
    return v >= -32768 && v <= 32767;
}
#endif

SPAN_FUNC
int csg_span_push(
    csg_span& tr,
    const int beginIdx,
    const int endIdx,
    const float tmin)
{
#if defined(__CUDACC__) || defined(__CUDABE__)
#else
    assert(csg_span_in_int16_range(beginIdx));
    assert(csg_span_in_int16_range(endIdx));
#endif
    return csg_span_push(
       tr,
       static_cast<int16_t>(beginIdx),
       static_cast<int16_t>(endIdx),
       tmin);
}



SPAN_FUNC
int csg_span_pop(
    csg_span& tr,
    int16_t& beginIdx,
    int16_t& endIdx,
    float& tmin)
{
#ifdef DEBUG_ALT
    assert( tr.curr >= 0 );
#endif
    if (tr.curr < 0) return ERROR_POP_EMPTY;
    const int idx = tr.curr--;
    csg_span_unpack16(tr.span[idx], beginIdx, endIdx);
    tmin = tr.tmin[idx];
    return 0;
}

SPAN_FUNC
int csg_span_pop(
    csg_span& tr,
    int& beginIdx,
    int& endIdx,
    float& tmin)
{
    int16_t b16 = 0;
    int16_t e16 = 0;
    const int rc = csg_span_pop(tr, b16, e16, tmin);
    beginIdx = static_cast<int>(b16);
    endIdx   = static_cast<int>(e16);
    return rc;
}





