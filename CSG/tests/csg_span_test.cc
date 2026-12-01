/**
csg_span_test.cc
=================

~/o/CSG/tests/csg_span_test.sh


**/

#include "csg_span.h"
#include "ssys.h"
#include <array>

struct csg_span_test
{
    static int one();
    static int push_pop();
    static int main();
};

int csg_span_test::one()
{
    csg_span tr ;
    tr.curr = -1 ;

    int beginIdx_0 = -2 ;
    int endIdx_0 = 1 ;
    float tmin_0 = 42.f  ;

    span_push(tr, beginIdx_0, endIdx_0, tmin_0 );

    int beginIdx, endIdx ;
    float tmin ;
    span_pop( tr, beginIdx, endIdx, tmin );

    printf("// csg_span_test::one   beginIdx %d  endIdx %d  tmin %7.3f\n", beginIdx, endIdx, tmin );

    assert( beginIdx_0 == beginIdx );
    assert( endIdx_0 == endIdx );
    assert( tmin_0 == tmin );

    return 0;
}

int csg_span_test::push_pop()
{
    csg_span tr ;
    span_init(tr);

    std::array<int16_t, 4> beginIdx = { -100, -200, -300, -400 } ;
    std::array<int16_t, 4> endIdx   = {  100,  200,  300,  400 } ;
    std::array<float,   4> tmin   = {  42.f,  43.f,  44.f,  45.f } ;

    std::array<int16_t, 4> beginIdx_1 = {} ;
    std::array<int16_t, 4> endIdx_1   = {} ;
    std::array<float,   4> tmin_1   = {} ;

    int n = 4 ;
    for(int i=0 ; i < n ; i++)  span_push(tr, beginIdx[i], endIdx[i],    tmin[i]);
    for(int i=0 ; i < n ; i++)  span_pop(tr, beginIdx_1[i], endIdx_1[i], tmin_1[i]);

    for(int i=0 ; i < n ; i++)
    {
        int j = n - i - 1 ;
        assert( beginIdx[i] == beginIdx_1[j] );
        assert( endIdx[i] == endIdx_1[j] );
        assert( tmin[i] == tmin_1[j] );
    }
    return 0 ;
}

int csg_span_test::main()
{
    const char* TEST = ssys::getenvvar("TEST", "ALL");
    bool ALL = strcmp(TEST, "ALL") == 0 ;
    int rc = 0 ;
    if(ALL||0==strcmp(TEST, "push_pop")) rc += push_pop();
    if(ALL||0==strcmp(TEST, "one"))      rc += one();
    return rc ;
}


int main()
{
    return csg_span_test::main();
}
