#pragma once
/**
CSGRec.h
=========

Instrumentation to collect the maximum stack entries (from csg.currmax+1 and tr.currmax+1)
for the isect and slice stacks that is used with DEBUG_STACK macro. The info is accumulated
across all stack push during the intersect of a single ray::

     50 CSG_FUNC
     51 int csg_isect_push(csg_isect& csg, const float4& isect, int side )
     52 {
     53 #ifdef DEBUG_ALT
     54      assert( csg.curr < CSG_STACK_SIZE );
     55 #endif
     56     if(csg.curr >= CSG_STACK_SIZE - 1) return ERROR_OVERFLOW ;
     57     csg.curr++ ;
     58     csg.data[csg.curr] = isect ;
     59     csg.side[csg.curr] = side ;
     60
     61 #ifdef DEBUG_STACK
     62     csg.currmax = max(csg.currmax, csg.curr);
     63 #endif
     64
     65     return 0 ;
     66 }

Then the maximum stack size for the intersect of the ray is collected
into CSGRec::entry at the tail of the csg_intersect_tree_alt.h intersect method::

    1147     valid_isect = isect.w > 0.f ;  // ?
    1148
    1149 #ifdef DEBUG_STACK
    1150     //printf("//DEBUG_STACK csg.curr %d tr.curr %d -- csg.currmax %d tr.currmax %d \n", csg.curr, tr.curr, csg.currmax, tr.currmax );
    1151     quad entry ;
    1152     entry.i.x = csg.currmax + 1 ;  // high water mark of the entries in isect stack for this intersect
    1153     entry.i.y = tr.currmax + 1 ;   // high water mark of entries in tranche stack for this intersect
    1154     entry.i.z = 0 ;
    1155     entry.i.w = 0 ;
    1156     CSGRec::entry.push_back(rec);
    1157 #endif
    1158
    1159     return ;
    1160 }


The CSGRec::summarize_and_compact() is invoked from
CSGFoundry_CreateFromSim_Intersect_Test.cc::

    264     assert( root_cbt == root_cbt_2 );
    265
    266 #ifdef DEBUG_STACK
    267     CSGRec::summarize_and_compact();
    268 #endif
    269
    270     int typecode_rpn = root_rpn->typecode();
    271     int typecode_cbt = root_cbt->typecode();




**/

#include <vector>
#include "scuda.h"
#include "squad.h"
#include "CSG_API_EXPORT.hh"


struct CSG_API CSGRec
{
    static std::vector<quad> entry ;       // (currmax + 1) collected from every intersect
    static std::vector<quad> max_entry ; // per shape
    static void summarize_and_compact();
};


inline void CSGRec::summarize_and_compact() // static
{
    //if (rec.empty()) return;
    // dont skip even when empty - so have regular number of entries in the summary_per_shape

    int max_x = 0;
    int max_y = 0;
    int idx_x = 0;
    int idx_y = 0;

    for (size_t i = 0; i < entry.size(); ++i)
    {
        if (entry[i].i.x > max_x)
        {
            max_x = entry[i].i.x;
            idx_x = static_cast<int>(i);
        }
        if (entry[i].i.y > max_y)
        {
            max_y = entry[i].i.y;
            idx_y = static_cast<int>(i);
        }
    }

    quad summary;
    summary.i.x = max_x;  // max csg isect stack size for this shape
    summary.i.y = max_y;  // max csg span stack size for this shape
    summary.i.z = idx_x;  // ray index of max csg stack size
    summary.i.w = idx_y;  // ray index of max traversal stack size

    max_entry.push_back(summary);

    entry.clear(); // keep capacity for the next shape
}


