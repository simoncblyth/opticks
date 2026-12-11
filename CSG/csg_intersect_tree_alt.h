#pragma once
/**
csg_intersect_tree_alt.h
=========================

For debugging the below preprocessor macros are available.
These macros should NOT be defined at CMake level - an appropriate place
to transiently define them is within the code of CPU tests
just prior to including the csg headers. For example see:

* ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.cc


DEBUG_ALT
   adds various asserts including stack integrity checks

DEBUG_STACK
   adds instrumentation to collect isect and tranch stack entry high water levels,
   which are collected with CSGRec.h

DEBUG_RECORD
   full csg decision recording




Flip off the dumpxyz code without changing DEBUG_PIDXYZ with vim replace::

     :%s,if(dumpxyz),//if(dumpxyz),gc

**/

#if defined(__CUDACC__) || defined(__CUDABE__)
#    define TREE_FUNC __forceinline__ __device__
#else
#    define TREE_FUNC inline
#endif



#if defined(__CUDACC__) || defined(__CUDABE__)
#include <stdio.h>
#else
#include <cmath>  // signbit
using std::signbit ;
#endif

#include "sflow.h"
#include "csg_error.h"
#include "csg_tranche.h"
#include "csg_stack.h"
#include "csg_postorder.h"
#include "csg_pack.h"
#include "csg_classify.h"

#include "f4_stack.h"

#ifdef DEBUG_RECORD
#include "sc4u.h"    // union of unsigned with 4 unsigned char
#include "sbibit.h"  // pack/unpack 4 x 2bit into 8bit
#include "sbit_.h"   // pack/unpack 8 x 1bit into 8bit
#endif

#include "srpn.h"
#include "srpn_traits.h"

// new impl
#include "csg_span.h"
#include "csg_isect.h"
#include "csg_Kensler_LUT.h"



/**
distance_tree_alt CSGNode_traits specialization
------------------------------------------------

Q: Should I assume that CSGNode always implies CBT and srpn always implies RPN ?
A: YES for pragmatic simplicity - although not in principal necessary

If RPN/srpn performance is significantly better than CBT/CSGNode will
just drop CSGNode anyhow. There would be no motivation to dilute RPN/srpn benefits
with an RPN/CSGNode middle ground impl.

Q: Could template specialization be avoided by moving node differences into the traits ?
A: Possibly - but not easily, reconsider once the template specialization approaches yield consistent results.


distance_tree : gets given trees with numNode 3, 7, 15, ... where some nodes can be CSG_ZERO empties
need to handle the tree without recursion, (the sdf approach of NNode.cpp in nunion::operator etc.. relies on recursion)


    0
  1   2


    0
  1    2
3  4  5  6


           0
     1           2
  3    4     5      6
7  8  9 10 11 12  13 14


Note the simplicity of distance_tree_alt compared to intersect_tree_alt
as CSG union/intersection/difference combination just needs fminf fmaxf
on the distances from lower levels.

**/




template <typename Traits>
TREE_FUNC
float distance_tree_alt(
    const float3& global_position,
    const typename Traits::NodePtr node,
    const float4* plan0,
    const qat4* itra0,
    const sparm* parm0);


template <>
TREE_FUNC
float distance_tree_alt<CSGNode_traits>(
    const float3& global_position,
    const typename CSGNode_traits::NodePtr node,
    const float4* plan0,
    const qat4* itra0,
    const sparm* parm0
   )
{
    const int numNode = node->subNum();  // for CBT this is total_CBT_Nodes excluding listnode prim
    unsigned height = TREE_HEIGHT(numNode) ; // 1->0, 3->1, 7->2, 15->3, 31->4

    // beginIdx, endIdx are 1-based level order tree indices, root:1 leftmost:1<<height    0:"parent" of root
    unsigned beginIdx = 1 << height ;  // leftmost
    unsigned endIdx   = 0 ;            // parent of root
    unsigned nodeIdx = beginIdx ;

    F4_Stack stack = {} ;
    stack.curr = -1 ;
    float distance = 0.f ;

    while( nodeIdx != endIdx )
    {
        unsigned depth = TREE_DEPTH(nodeIdx) ;
        unsigned elevation = height - depth ;

        const CSGNode* nd = node + nodeIdx - 1 ;  // last *nd* in postorder traversal (the root) is *node*
        OpticksCSG_t typecode = (OpticksCSG_t)nd->typecode() ;

        if( typecode == CSG_ZERO )
        {
            nodeIdx = POSTORDER_NEXT( nodeIdx, elevation ) ;
            continue ;
        }

        bool node_or_leaf = typecode >= CSG_NODE ;
        if( node_or_leaf )
        {
            // could explicitly branch here on distance_node_contiguous or distance_leaf
            distance = distance_node_alt<CSGNode_traits>(global_position, nd, node, plan0, itra0, parm0 ) ;
            stack.push(distance) ;
        }
        else
        {
            float lhs(0.f) ;
            float rhs(0.f) ;
            stack.pop2( lhs, rhs );

            switch( typecode )
            {
                case CSG_UNION:        distance = fminf( lhs,  rhs ) ; break ;
                case CSG_INTERSECTION: distance = fmaxf( lhs,  rhs ) ; break ;
                case CSG_DIFFERENCE:   distance = fmaxf( lhs, -rhs ) ; break ;
                default:               distance = 0.f                ; break ;
            }
            stack.push(distance) ;
        }
        nodeIdx = POSTORDER_NEXT( nodeIdx, elevation ) ;
    }
    stack.pop(distance);
    return distance ;
}



/**
distance_tree_alt srpn_traits specialization
------------------------------------------------

In RPN serialization the root node is last in the buffer.
For example consider a simple union of two prim U[A,B]::


             [U]
              1

          [A]   [B]
           10   11


RPN serialization slot offsets from root node with numNode=3 are::

                   -numNode + 0 = -3   [one before first node]
     A    -2       -numNode + 1 = -2   [first node, "leftmost" is CBT]
     B    -1       -numNode + 2 = -1
     U     0       -numNode + 3 =  0   [root node]
                                   1   [one beyond root]

**/





template <>
TREE_FUNC
float distance_tree_alt<srpn_traits>(
    const float3& global_position,
    const typename srpn_traits::NodePtr node,
    const float4* plan0,
    const qat4* itra0,
    const sparm* parm0
   )
{
    const int numNode = node->subNum();  // for RPN this is the 1u+leftspan+rightspan

    int beginIdx = -numNode + 1 ;
    int endIdx   = 1 ;  // parent of root, one beyond root
    int nodeIdx  = beginIdx ;

    F4_Stack stack = {} ;
    stack.curr = -1 ;
    float distance = 0.f ;

    while( nodeIdx < endIdx )
    {
        const srpn* nd = node + nodeIdx ;
        OpticksCSG_t typecode = (OpticksCSG_t)nd->typecode() ;

#if defined(__CUDACC__) || defined(__CUDABE__)
#else
       assert( typecode > CSG_ZERO );
#endif

        bool node_or_leaf = typecode >= CSG_NODE ;
        if( node_or_leaf )
        {
            distance = distance_node_alt<srpn_traits>(global_position, nd, node, plan0, itra0, parm0 ) ;
            stack.push(distance) ;
        }
        else
        {
            float lhs(0.f) ;
            float rhs(0.f) ;
            stack.pop2( lhs, rhs );

            switch( typecode )
            {
                case CSG_UNION:        distance = fminf( lhs,  rhs ) ; break ;
                case CSG_INTERSECTION: distance = fmaxf( lhs,  rhs ) ; break ;
                case CSG_DIFFERENCE:   distance = fmaxf( lhs, -rhs ) ; break ;
                default:               distance = 0.f                ; break ;
            }
            stack.push(distance) ;
        }
        nodeIdx += 1 ;
    }
    stack.pop(distance);
    return distance ;
}



/**
distance_list_alt
------------------

Using fminf so is implicitly a union list, could also use fmaxf and have intersection list
controlled by ancillary type on the head node.

This assumes node to be a listnode with it prim immediately following.   That means
its a "tree" with only the listnode.

NB in this very special case the CBT and RPN serialization node layouts are the same,
so no need for template specialization here.

**/


template <typename Traits>
TREE_FUNC
float distance_list_alt(
    const float3& global_position,
    const typename Traits::NodePtr node,
    const float4* plan0,
    const qat4* itra0,
    const sparm* parm
    )
{
    const int numNode = node->subNum() ;
    float distance = RT_DEFAULT_MAX ;
    for(int nodeIdx=1 ; nodeIdx < numNode ; nodeIdx++)  // head node of list just carries subNum, so start from 1
    {
        const typename Traits::NodePtr nd = node + nodeIdx ;
        float sd = distance_node_alt<Traits>(global_position, nd, node, plan0, itra0, parm ) ;
        distance = fminf( distance,  sd ) ;
    }
    return distance ;
}













template <typename Traits>
TREE_FUNC
void intersect_tree_alt(
    bool& valid_isect,
    float4& isect,
    const typename Traits::NodePtr first,
    const typename Traits::NodePtr last,
    const float4* plan0,
    const qat4* itra0,
    const sparm* parm,
    const float t_min,
    const float3& ray_origin,
    const float3& ray_direction,
    bool dumpxyz )
;


/**
intersect_tree_alt CSGNode/CBT specialization
-----------------------------------------------

The principal of the approach is described in a note by Andrew Kensler
"Ray Tracing CSG Objects Using Single Hit Intersections",  available from
the below link together with a discussion of the technique as used in the XRT raytracer.

* http://xrt.wikidot.com/doc:csg
* http://xrt.wdfiles.com/local--files/doc%3Acsg/CSG.pdf



                  +-----------------------+
                  |                     B |
       +------------------+               |
       | A        |       |               |
       |          |       |               |
       |          |       |               |
       |   0- - - 1 - - - 2 - - - - - - -[3]
       |          |       |               |
       |          |       |               |
       |          +-------|---------------+
       |                  |
       |                  |
       +------------------+

A ray is shot at each sub-object to find the nearest intersection, then the
intersection with the sub-object is classified as one of entering, exiting or
missing it. Based upon the combination of the two classifications, one of
several actions is taken:

1. returning a hit
2. returning a miss
3. changing the starting point of the ray for one of the objects and then
   shooting this ray, classifying the intersection. In this case, the state
   machine enters a new loop.

For full details of the LUT (lookup table) and the single-intersect CSG implementation below
see tests/CSGClassifyTest.cc and run the below::

    CSGClassifyTest U
    CSGClassifyTest I
    CSGClassifyTest D


Complete binary tree of height 4 (31 nodes) with 1-based nodeIdx in binary::
                                                                                                                                          depth    elevation
                                                                      1                                                                      0         4

                                      10                                                            11                                       1         3

                          100                        101                            110                           [111]                       2         2

                 1000            1001          1010         1011             1100          1101            *1110*           1111              3         1

             10000  10001    10010 10011    10100 10101   10110 10111     11000 11001   11010  11011   *11100* *11101*   11110   11111          4         0



CSG looping in the below implementation has been using the below complete binary tree slices(tranche)::

    unsigned fullTree  = PACK4(  0,  0,  1 << height, 0 ) ;

    unsigned leftIdx = 2*nodeIdx  ;    // left child of nodeIdx
    unsigned rightIdx = leftIdx + 1 ; // right child of nodeIdx

    unsigned endTree   = PACK4(  0,  0,  nodeIdx,  endIdx  );
    unsigned leftTree  = PACK4(  0,  0,  leftIdx << (elevation-1), rightIdx << (elevation-1)) ;
    unsigned rightTree = PACK4(  0,  0,  rightIdx << (elevation-1), nodeIdx );


1 << height
    leftmost, eg 10000
0 = 1 >> 1
    one beyond root(1) in the sequence

nodeIdx
     node reached in the current slice of postorder sequence
endIdx
     one beyond the last node in the current sequence (for fulltree that is 0)

leftTree
     consider example nodeIdx 111 which has elevation 2 in a height 4 tree

     nodeIdx  :  111
     leftIdx  : 1110
     rightIdx : 1111

     leftTree.start : leftIdx << (2-1)  : 11100
     leftTree.end   : rightIdx << (2-1) : 11110    one beyond the leftIdx subtree of three nodes in the postorder sequence

rightTree
    again consider nodeIdx 111

    nodeIdx   :  111
    rightIdx  : 1111

    rightTree.start : rightIdx << (2-1) : 11110     same one beyond end of leftTree is the start of the rightTree slice
    rightTree.end   :nodeIdx


Now consider how different things would be with an unbalanced tree : the number of nodes traversed in a leftTree traverse
of an unbalanced tree would be much more... the leftTree  would encompass the entirety of the postorder sequence
up until the same end points as above.  The rightTree would not change.

Perhaps leftTreeOld should be replaced with leftTreeNew starting all the way from leftmost beginning of the postorder sequence::

    unsigned leftTreeOld  = PACK4(  0,  0,  leftIdx << (elevation-1), rightIdx << (elevation-1)) ;
    unsigned leftTreeNew  = PACK4(  0,  0,  1 << height , rightIdx << (elevation-1)) ;

I suspect that when using balanced trees the leftTreeold can cause spurious intersects
due to discontiguity from incomplete geometry as a result of not looping over the
full prior postorder sequence.

Tried using leftTreeNew with a balanced tree and it still gives spurious intersects on internal boundariues,
so it looks like tree balanching and the CSG algorithm as it stands are not compatible.

TODO: need to confirm exactly what is happening using CSGRecord, have not extinguished all hope of getting balanced
to work yet, as it seems like it should be possible in principle.

**/


template <>
TREE_FUNC
void intersect_tree_alt<CSGNode_traits>(
    bool& valid_isect,
    float4& isect,
    const typename CSGNode_traits::NodePtr first,
    const typename CSGNode_traits::NodePtr last,
    const float4* plan0,
    const qat4* itra0,
    const sparm* parm,
    const float t_min,
    const float3& ray_origin,
    const float3& ray_direction,
    bool dumpxyz )
{
    const typename CSGNode_traits::NodePtr root = CSGNode_traits::GetRoot(first, last); // CBT: always first
    const int numNode=root->subNum() ;   // SO THIS SHOULD NO LONGER EVER BE 1
    // subNum of root node is count of complete binary tree nodes including zeros,
    // but crucially it does not include any listnode sub prim tacked on the end

    unsigned height = TREE_HEIGHT(numNode) ; // 1->0, 3->1, 7->2, 15->3, 31->4
    float propagate_epsilon = 0.0001f ;  // ?
    int ierr = 0 ;

    Tranche tr ;
    tr.curr = -1 ;

    unsigned fullTree = PACK4(0,0, 1 << height, 0 ) ;  // leftmost: 1<<height,  root:1>>1 = 0 ("parent" of root)

#ifdef DEBUG_ALT
    //printf("//intersect_tree_alt.CBT  numNode(subNum) %d height %d fullTree(hex) %x \n", numNode, height, fullTree );
    assert( numNode > 0 );
#endif

#ifdef DEBUG_PIDXYZ
    //if(dumpxyz) printf("//intersect_tree  numNode(subNum) %d height %d fullTree(hex) %x \n", numNode, height, fullTree );
#endif




    tranche_push( tr, fullTree, t_min );

    CSG_Stack csg ;
    csg.curr = -1 ;
#ifdef DEBUG_RECORD
    int tloop = -1 ;
#endif

    while (tr.curr > -1)
    {
#ifdef DEBUG_RECORD
        tloop++ ;
#endif
        unsigned slice ;
        float tmin ;    // NB different from t_min when looping

        ierr = tranche_pop(tr, slice, tmin );
        if(ierr) break ;

        // nodeIdx, beginIdx, endIdx are 1-based level order tree indices, root:1 leftmost:1<<height
        unsigned beginIdx = UNPACK4_2(slice);
        unsigned endIdx   = UNPACK4_3(slice);

#ifdef DEBUG_RECORD
        if(CSGRecord::ENABLED)
            printf("// tranche_pop : tloop %d tmin %10.4f beginIdx %d endIdx %d  tr.curr %d csg.curr %d   \n", tloop, tmin, beginIdx, endIdx, tr.curr, csg.curr );
        assert( ierr == 0 );
#endif

        unsigned nodeIdx = beginIdx ;
        while( nodeIdx != endIdx )
        {
            unsigned depth = TREE_DEPTH(nodeIdx) ;
            unsigned elevation = height - depth ;

            const CSGNode* nd = root + nodeIdx - 1 ;   // nodeIdx is 1-based level order index
            OpticksCSG_t typecode = (OpticksCSG_t)nd->typecode() ;
#ifdef DEBUG_ALT
            //printf("//intersect_tree_alt.CBT  nodeIdx %d CSG::Name %10s depth %d elevation %d \n", nodeIdx, CSG::Name(typecode), depth, elevation );
#endif
#ifdef DEBUG_PIDXYZ
            //if(dumpxyz) printf("//intersect_tree_alt.CBT nodeIdx %d typecode %d depth %d elevation %d \n", nodeIdx, typecode, depth, elevation );
#endif

            if( typecode == CSG_ZERO )
            {
                nodeIdx = POSTORDER_NEXT( nodeIdx, elevation ) ;
                continue ;
            }
            bool node_or_leaf = typecode >= CSG_NODE ;
#ifdef DEBUG_PIDXYZ
            //if(dumpxyz) printf("//intersect_tree_alt.CBT  nodeIdx %d node_or_leaf %d \n", nodeIdx, node_or_leaf );
#endif

            if(node_or_leaf)
            {
                float4 nd_isect = make_float4(0.f, 0.f, 0.f, 0.f) ;

                bool nd_valid_isect(false);
                intersect_node_alt<CSGNode_traits>( nd_valid_isect, nd_isect, nd, root, plan0, itra0, parm, tmin, ray_origin, ray_direction, dumpxyz );
                // funny that hit or miss does not seem to be used here : presumably relying on the t value

#ifdef DEBUG_PIDXYZ
                //if(dumpxyz) printf("//intersect_tree_alt.CBT nd_valid_isect:%d \n", nd_valid_isect ) ;
#endif
                //if( !nd_valid_isect ) break ;   // BEHAVIOUR BREAKING : "SPHERE CLIPS" NOT VALID JUST MEANS A MISS

                nd_isect.w = copysignf( nd_isect.w, nodeIdx % 2 == 0 ? -1.f : 1.f );  // hijack t signbit, to record the side, LHS -ve

#ifdef DEBUG_PIDXYZ
                //if(dumpxyz) printf("//intersect_tree_alt.CBT  nodeIdx %d node_or_leaf %d nd_isect (%10.4f %10.4f %10.4f %10.4f) nd_valid_isect %d \n", nodeIdx, node_or_leaf, nd_isect.x, nd_isect.y, nd_isect.z, nd_isect.w, nd_valid_isect );
#endif
                ierr = csg_push(csg, nd_isect, nodeIdx );


#ifdef DEBUG_ALT
                assert( ierr == 0 );
#endif
                if(ierr) break ;
            }
            else
            {
                // operator node : peek at the top of the stack
#ifdef DEBUG_ALT
                assert(csg.curr >= 1);  // curr:1 means 2 items at slots 0,1
#endif
                bool firstLeft = signbit(csg.data[csg.curr].w) ;
                bool secondLeft = signbit(csg.data[csg.curr-1].w) ;

#ifdef DEBUG_PIDXYZ
               //if(dumpxyz) printf("//intersect_tree_alt.CBT  nodeIdx %d firstLeft %d secondLeft %d \n", nodeIdx, firstLeft, secondLeft );
#endif

#ifdef DEBUG_ALT
                if(!(firstLeft ^ secondLeft))
                {
                    printf("//intersect_tree_alt.CBT ERROR_XOR_SIDE nodeIdx %4d typecode %d tl %10.3f tr %10.3f sl %d sr %d \n",
                             nodeIdx, typecode, csg.data[csg.curr].w, csg.data[csg.curr-1].w, firstLeft, secondLeft );
                }
                assert(firstLeft ^ secondLeft);
#endif
                int left  = firstLeft ? csg.curr   : csg.curr-1 ;
                int right = firstLeft ? csg.curr-1 : csg.curr   ;

                IntersectionState_t l_state = CSG_CLASSIFY( csg.data[left],  ray_direction, tmin );
                IntersectionState_t r_state = CSG_CLASSIFY( csg.data[right], ray_direction, tmin );

                float t_left  = fabsf( csg.data[left].w );
                float t_right = fabsf( csg.data[right].w );

                bool leftIsCloser = t_left <= t_right ;

#ifdef DEBUG_PIDXYZ
                //  state :   0:Enter 1:Exit 2:Miss
                //if(dumpxyz) printf("//intersect_tree  nodeIdx %d left %d right %d l_state %d r_state %d t_left %10.3f t_right %10.3f leftIsCloser %d \n", nodeIdx, left, right, l_state, r_state, t_left, t_right, leftIsCloser );
#endif

#ifdef DEBUG_COS
                {
                    // dot products of ray_direction and normals for the two isect
                    float l_cos = csg.data[left].x*ray_direction.x + csg.data[left].y*ray_direction.y + csg.data[left].z*ray_direction.z ;
                    float r_cos = csg.data[right].x*ray_direction.x + csg.data[right].y*ray_direction.y + csg.data[right].z*ray_direction.z ;

                    printf("\n//intersect_tree_alt nodeIdx %3d t_left %10.4f t_right %10.4f leftIsCloser %d  l_state %5s r_state %5s l_cos*1e6f %10.4f r_cos*1e6f %10.4f \n",
                             nodeIdx, t_left, t_right, leftIsCloser,
                             IntersectionState::Name(l_state),
                             IntersectionState::Name(r_state),
                             l_cos*1e6f,
                             r_cos*1e6f
                    );

                }
#endif
                // it is impossible to Miss a complemented (signaled by -0.f) solid as it is unbounded
                // hence the below artificially changes leftIsCloser to reflect the unboundedness
                // and sets the corresponding states to Exit
                // see opticks/notes/issues/csg_complement.rst
                // these settings are only valid (and only needed) for misses

                // Q: where are complements set into the intersects ?
                // A: at the tail of intersect_leaf the normal is flipped for complemented solids
                //    even (actually especially) for MISS
                //

                bool l_complement = signbit(csg.data[left].x) ;
                bool r_complement = signbit(csg.data[right].x) ;

                // unbounded values are only valid for CSG_THETACUT State_Miss
                bool l_unbounded = signbit(csg.data[left].y) ;
                bool r_unbounded = signbit(csg.data[right].y) ;

                bool l_promote_miss = l_state == State_Miss && ( l_complement || l_unbounded ) ;
                bool r_promote_miss = r_state == State_Miss && ( r_complement || r_unbounded ) ;

#ifdef DEBUG_PIDXYZ
                //  state :   0:Enter 1:Exit 2:Miss
                //if(dumpxyz) printf("//intersect_tree  nodeIdx %d l/r_complement %d/%d l/r_unbounded %d/%d l/r_promote_miss %d/%d \n", nodeIdx, l_complement, r_complement, l_unbounded, r_unbounded, l_promote_miss, r_promote_miss );
#endif

                if(r_promote_miss)
                {
#ifdef DEBUG_RECORD
                    if(CSGRecord::ENABLED)
                    {
                        printf("// %3d : r_promote_miss setting leftIsCloser %d to true and r_state %5s to Exit \n",
                                nodeIdx, leftIsCloser, IntersectionState::Name(l_state)  );
                    }
#endif
                    r_state = State_Exit ;
                    leftIsCloser = true ;
               }

                if(l_promote_miss)
                {
#ifdef DEBUG_RECORD
                    if(CSGRecord::ENABLED)
                    {
                        printf("// %3d : l_promote_miss setting leftIsCloser %d to false and l_state %5s to Exit \n",
                                nodeIdx, leftIsCloser, IntersectionState::Name(r_state)  );
                    }
#endif
                    l_state = State_Exit ;
                    leftIsCloser = false ;
                }



                //int ctrl = lut.lookup( typecode , l_state, r_state, leftIsCloser ) ;

                int ctrl = leftIsCloser ?
                                           Kensler_LUT::lookup<true>(  typecode , l_state, r_state )
                                        :
                                           Kensler_LUT::lookup<false>( typecode , l_state, r_state )
                                        ;




#ifdef DEBUG_ALT
              /*
                printf("//alt.CBT %3d : stack peeking : left %d right %d (stackIdx)  %15s  l:%5s %10.4f    r:%5s %10.4f     leftIsCloser %d -> %s \n",
                           nodeIdx,left,right,
                           CSG::Name(typecode),
                           IntersectionState::Name(l_state), t_left,
                           IntersectionState::Name(r_state), t_right,
                           leftIsCloser,
                           CTRL::Name(ctrl)  );
               */
#endif


#ifdef DEBUG_RECORD
                if(CSGRecord::ENABLED)
                {
                    printf("// %3d CSG decision : left %d right %d (stackIdx)  %15s  l:%5s %10.4f    r:%5s %10.4f     leftIsCloser %d -> %s \n",
                           nodeIdx,left,right,
                           CSG::Name(typecode),
                           IntersectionState::Name(l_state), t_left,
                           IntersectionState::Name(r_state), t_right,
                           leftIsCloser,
                           CTRL::Name(ctrl)  );

                    quad6 rec ;
                    rec.zero();

                    rec.q0.f = csg.data[left] ;
                    rec.q1.f = csg.data[right] ;

                    U4U uu ;   // union u4:4*uchar u:unsigned
                    uu.u4.x = sbibit_PACK4( typecode, l_state, r_state, leftIsCloser ) ;  // 4*2bit into 8bit uchar
                    uu.u4.y = sbit_rPACK8( l_promote_miss, l_complement, l_unbounded, false, r_promote_miss, r_complement, r_unbounded, false );  // 8 bits into uchar
                    uu.u4.z = tloop ;
                    uu.u4.w = nodeIdx ;

                    rec.q2.u.x = uu.u ;
                    rec.q2.u.y = ctrl ;
                    rec.q2.u.z = 0u ;
                    rec.q2.u.w = 0u ;

                    // HMM: tmin arriving here not the advanced one when just looping a leaf
                    rec.q3.f.x = tmin ;  // specific to this tranche, can be advanced compared to t_min
                    rec.q3.f.y = t_min ; // overall
                    rec.q3.f.z = 0.f ;   // set to tminAdvanced when looping below
                    rec.q3.f.w = 0.f ;

                    // q4 is set below with result
                    // q5 currently unused

                    CSGRecord::record.push_back(rec);
                }
#endif


                unsigned act = UNDEFINED ;

                if(ctrl < CTRL_LOOP_A) // non-looping : CTRL_RETURN_MISS/CTRL_RETURN_A/CTRL_RETURN_B/CTRL_RETURN_FLIP_B "returning" with a push
                {
                    float4 result = ctrl == CTRL_RETURN_MISS ?  make_float4(0.f, 0.f, 0.f, 0.f ) : csg.data[ctrl == CTRL_RETURN_A ? left : right] ;
                    if(ctrl == CTRL_RETURN_FLIP_B)
                    {
                        result.x = -result.x ;
                        result.y = -result.y ;
                        result.z = -result.z ;
                    }
                    result.w = copysignf( result.w , nodeIdx % 2 == 0 ? -1.f : 1.f );
                    // record left/right in sign of t

                    ierr = csg_pop0(csg); if(ierr) break ;
                    ierr = csg_pop0(csg); if(ierr) break ;
                    ierr = csg_push(csg, result, nodeIdx );  if(ierr) break ;

                    act = CONTINUE ;

#ifdef DEBUG_RECORD
                    if(CSGRecord::ENABLED)
                    {
                        quad6& rec = CSGRecord::record.back();
                        rec.q4.f = result ;
                    }
#endif

                }
                else   //   CTRL_LOOP_A/CTRL_LOOP_B
                {
                    int loopside  = ctrl == CTRL_LOOP_A ? left : right ;
                    int otherside = ctrl == CTRL_LOOP_A ? right : left ;

                    unsigned leftIdx = 2*nodeIdx ;
                    unsigned rightIdx = leftIdx + 1;
                    unsigned otherIdx = ctrl == CTRL_LOOP_A ? rightIdx : leftIdx ;

                    float tminAdvanced = fabsf(csg.data[loopside].w) + propagate_epsilon ;
                    float4 other = csg.data[otherside] ;  // need tmp as pop about to invalidate indices

                    ierr = csg_pop0(csg);                   if(ierr) break ;
                    ierr = csg_pop0(csg);                   if(ierr) break ;
                    ierr = csg_push(csg, other, otherIdx ); if(ierr) break ;

                    // looping is effectively backtracking, pop both and put otherside back

                    unsigned endTree       = PACK4(  0,  0,  nodeIdx,  endIdx  );
                    unsigned leftTree      = PACK4(  0,  0,  leftIdx << (elevation-1), rightIdx << (elevation-1)) ;
                    //unsigned leftTreeNew   = PACK4(  0,  0,  1 << height             , rightIdx << (elevation-1)) ;
                    unsigned rightTree     = PACK4(  0,  0,  rightIdx << (elevation-1), nodeIdx );

                    unsigned loopTree  = ctrl == CTRL_LOOP_A ? leftTree : rightTree  ;

#ifdef DEBUG_RECORD
                    if(CSGRecord::ENABLED)
                    {
                        printf("// %3d : looping one side tminAdvanced %10.4f with eps %10.4f \n", nodeIdx, tminAdvanced, propagate_epsilon );
                        quad6& rec = CSGRecord::record.back();
                        rec.q3.f.z = tminAdvanced ;
                    }
#endif

#ifdef DEBUG_ALT
                   /**
                    printf("//intersect_tree_alt.CBT nodeIdx %2d height %2d depth %2d elevation %2d endTree %8x leftTree %8x rightTree %8x \n",
                              nodeIdx,
                              height,
                              depth,
                              elevation,
                              endTree,
                              leftTree,
                              rightTree);
                    **/
#endif

                   // push the tranche from here to endTree before pushing the backtracking tranche so known how to proceed after backtracking done
                   // (hmm: using tmin onwards to endTree looks a bit funny, maybe it should be advanced?)

                    ierr = tranche_push( tr, endTree,  tmin );         if(ierr) break ;
                    ierr = tranche_push( tr, loopTree, tminAdvanced ); if(ierr) break ;

                    act = BREAK  ;

#ifdef DEBUG_RECORD
                    if(CSGRecord::ENABLED)
                    printf("// %3d : looping :  act BREAK \n", nodeIdx );
#endif

                }                      // "return" or "recursive call"


                if(act == BREAK)
                {
#ifdef DEBUG_RECORD
                     if(CSGRecord::ENABLED)
                     printf("// %3d : break for backtracking \n", nodeIdx );
#endif
                     break ;
                }
            }                          // "primitive" or "operation"
            nodeIdx = POSTORDER_NEXT( nodeIdx, elevation ) ;
        }                     // node traversal
        if(ierr) break ;
    }                        // subtree tranches

    ierr |= (( csg.curr !=  0)  ? ERROR_END_EMPTY : 0)  ;

#ifdef DEBUG_RECORD
    if(CSGRecord::ENABLED)
    printf("// intersect_tree ierr %d csg.curr %d \n", ierr, csg.curr );
#endif
    if(csg.curr == 0)
    {
        const float4& ret = csg.data[0] ;
        isect.x = ret.x ;
        isect.y = ret.y ;
        isect.z = ret.z ;
        isect.w = ret.w ;
    }

    valid_isect = isect.w > 0.f ;  // ?
    return ;
}










/**
intersect_tree_alt srpn/RPN specialization
-------------------------------------------

In RPN serialization the root node is last in the buffer.
For example consider a simple union of two prim U[A,B]::


             [U]
              1

          [A]   [B]
           10   11


RPN serialization 0-based node offsets from first (not root) node::

    A     0                       [first]
    B     1
    U     2     numNode - 1       [last, root]
                numNode           [one beyond root]

Contrast with CBT serialization that uses level order::

    U                             [first, root]
    A
    B                             [last]


The edgecase of a bare listnode that is not within
a tree is exceptional in that the last node is not
root in that situation as it normally is in RPN tree serialization.
Rather the intersect algorithm must in that case start from the front.

This motivated adoption of node addressing from the first
and having first, last node args for generality between CBT and RPN
serialization.

An advantage of the rearrangement is that do not need
to access the root node to get the number of nodes -
as that is given directly from (last-first+1).
So can progress sequentially thru the buffer from
first to last (modulo Kensler looping).

**/

template <>
TREE_FUNC
void intersect_tree_alt<srpn_traits>(
    bool& valid_isect,
    float4& isect,
    const typename srpn_traits::NodePtr first,
    const typename srpn_traits::NodePtr last,
    const float4* plan0,
    const qat4* itra0,
    const sparm* parm,
    const float t_min,
    const float3& ray_origin,
    const float3& ray_direction,
    bool dumpxyz )
{
    const int numNode = srpn_traits::GetNumNode(first, last);
    float propagate_epsilon = 0.0001f ;

    csg_span tr ;  // formerly tranche
    csg_span_init( tr );
    csg_span_push( tr, 0, numNode , t_min );   // fullTree - offsets from first

    csg_isect csg ;
    csg_isect_init(csg);

    while (tr.curr > -1)
    {
        float tmin ;    // NB different from t_min when looping
        int beginIdx, endIdx ;
        csg_span_pop(tr, beginIdx, endIdx, tmin );

        int nodeIdx = beginIdx ;
        while( nodeIdx < endIdx )
        {
            const typename srpn_traits::NodePtr nd = first + nodeIdx  ;
            OpticksCSG_t typecode = (OpticksCSG_t)nd->typecode() ;

#ifdef DEBUG_ALT
            //printf("//intersect_tree_alt.RPN  nodeIdx %d CSG::Name %10s  \n", nodeIdx, CSG::Name(typecode) );
            assert( typecode > CSG_ZERO ); // NO BLANKS IN RPN
#endif
            bool listnode_or_leaf = typecode >= CSG_NODE ;
            int listprim = typecode >= CSG_NODE && typecode < CSG_LEAF ? nd->listprim() : 0 ;
            // listnode must increment past its prim

            if(listnode_or_leaf)
            {
                float4 nd_isect = make_float4(0.f, 0.f, 0.f, 0.f) ;
                bool nd_valid_isect(false);
                intersect_node_alt<srpn_traits>( nd_valid_isect, nd_isect, nd, nullptr, plan0, itra0, parm, tmin, ray_origin, ray_direction, dumpxyz );
                csg_isect_push(csg, nd_isect, SIDE_UNDEF );
            }
            else
            {

#ifdef DEBUG_ALT
                assert( csg.curr >= 1 ); // operator node - should be at least two isect on stack
#endif
                // operator node - should be at least two entries : peek at the top of the stack
                // RPN should push left then right, then pop right first - but looping will sometimes mess that up

                int topIdx = csg.curr ;
                int underIdx = csg.curr - 1 ;

                int topside = csg.side[topIdx] ;           // 0:UNDEF, 1:LEFT, 2:RIGHT
                int underside = csg.side[underIdx] ;
#ifdef DEBUG_ALT
                if( topside > SIDE_UNDEF && underside > SIDE_UNDEF )
                {
                    //printf("//alt_rpn csg.curr %d topside %d underside %d \n", csg.curr, topside, underside );
                    assert(topside != underside);  // THIS WAS BEING TRIPPED BEFORE FIXING THE NON-LOOPING SIDE BUG
                }
#endif
                // Standard RPN order: under = LEFT, top = RIGHT  (ie top_is_left:False)
                // Flip only when top is explicitly LEFT, or top is UNDEF and under is explicitly RIGHT

                bool top_is_left = (topside == SIDE_LEFT) ||
                                   (topside == SIDE_UNDEF && underside == SIDE_RIGHT) ;

                int left  = top_is_left ? topIdx : underIdx ;
                int right = top_is_left ? underIdx : topIdx ;

                IntersectionState_t l_state = CSG_CLASSIFY( csg.data[left],  ray_direction, tmin );
                IntersectionState_t r_state = CSG_CLASSIFY( csg.data[right], ray_direction, tmin );

                float t_left  = fabsf( csg.data[left].w );
                float t_right = fabsf( csg.data[right].w );

                bool leftIsCloser = t_left <= t_right ;

                // it is impossible to Miss a complemented (signaled by -0.f) solid as it is unbounded
                // hence the below artificially changes leftIsCloser to reflect the unboundedness
                // and sets the corresponding states to Exit
                // see opticks/notes/issues/csg_complement.rst
                // these settings are only valid (and only needed) for misses

                // Q: where are complements set into the intersects ?
                // A: at the tail of intersect_leaf the normal is flipped for complemented solids
                //    even (actually especially) for MISS

                bool l_complement = signbit(csg.data[left].x) ;
                bool r_complement = signbit(csg.data[right].x) ;

                // unbounded values are only valid for CSG_THETACUT State_Miss
                bool l_unbounded = signbit(csg.data[left].y) ;
                bool r_unbounded = signbit(csg.data[right].y) ;

                bool l_promote_miss = l_state == State_Miss && ( l_complement || l_unbounded ) ;
                bool r_promote_miss = r_state == State_Miss && ( r_complement || r_unbounded ) ;

                if(r_promote_miss)
                {
                    r_state = State_Exit ;
                    leftIsCloser = true ;
               }

                if(l_promote_miss)
                {
                    l_state = State_Exit ;
                    leftIsCloser = false ;
                }


                int ctrl = leftIsCloser ?
                                           Kensler_LUT::lookup<true>(  typecode , l_state, r_state )
                                        :
                                           Kensler_LUT::lookup<false>( typecode , l_state, r_state )
                                        ;

                unsigned act = UNDEFINED ;
                if(ctrl < CTRL_LOOP_A) // non-looping : CTRL_RETURN_MISS/CTRL_RETURN_A/CTRL_RETURN_B/CTRL_RETURN_FLIP_B "returning" with a push
                {
                    float4 result = ctrl == CTRL_RETURN_MISS ?  make_float4(0.f, 0.f, 0.f, 0.f ) : csg.data[ctrl == CTRL_RETURN_A ? left : right] ;
                    if(ctrl == CTRL_RETURN_FLIP_B)
                    {
                        result.x = -result.x ;
                        result.y = -result.y ;
                        result.z = -result.z ;
                    }

                    csg_isect_pop0_pair(csg);
                    csg_isect_push(csg, result, SIDE_UNDEF );  // SIDE_LEFT/RIGHT here is irrelevant at higher level - only when looping must record SIDE_LEFT/RIGHT
#ifdef DEBUG_ALT
                    //printf("//alt_rpn.OPER.nonloop.postpush csg.curr %d csg.side[csg.curr] %d \n", csg.curr, csg.side[csg.curr] );
#endif

                    act = CONTINUE ;
                }
                else   //   CTRL_LOOP_A/CTRL_LOOP_B
                {
                    bool loopLeft = ctrl == CTRL_LOOP_A ;
                    int loopside_stack_ptr = loopLeft ? left  : right ;
                    int keepside_stack_ptr = loopLeft ? right : left ;
                    int keepside           = loopLeft ? SIDE_RIGHT : SIDE_LEFT ;
                    float4 keepisect       = csg.data[keepside_stack_ptr] ;       // need keepisect as pop about to invalidate indices

                    float tminAdvanced = fabsf(csg.data[loopside_stack_ptr].w) + propagate_epsilon ;

                    // pop both and put keepside back
                    csg_isect_pop0_pair(csg);
                    csg_isect_push(csg, keepisect, keepside );
#ifdef DEBUG_ALT
                    //printf("//alt_rpn.OPER.looping.postpush csg.curr %d csg.side[csg.curr] %d \n", csg.curr, csg.side[csg.curr] );
#endif

                    int leftspan = nd->leftspan();
                    int rightspan = nd->rightspan();

                    int loopStart = loopLeft ? nodeIdx - rightspan - leftspan : nodeIdx - rightspan  ;
                    int loopEnd   = loopLeft ? nodeIdx - rightspan            : nodeIdx              ;
#ifdef DEBUG_ALT
                    //printf("//alt_rpn nodeIdx:%d loopStart:%d loopEnd:%d numNode:%d loopLeft:%d loopside_stack_ptr:%d left:%d right:%d \n",
                    //                   nodeIdx,  loopStart,   loopEnd,   numNode,   loopLeft,   loopside_stack_ptr,   left,   right  );
                    assert( loopStart >= 0 && loopEnd < numNode );
#endif

                    // after looping need to repeat this nodeIdx operator combination
                    // with one side updated - hence must start from nodeIdx after looping
                    // (not nodeIdx+1 which would skip the operator re-combination)
                    // NB - due to this same level revisit must record keepside LEFT/RIGHT above

                    csg_span_push( tr, nodeIdx,   endIdx,  tmin );
                    csg_span_push( tr, loopStart, loopEnd, tminAdvanced );

                    act = BREAK  ;
                }                      // "return" or "recursive call"

                if(act == BREAK)
                {
                     break ;
                }
            }                             // "primitive" or "operation"
            nodeIdx += 1 + listprim ;     // RPN serialization is inherently in postorder - so just increment
        }                                 // node traversal
    }                                     // subtree tranches


    if(csg.curr == 0)
    {
        const float4& ret = csg.data[0] ;
        isect.x = ret.x ;
        isect.y = ret.y ;
        isect.z = ret.z ;
        isect.w = ret.w ;
    }

    valid_isect = isect.w > 0.f ;  // ?

#ifdef DEBUG_STACK
    //printf("//DEBUG_STACK csg.curr %d tr.curr %d -- csg.currmax %d tr.currmax %d \n", csg.curr, tr.curr, csg.currmax, tr.currmax );
    quad entry ;
    entry.i.x = csg.currmax + 1 ;  // high water mark of the entries in isect stack for this intersect
    entry.i.y = tr.currmax + 1 ;   // high water mark of entries in tranche stack for this intersect
    entry.i.z = 0 ;
    entry.i.w = 0 ;
    CSGRec::entry.push_back(entry);
#endif

    return ;
}





/**
intersect_prim_alt
-------------------

HMM : numNode like this is a bit tricky::

    const int numNode = static_cast<int>(last - first) + 1 ;

In CBT with listnode prim tacked on the end - is last the last CBT binary tree node ?

**/


template <typename Traits>
TREE_FUNC
void intersect_prim_alt(
    bool& valid_isect,
    float4& isect,
    const typename Traits::NodePtr first,
    const typename Traits::NodePtr last,
    const float4* plan,
    const qat4* itra,
    const sparm* parm,
    const float t_min,
    const float3& ray_origin,
    const float3& ray_direction,
    bool dumpxyz )
{
    const typename Traits::NodePtr root = Traits::GetRoot(first, last ); // CBT: always first, RPN: mostly last, first for bare listnode
    const unsigned typecode = root->typecode() ;
#ifdef DEBUG
    printf("//intersect_prim_alt typecode %u1 name %s \n", typecode, CSG::Name(typecode) );
#endif
#ifdef DEBUG_PIDXYZ
    //if(dumpxyz) printf("//intersect_prim_alt typecode %u \n", typecode  );
#endif

    if( typecode >= CSG_LEAF )
    {
        intersect_leaf_alt<Traits>( valid_isect,  isect, root, plan, itra, parm, t_min, ray_origin, ray_direction, dumpxyz ) ;
    }
    else if( typecode < CSG_NODE )
    {
        intersect_tree_alt<Traits>( valid_isect,  isect, first, last, plan, itra, parm, t_min, ray_origin, ray_direction, dumpxyz ) ;
    }
#ifdef WITH_CONTIGUOUS
    else if( typecode == CSG_CONTIGUOUS )
    {
        intersect_node_contiguous_alt<Traits>( valid_isect, isect, first, last, plan, itra, parm, t_min, ray_origin, ray_direction, dumpxyz ) ;
    }
#endif
    else if( typecode == CSG_DISCONTIGUOUS )
    {
        intersect_node_discontiguous_alt<Traits>( valid_isect, isect, first, last, plan, itra, parm, t_min, ray_origin, ray_direction, dumpxyz ) ;
    }
    else if( typecode == CSG_OVERLAP )
    {
        intersect_node_overlap_alt<Traits>(       valid_isect, isect, first, last, plan, itra, parm, t_min, ray_origin, ray_direction, dumpxyz ) ;
    }
}




template <typename Traits>
TREE_FUNC
float distance_prim_alt(
    const float3& global_position,
    const typename Traits::NodePtr node,
    const float4* plan,
    const qat4* itra,
    const sparm* parm)
{
    const unsigned typecode = node->typecode() ;
    float distance = -1.f ;
    if( typecode >= CSG_LEAF )       // leaf nodes
    {
        distance = distance_leaf_alt<Traits>(global_position, node, plan, itra, parm );
    }
    else if( typecode < CSG_NODE )   // boolean tree nodes
    {
        distance = distance_tree_alt<Traits>(global_position, node, plan, itra, parm );
    }
    else                             // list nodes
    {
        distance = distance_node_list_alt<Traits>( typecode, global_position, node, node, plan, itra, parm ) ;
    }
    return distance ;
}


