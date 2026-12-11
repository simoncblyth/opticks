#pragma once

/**
srpn_traits
------------

Traits aiming to allow testing alternate node impl without lots of code duplication.
NB accessors must follow signatures of CSGNode_traits from CSGNode.h

**/


#if defined(__CUDACC__) || defined(__CUDABE__)
#    define SRPN_METHOD __host__ __device__ __forceinline__
#else
#    define SRPN_METHOD inline
#endif

#include "sparm.h"

struct srpn_traits
{
    using NodeType = srpn ;
    using NodePtr = const srpn* ;
    static constexpr bool RPN = true ;

    SRPN_METHOD static int GetNumNode(const NodePtr first, const NodePtr last)
    {
        return static_cast<int>(last - first) + 1 ;
    }

    SRPN_METHOD static NodePtr GetRoot(const NodePtr first, const NodePtr last)
    {
        return first->is_listnode() ? first : last ;
    }

    SRPN_METHOD static void GetParm(NodePtr node, quad& q0, quad& q1, const sparm* parm)
    {
        int idx = node->index();
        q0 = parm[idx].q0 ;
        q1 = parm[idx].q1 ;
    }

    SRPN_METHOD static const qat4* GetItra(NodePtr node, const qat4* itra)
    {
        return node->is_identity_transform() ? nullptr : itra + node->index() ;     // index is 0-based  - only non-identity transforms are stored
    }

    SRPN_METHOD static  int GetListPrimCount(NodePtr node)
    {
        return node->listprim();
    }
    SRPN_METHOD static  int GetListPrimOffset(NodePtr node)
    {
        return 1 ; // with RPN the prim immediately follow the listnode
    }
    SRPN_METHOD static  NodePtr  GetListPrimNode(NodePtr node, NodePtr /*root*/, int offset, int idx )
    {
        return node + offset + idx ;
    }
};

