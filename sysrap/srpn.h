#pragma once
/**
srpn.h : 32 bit CSG node representation intended for use with RPN Reverse Polish Notation serialization
==========================================================================================================

All node groups have typecode and nodetype

opernode
    typecode[7] nodetype[2] leftspan[11] rightspan[11] spare[1] (7+2+11+11+1 = 32)

listnode
    typecode[7] nodetype[2] listprim[10] spare[13] (7+2+10+13 = 32)

primnode
    typecode[7] nodetype[2] complement[1] + identity[1] + index[16] + spare[5] (7+2+1+1+16+5 = 32)


As could not fit large enough separate indices for param and transforms
into the 32 bits of primnode - decide to share an index between param
and transforms and add an identity bit to avoid pointless access to
identity transforms. This shared index means that RPN serialization will need
to also populate rpn_param and rpn_transform buffers minting the shared
index as it goes.

**/


#if defined(__CUDACC__) || defined(__CUDABE__)
#    define SRPN_METHOD __host__ __device__ __forceinline__
#else
#    define SRPN_METHOD inline
#endif


#if defined(__CUDACC__) || defined(__CUDABE__)
#else
#include <string>
#include <iostream>
#include <iomanip>
#include <sstream>
#include "OpticksCSG.h"  // will switch to this as standard in future

#endif


struct srpn
{
    enum { NODE_ZERO, NODE_OPER, NODE_LIST, NODE_LEAF } ;

    unsigned data;

    SRPN_METHOD srpn() : data(0) {}
    SRPN_METHOD explicit srpn(unsigned raw) : data(raw) {}

    SRPN_METHOD int typecode() const ;
    SRPN_METHOD int nodetype() const ;

    SRPN_METHOD void set_opernode( int typecode, int leftspan, int rightspan );  // 7 + 11 + 11 = 29
    SRPN_METHOD int leftspan() const ;
    SRPN_METHOD int rightspan() const ;

    SRPN_METHOD void set_listnode( int typecode, int num_listprim );   // 7 + 10
    SRPN_METHOD int listprim() const ;

    SRPN_METHOD void set_leafnode( int typecode, bool complement, bool identity, int index ); // 7 + 1 + 1 + 16 = 25
    SRPN_METHOD bool is_identity_transform() const ;
    SRPN_METHOD bool is_complement() const ;

    SRPN_METHOD bool is_zeronode() const ;
    SRPN_METHOD bool is_opernode() const ;
    SRPN_METHOD bool is_listnode() const ;
    SRPN_METHOD bool is_leafnode() const ;

    SRPN_METHOD int  index() const ;  // shared index into rpn_param + rpn_tran buffers

    SRPN_METHOD int subNum() const ;

#if defined(__CUDACC__) || defined(__CUDABE__)
#else
    std::string desc() const ;
#endif


};


SRPN_METHOD void srpn::set_opernode(int typecode, int leftspan, int rightspan) // 7 + 2 + 11 + 11 = 31
{
    int nodetype = NODE_OPER ;
    data = ((typecode & 0x7Fu)   << 0 ) |
           ((nodetype & 0x3u)    << 7 ) |
           ((leftspan & 0x7FFu)  << 9 ) |
           ((rightspan & 0x7FFu) << 20);
}

SRPN_METHOD int srpn::typecode() const { return  ( data >> 0 ) & 0x7Fu ; }
SRPN_METHOD int srpn::nodetype() const { return  ( data >> 7 ) & 0x3u ; }
SRPN_METHOD int srpn::leftspan() const { return  ( data >> 9 ) & 0x7FFu ; }
SRPN_METHOD int srpn::rightspan() const { return ( data >> 20 ) & 0x7FFu ; }   // 7 + 2 + 11 = 20


SRPN_METHOD void srpn::set_listnode(int typecode, int num_listprim) // 7 + 10
{
    int nodetype = NODE_LIST ;
    data = ((typecode     & 0x7Fu)  << 0)|
           ((nodetype     & 0x3u )  << 7)|
           ((num_listprim & 0x3FFu) << 9);
}
SRPN_METHOD int srpn::listprim() const { return (data >> 9) & 0x3FFu; }


SRPN_METHOD void srpn::set_leafnode(int typecode, bool complement, bool identity, int index) // 7 + 1 + 1 + 16 = 25
{
    int nodetype = NODE_LEAF ;
    data = ((typecode & 0x7Fu)     <<  0) |
           ((nodetype & 0x3u )     <<  7) |
           ((complement ? 1u : 0u) <<  9) |
           ((identity ? 1u : 0u)   << 10) |
           ((index & 0xFFFFu)      << 11);
}
SRPN_METHOD bool srpn::is_complement() const {           return ((data >>  9) & 0x1u) != 0; }
SRPN_METHOD bool srpn::is_identity_transform() const   { return ((data >> 10) & 0x1u) != 0; }


SRPN_METHOD bool srpn::is_zeronode() const {  return nodetype() == NODE_ZERO ; }
SRPN_METHOD bool srpn::is_opernode() const {  return nodetype() == NODE_OPER ; }
SRPN_METHOD bool srpn::is_listnode() const {  return nodetype() == NODE_LIST ; }
SRPN_METHOD bool srpn::is_leafnode() const {  return nodetype() == NODE_LEAF ; }




SRPN_METHOD int srpn::index() const {                    return  (data >> 11) & 0xFFFFu; }

/**
srpn::subNum (historical name to match CSGNode, "totalNode" more appropriate)
------------------------------------------------------------------------------

See CSGImport::importPrim where CSGNode::setSubNum
is called for compound nodes - including the root node of boolean trees.

Q: Do leftspan/rightspan in RPN geometry include the prim of listnode within the left and right subtrees ?
A: YES, it must do for navigation by span to work - see sn::leftspan comment

**/

SRPN_METHOD int srpn::subNum() const
{
    int tc = typecode();
    return tc < CSG_LEAF ? ( tc < CSG_NODE ?  1u + leftspan() + rightspan() : 1u + listprim() ) : 1u ;
}



#if defined(__CUDACC__) || defined(__CUDABE__)
#else

SRPN_METHOD std::string srpn::desc() const
{
    unsigned tc = typecode();
    std::stringstream ss ;

    if(CSG::IsOperator(tc))       ss << "OPER " ;
    else if(CSG::IsList(tc))      ss << "LIST " ;
    else if(CSG::IsPrimitive(tc)) ss << "PRIM " ;
    else                          ss << "ERR? " ;

    if(     is_zeronode()) ss << "zero " ;
    else if(is_opernode()) ss << "oper " ;
    else if(is_listnode()) ss << "list " ;
    else if(is_leafnode()) ss << "leaf " ;


    ss << std::setw(25) << CSG::Name(tc) << " " ;

    if(CSG::IsOperator(tc))
    {
        ss << "left      " << std::setw(4) << leftspan()  << " " ;
        ss << "right     " << std::setw(4) << rightspan() << " " ;
    }
    else if(CSG::IsList(tc))
    {
        ss << "listprim  " << std::setw(4) << listprim() << " " ;
    }
    else if(CSG::IsPrimitive(tc))
    {
        ss << "is_identity_transform    " << std::setw(1) << ( is_identity_transform() ? "Y" : "N" )   << " " ;
        ss << "is_complement            " << std::setw(1) << ( is_complement() ? "Y" : "N" ) << " ";
        ss << "index                    " << std::setw(10) << index() << " " ;
    }
    std::string str = ss.str() ;
    return str ;
}

#endif



