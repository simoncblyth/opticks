#pragma once
/**
s_RPN.h
========

NB upload handled by CSGFoundry::upload for RPN flavor CSGFoundry

**/

#include "srpn.h"
#include "sparm.h"
#include "sqat4.h"

#include "spri.h"
#include "sn.h"
#include <cassert>
#include <vector>
#include "NPFold.h"


struct s_RPN
{
    enum { IMAX = 50000 } ;

    std::vector<spri>   pri ;   // same info as CSGPrim

    std::vector<srpn>   node ;
    std::vector<sparm>  parm ;
    std::vector<qat4>   itra ;
    std::vector<float4> plan ;   // WIP - HMM would need to get planIdx planNum from q0

    std::vector<int>    lvid ;   // debug only

    s_RPN();
    void init();

    int  add_pri( int nn );   // declares the next nn add_node belong to this pri
    void add_node( const sn* nd, const double* v_data );

    bool is_empty() const ;
    void add_opernode( unsigned typecode, unsigned leftspan, unsigned rightspan, int lvid );
    void add_listnode( unsigned typecode, unsigned num_listprim, int lvid );
    void add_leafnode( unsigned typecode, bool complement, bool identity, sparm pa, qat4 tr, int lvid );

    NPFold* serialize() const ;
    void import_(const NPFold* fold);

    void save(const char* base, const char* rel) const;
    void load(const char* base, const char* rel);

    void save(const char* dir) const ;
    void load(const char* dir);

    std::string desc() const ;
    std::string desc_pri(int priIdx) const;


};

inline s_RPN::s_RPN()
{
    init();
}

inline void s_RPN::init()
{
    pri.reserve(IMAX);
    node.reserve(IMAX);
    parm.reserve(IMAX);
    itra.reserve(IMAX);
    plan.reserve(IMAX);
}



inline int s_RPN::add_pri( int numNode )
{
    int priIdx = pri.size();
    int nodeOffset = node.size();
    spri pr {priIdx, numNode, nodeOffset } ;

    pri.push_back( pr );

    return priIdx ;
}


inline void s_RPN::add_node(const sn* nd, const double* v_data  )
{
    assert( nd->is_zero() == false && " ERROR - SHOULD BE ONLY ACTUAL NODES - RPN HAS NO PADDING CSG_ZERO NODES");
    if(nd->is_operator())
    {
        add_opernode( nd->typecode, nd->leftspan(), nd->rightspan(), nd->lvid );
    }
    else if(nd->is_listnode())
    {
        add_listnode( nd->typecode, nd->num_child(), nd->lvid );
    }
    else if(nd->is_primitive())
    {
        sparm pa(nd->getPA_data());
        qat4  it(v_data) ;

        add_leafnode( nd->typecode, nd->is_complement() , it.is_identity(), pa, it, nd->lvid );
    }
}


inline bool s_RPN::is_empty() const
{
    return node.size() == 0 && parm.size() == 0 && itra.size() == 0 ;
}

inline void s_RPN::add_opernode( unsigned typecode, unsigned leftspan, unsigned rightspan, int _lvid )
{
    srpn nd = {} ;
    nd.set_opernode(typecode, leftspan, rightspan);
    node.push_back(nd);
    lvid.push_back(_lvid);
}

inline void s_RPN::add_listnode( unsigned typecode, unsigned num_listprim, int _lvid )
{
    srpn nd = {} ;
    nd.set_listnode(typecode, num_listprim );
    node.push_back(nd);
    lvid.push_back(_lvid);
}

inline void s_RPN::add_leafnode( unsigned typecode, bool complement, bool identity, sparm pa, qat4 it, int _lvid )
{
    assert( parm.size() == itra.size() );
    unsigned index = parm.size();
    parm.push_back(pa);
    itra.push_back(it);

    srpn nd = {} ;
    nd.set_leafnode( typecode, complement, identity, index );
    node.push_back(nd);
    lvid.push_back(_lvid);
}
inline NPFold* s_RPN::serialize() const
{
    NPFold* fold = new NPFold ;
    fold->add("node", NPX::ArrayFromVec<unsigned, srpn>( node, -1 )) ;  // -1:suppress extra dimension
    fold->add("itra", NPX::ArrayFromVec<float,    qat4>( itra, 4, 4 )) ;
    fold->add("parm", NPX::ArrayFromVec<float,   sparm>( parm, 2, 4 )) ;
    fold->add("lvid", NPX::ArrayFromVec<int, int>( lvid, -1 )) ;  // -1:suppress extra dimension
    return fold ;
}
inline void s_RPN::import_(const NPFold* fold)
{
    NPX::VecFromArray<srpn>(  node , fold->get("node")  );
    NPX::VecFromArray<qat4>(  itra , fold->get("itra")  );
    NPX::VecFromArray<sparm>( parm , fold->get("parm")  );
    NPX::VecFromArray<int>(   lvid , fold->get("lvid")  );
}


inline void s_RPN::save(const char* base, const char* rel) const
{
    NPFold* fold = serialize();
    fold->save(base, rel);
}
inline void s_RPN::load(const char* base, const char* rel)
{
    const char* dir = spath::Resolve(base, rel);
    NPFold* fold = NPFold::Load(dir);
    import_(fold);
}

inline void s_RPN::save(const char* dir) const
{
    NPFold* fold = serialize();
    fold->save(dir);
}
inline void s_RPN::load(const char* dir_)
{
    const char* dir = spath::Resolve(dir_);
    NPFold* fold = NPFold::Load(dir);
    import_(fold);
}


inline std::string s_RPN::desc() const
{
    std::stringstream ss;
    ss << "[s_RPN.desc " ;
    ss << " pri:" << pri.size() << "" ;
    ss << " node:" << node.size() << "" ;
    ss << " lvid:" << lvid.size() << "" ;
    ss << " itra:" << itra.size() << "" ;
    ss << " parm:" << parm.size() << "\n" ;

    ss << "-node,lvid[\n" ;
    for(size_t i=0 ; i < node.size() ; i++) ss << node[i].desc() << " lv " << lvid[i] << "\n" ;
    ss << "-node, lvid]\n" ;

    ss << "-itra[\n" ;
    for(size_t i=0 ; i < itra.size() ; i++) ss << itra[i].desc() << "\n" ;
    ss << "-itra]\n" ;

    ss << "-parm[\n" ;
    for(size_t i=0 ; i < parm.size() ; i++) ss << parm[i].desc() << "\n" ;
    ss << "-parm]\n" ;

    ss << "]s_RPN.desc\n" ;
    std::string str = ss.str();
    return str ;
}

inline std::string s_RPN::desc_pri(int priIdx) const
{
    const spri& pr = pri[priIdx];
    std::stringstream ss;
    ss << "[s_RPN.desc_pri " << pr.desc() << "\n" ;
    for(int i=pr.nodeOffset ; i < pr.nodeOffset + pr.numNode ; i++) ss << node[i].desc() << " lv " << lvid[i] << "\n" ;
    ss << "]s_RPN.desc_pri\n" ;
    std::string str = ss.str();
    return str ;
}

