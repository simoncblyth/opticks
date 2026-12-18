#pragma once
/**
squad.h
=========

This builds on CUDA types and functions and scuda.h that extends those::

    /usr/local/cuda/include/vector_types.h
    /usr/local/cuda/include/vector_functions.h
    /usr/local/cuda/include/vector_functions.hpp

The vector types include::

    float4
    int4
    uint4

    double4
    longlong4
    ulonglong4

**/

#if defined(__CUDACC__) || defined(__CUDABE__)
#    define SQUAD_METHOD __host__ __device__ __forceinline__
#else
#    define SQUAD_METHOD inline
#endif


#if defined(__CUDACC__) || defined(__CUDABE__)
#else
   #include <iostream>
   #include <iomanip>
   #include <sstream>
   #include <vector>
   #include <array>
   #include <cstring>
   #include <cassert>

   #include <algorithm>
   #include <cfloat>
   #include <cmath>
   #include <cstddef>
   #include <iterator>

   #include "NP.hh"
#endif


union UIF
{
   float    f ;
   int      i ;
   unsigned u ;
};


union quad
{
    float4 f ;
    int4   i ;
    uint4  u ;

    // used by CSG/csg_intersect_leaf_convexpolyhedron.h
    SQUAD_METHOD unsigned planeIdx() const { return u.x ; }  // 1-based, 0 meaning none
    SQUAD_METHOD unsigned planeNum() const { return u.y ; }
    SQUAD_METHOD void setPlaneIdx(unsigned idx){  u.x = idx ; }
    SQUAD_METHOD void setPlaneNum(unsigned num){  u.y = num ; }

};



union hquad
{
    short4  s ;
    ushort4 u ;
};

struct hquad2
{
    hquad q0 ;
    hquad q1 ;
};


inline unsigned int_as_unsigned( int value )
{
   UIF uif ;
   uif.i = value ;
   return uif.u ;
}

inline int unsigned_as_int( unsigned value )
{
   UIF uif ;
   uif.u = value ;
   return uif.i ;
}


/**
squad.h/quad2
--------------

Previous::

    +----------------------+---------------------+------------------------+-----------------------------+
    | f:normal_x           | f:normal_y          | f:normal_z             | f:distance                  |
    +----------------------+---------------------+------------------------+-----------------------------+
    | f:lposcost           | u:iindex            | u:identity             | u:globalPrimIdx_boundary    |
    +----------------------+---------------------+------------------------+-----------------------------+

Current::

    +----------------------+---------------------+------------------------+-----------------------------+
    | f:normal_x           | f:normal_y          | f:normal_z             | f:distance                  |
    +----------------------+---------------------+------------------------+-----------------------------+
    | f:lposcost           | f:lposfphi          | u:iindex_identity      | u:globalPrimIdx_boundary    |
    +----------------------+---------------------+------------------------+-----------------------------+

    Rearranged to squeeze in f:lposfphi, as that can avoid transform lookups with future photonlite/hitlite,
    as no post-sim CPU transforms would then be needed to get "muon" hits.


f:lposcost
    Local frame position cos(theta) of intersect,
    canonically calculated in CSGOptiX7.cu:__intersection__is
    scuda.h:normalize_cost(ray_origin + isect.w*ray_direction )
    where scuda.h:normalize_cost is v.z/sqrtf(dot(v, v))

    This is kinda imagining a sphere thru the intersection point
    which is likely onto an ellipsoid or a box or anything
    to provide a standard way of giving a z-polar measure.

f:lposfphi
    Local frame position normalized phi fraction,
    obtained from scuda.h:normalize_fphi


u:iindex
    see cx:CSGOptiX7.cu:__closesthit__ch
    0-based index within IAS (optixGetInstanceIndex)

u:identity
    see cx:CSGOptiX7.cu:__closesthit__ch

    749 extern "C" __global__ void __closesthit__ch()
    750 {
    751     unsigned iindex = optixGetInstanceIndex() ;
    752     unsigned identity = optixGetInstanceId() ;
    753     unsigned iindex_identity = (( iindex & 0xffffu ) << 16 ) | ( identity & 0xffffu ) ;
    754

    808         prd->set_iindex_identity_( iindex_identity ) ;
    809         prd->set_globalPrimIdx_boundary_(  globalPrimIdx_boundary ) ;
    810         prd->set_lpos(lposcost, lposfphi);
    811





    FROM July 2023
        instance_id which is *sensor_identifier+1* (as need lpmtid for QPMT),
        zero means not-a-sensor GPU side

        [THIS LESS AMENABLE TO PACKING, AS EXPTS MAY USE WHACKY SENSOR_IDENTIFIER RANGES]


    FORMERLY
        (( prim_idx & 0xffff ) << 16 ) | ( instance_id & 0xffff )

        prim_idx:optixGetPrimitiveIndex
            see cx:GAS_Builder::MakeCustomPrimitivesBI_11N
            (1+index-of-CSGPrim within CSGSolid/GAS)

        instance_id:optixGetInstanceId
            user supplied instanceId, within identity are
            restricted to 16 bits::

                In [1]: 0xffff
                Out[1]: 65535

            * sy:sqat4::get_IAS_OptixInstance_instanceId
            * cx:IAS_Builder::CollectInstances



u:boundary
    crucial bnd index representing unique (omat,osur,isur,imat)
    material/surface sandwich

**/
struct quad2
{
    quad q0 ;
    quad q1 ;


    SQUAD_METHOD void zero();
    SQUAD_METHOD float* data() ;
    SQUAD_METHOD const float* cdata() const ;

    SQUAD_METHOD float3* normal() ;
    SQUAD_METHOD const float3* normal() const ;
    SQUAD_METHOD float    distance() const ;
    SQUAD_METHOD void     distance_add(float delta);

    SQUAD_METHOD float lposcost() const ;
    SQUAD_METHOD float lposfphi() const ;
    SQUAD_METHOD void  set_lpos(float lposcost, float lposfphi );

    SQUAD_METHOD void set_iindex_identity_(  unsigned ii_id );
    SQUAD_METHOD void set_iindex_identity(unsigned ii, unsigned id );
    SQUAD_METHOD unsigned iindex_identity() const ;
    SQUAD_METHOD unsigned iindex() const ;
    SQUAD_METHOD unsigned identity() const ;

    SQUAD_METHOD void set_globalPrimIdx_boundary_(unsigned globalPrimIdx_boundary);
    SQUAD_METHOD void set_globalPrimIdx_boundary(unsigned gp, unsigned bn);
    SQUAD_METHOD unsigned globalPrimIdx_boundary() const ;
    SQUAD_METHOD unsigned globalPrimIdx() const ;
    SQUAD_METHOD unsigned boundary() const ;
    SQUAD_METHOD bool is_boundary_miss() const ;



#if defined(__CUDACC__) || defined(__CUDABE__)
#else
    std::string desc() const ;
    static quad2 make_eprd();
    void eprd() ;
#endif
};

void quad2::zero()
{
    q0.u.x = 0 ; q0.u.y = 0 ; q0.u.z = 0 ; q0.u.w = 0 ;
    q1.u.x = 0 ; q1.u.y = 0 ; q1.u.z = 0 ; q1.u.w = 0 ;
}


SQUAD_METHOD float*         quad2::data() {           return &q0.f.x ; }
SQUAD_METHOD const float*   quad2::cdata() const  {   return &q0.f.x ; }

SQUAD_METHOD float3*        quad2::normal() {           return (float3*)&q0.f.x ; }
SQUAD_METHOD const float3*  quad2::normal() const {     return (float3*)&q0.f.x ; }
SQUAD_METHOD float          quad2::distance() const {   return q0.f.w ; }
SQUAD_METHOD void           quad2::distance_add( float delta ){ q0.f.w += delta ; }


SQUAD_METHOD float          quad2::lposcost() const {   return q1.f.x ; }
SQUAD_METHOD float          quad2::lposfphi() const {   return q1.f.y ; }
SQUAD_METHOD void           quad2::set_lpos(float lposcost, float lposfphi){ q1.f.x = lposcost ; q1.f.y = lposfphi ;   }

SQUAD_METHOD void           quad2::set_iindex_identity_(unsigned ii_id) {           q1.u.z = ii_id ;  }
SQUAD_METHOD void           quad2::set_iindex_identity( unsigned ii, unsigned id) { q1.u.z = (( ii & 0xffffu ) << 16 ) | ( id & 0xffffu ) ;  }
SQUAD_METHOD unsigned       quad2::iindex_identity() const { return q1.u.z ; }
SQUAD_METHOD unsigned       quad2::iindex() const {          return q1.u.z >> 16 ; }
SQUAD_METHOD unsigned       quad2::identity() const {        return q1.u.z & 0xffffu ; }


SQUAD_METHOD void           quad2::set_globalPrimIdx_boundary_(unsigned globalPrimIdx_boundary) {          q1.u.w = globalPrimIdx_boundary ;  }
SQUAD_METHOD void           quad2::set_globalPrimIdx_boundary(unsigned globalPrimIdx, unsigned boundary) { q1.u.w = (( globalPrimIdx & 0xffffu ) << 16 ) | ( boundary & 0xffffu ) ; }
SQUAD_METHOD unsigned       quad2::globalPrimIdx_boundary() const {              return   q1.u.w ; }
SQUAD_METHOD unsigned       quad2::globalPrimIdx() const {                       return   q1.u.w >> 16 ; }
SQUAD_METHOD unsigned       quad2::boundary() const {                            return   q1.u.w & 0xffffu ; }

SQUAD_METHOD bool           quad2::is_boundary_miss() const {                    return ( q1.u.w & 0xffffu ) == 0xffffu ; }


struct quad4
{
    quad q0 ;
    quad q1 ;
    quad q2 ;
    quad q3 ;

    SQUAD_METHOD void zero();
    SQUAD_METHOD float* data() ;
    SQUAD_METHOD const float* cdata() const ;

    SQUAD_METHOD float3* v0() const ;
    SQUAD_METHOD float3* v1() const ;
    SQUAD_METHOD float3* v2() const ;
    SQUAD_METHOD float3* v3() const ;



    // hmm actually *set_flags* doing all at once makes little sense,
    // as idx does not need to be reset and only determine the flag later

    SQUAD_METHOD void set_flags(unsigned  boundary, unsigned  identity, unsigned  idx, unsigned  flag, float  orient );
    SQUAD_METHOD void set_idx( unsigned  idx);
    SQUAD_METHOD void set_orient( float orient );
    SQUAD_METHOD void set_prd( unsigned  boundary, unsigned  identity, float  orient );
    SQUAD_METHOD void set_flag(unsigned  flag);

    SQUAD_METHOD void get_flags(unsigned& boundary, unsigned& identity, unsigned& idx, unsigned& flag, float& orient ) const ;
    SQUAD_METHOD void get_idx( unsigned& idx);
    SQUAD_METHOD void get_orient( float& orient );
    SQUAD_METHOD void get_prd( unsigned& boundary, unsigned& identity, float&  orient );
    SQUAD_METHOD void get_flag(unsigned& flag) const ;
    SQUAD_METHOD unsigned flagmask() const ;

    SQUAD_METHOD void set_wavelength( float wl );
    SQUAD_METHOD float wavelength() const ;
    SQUAD_METHOD unsigned simtrace_globalPrimIdx() const ;

#if defined(__CUDACC__) || defined(__CUDABE__)
#else
    std::string desc() const ;
    std::string desc_tex_meta() const ;
    static NP* zeros(size_t num);
    static NP* select_prim( const NP* simtrace, unsigned globalPrimIdx );

    static quad4 make_ephoton();
    static bool is_simtrace_hit(const quad4& p);
    static size_t simtrace_aabb(float* aabb, const quad4* rays, size_t num_rays);


    void ephoton() ;
    void normalize_mom_pol();
    void transverse_mom_pol();
    float* get_v(int i) const ;
    void set_v(int i, const double* src, int n);  // narrowing
    void zero_v(int i, int n);
    void load(const std::array<double,16>& a );   // narrowing
    void load(const double* src, int n);          // narrowing

    static float maxdiff(const quad4& a, const quad4& b,                 int* ii=nullptr, int* jj=nullptr );
    static float maxdiff(const quad4& a, const quad4& b, const quad4& c, int* ii=nullptr, int* jj=nullptr, int* kk=nullptr );

#endif
};


SQUAD_METHOD void quad4::zero()
{
    q0.u.x = 0 ; q0.u.y = 0 ; q0.u.z = 0 ; q0.u.w = 0 ;
    q1.u.x = 0 ; q1.u.y = 0 ; q1.u.z = 0 ; q1.u.w = 0 ;
    q2.u.x = 0 ; q2.u.y = 0 ; q2.u.z = 0 ; q2.u.w = 0 ;
    q3.u.x = 0 ; q3.u.y = 0 ; q3.u.z = 0 ; q3.u.w = 0 ;
}

SQUAD_METHOD float*       quad4::data() {         return &q0.f.x ;  }
SQUAD_METHOD const float* quad4::cdata() const  { return &q0.f.x ;  }

SQUAD_METHOD float3*      quad4::v0() const { return (float3*)&q0.f.x ; }
SQUAD_METHOD float3*      quad4::v1() const { return (float3*)&q1.f.x ; }
SQUAD_METHOD float3*      quad4::v2() const { return (float3*)&q2.f.x ; }
SQUAD_METHOD float3*      quad4::v3() const { return (float3*)&q3.f.x ; }





// q3.u.z : orient_idx

SQUAD_METHOD void quad4::set_idx( unsigned  idx)
{
    q3.u.z = ( q3.u.z & 0x80000000u ) | ( 0x7fffffffu & idx ) ;   // retain bit 31 asis
}
SQUAD_METHOD void quad4::get_idx( unsigned& idx)
{
    idx =  q3.u.z & 0x7fffffffu  ;
}
SQUAD_METHOD void quad4::set_orient( float orient )  // not typically used as set_prd more convenient, but useful for debug
{
    q3.u.z =  ( q3.u.z & 0x7fffffffu ) | (( orient < 0.f ? 0x1 : 0x0 ) << 31 ) ;
}
SQUAD_METHOD void quad4::get_orient( float& orient )
{
    orient = ( q3.u.z & 0x80000000u ) ? -1.f : 1.f ;
}

SQUAD_METHOD void quad4::set_prd( unsigned  boundary, unsigned  identity, float  orient )
{
    q3.u.x = ( q3.u.x & 0x0000ffffu ) | (( boundary & 0xffffu ) << 16 ) ;  // clear boundary bits then set them
    q3.u.y = identity ;
    q3.u.z = ( q3.u.z & 0x7fffffffu ) | (( orient < 0.f ? 0x1 : 0x0 ) << 31 ) ;

    // HMM: can identity spare a bit for orient : as that would be cleaner ?
}
SQUAD_METHOD void quad4::get_prd( unsigned& boundary, unsigned& identity, float& orient )
{
    boundary = q3.u.x >> 16 ;
    identity = q3.u.y ;
    orient = ( q3.u.z & 0x80000000u ) ? -1.f : 1.f ;
}

SQUAD_METHOD void quad4::set_flag( unsigned flag )
{
    q3.u.x = ( q3.u.x & 0xffff0000u ) | ( flag & 0xffffu ) ;   // clear flag bits then set them
    q3.u.w |= flag ;    // bitwise-OR into flagmask
}
SQUAD_METHOD void quad4::get_flag( unsigned& flag ) const
{
    flag = q3.u.x & 0xffff ;
}

SQUAD_METHOD unsigned quad4::flagmask() const
{
    return q3.u.w ;
}



SQUAD_METHOD void quad4::set_wavelength( float wl ){ q2.f.w = wl ; }
SQUAD_METHOD float quad4::wavelength() const { return q2.f.w ; }


SQUAD_METHOD void quad4::set_flags(unsigned boundary, unsigned identity, unsigned idx, unsigned flag, float orient )
{
    q3.u.x = ((boundary & 0xffffu ) << 16) | (flag & 0xffffu ) ;    // hmm boundary only needs 8bits 0xff really
    q3.u.y = identity ;      // identity needs 32bit as already bit packed primIdx and instanceIdx
    q3.u.z = ( orient < 0.f ? 0x80000000u : 0u ) | ( idx & 0x7fffffffu ) ;   // ~30bit gets up to a billion, ~2 bits spare
    q3.u.w |= flag ;         // OpticksPhoton.h flags up to  0x1 << 15 : bitwise combination needs 16 bits,  16 bits spare
    // hmm: could swap the general purpose identity for sensor index when this is a hit ?
}

SQUAD_METHOD void quad4::get_flags(unsigned& boundary, unsigned& identity, unsigned& idx, unsigned& flag, float& orient ) const
{
    boundary = q3.u.x >> 16 ;
    flag = q3.u.x & 0xffffu ;
    identity = q3.u.y ;
    idx = ( q3.u.z & 0x7fffffffu ) ;
    orient = ( q3.u.z & 0x80000000u ) ? -1.f : 1.f ;
}


/**
quad4::simtrace_globalPrimIdx
------------------------------

NB simtrace layout is different from standard, see sevent::add_simtrace

**/

SQUAD_METHOD unsigned quad4::simtrace_globalPrimIdx() const
{
    return q2.u.w >> 16 ;
}

















struct quad4_selector
{
    unsigned hitmask ;
    quad4_selector(unsigned hitmask_) : hitmask(hitmask_) {};
    SQUAD_METHOD bool operator() (const quad4& p) const { return ( p.flagmask() & hitmask ) == hitmask  ; }   // require all bits of the mask to be set
};

template <typename T>
struct qselector
{
    unsigned hitmask ;
    qselector(unsigned hitmask_) : hitmask(hitmask_) {};
    SQUAD_METHOD bool operator() (const T& p) const { return ( p.flagmask() & hitmask ) == hitmask  ; }   // require all bits of the mask to be set
};






/**
Full example of numpy reporting of photon and record flags and boundaries in QUDARap/tests/mock_propagate.py::

    from opticks.ana.hismask import HisMask
    hm = HisMask()

    boundary_ = lambda p:p.view(np.uint32)[3,0] >> 16
    flag_     = lambda p:p.view(np.uint32)[3,0] & 0xffff
    identity_ = lambda p:p.view(np.uint32)[3,1]
    idx_      = lambda p:p.view(np.uint32)[3,2] & 0x7fffffff
    orient_   = lambda p:p.view(np.uint32)[3,2] >> 31
    flagmask_ = lambda p:p.view(np.uint32)[3,3]
    flagdesc_ = lambda p:" %4d %10s id:%6d ori:%d idx:%6d %10s " % ( boundary_(p), hm.label(flag_(p)), identity_(p), orient_(p), idx_(p), hm.label( flagmask_(p) ))

    from opticks.CSG.CSGFoundry import CSGFoundry
    cf = CSGFoundry.Load()
    bflagdesc_ = lambda p:"%s : %s " % ( flagdesc_(p), cf.bndnamedict[boundary_(p)] )

**/


struct quad6
{
    quad q0 ;
    quad q1 ;
    quad q2 ;
    quad q3 ;
    quad q4 ;
    quad q5 ;


#if defined(__CUDACC__) || defined(__CUDABE__)
#else
    SQUAD_METHOD void zero();
    SQUAD_METHOD const float* cdata() const ;
    SQUAD_METHOD std::string desc() const ;

    SQUAD_METHOD unsigned gentype() const {   return q0.u.x ; }
    SQUAD_METHOD unsigned trackid() const {   return q0.u.y ; }
    SQUAD_METHOD unsigned matline() const {   return q0.u.z ; }
    SQUAD_METHOD unsigned numphoton() const { return q0.u.w ; }

    SQUAD_METHOD void set_gentype(  unsigned gt) { q0.u.x = gt ; }
    SQUAD_METHOD void set_trackid(  unsigned tk) { q0.u.y = tk ; }
    SQUAD_METHOD void set_matline(  unsigned ml) { q0.u.z = ml ; }
    SQUAD_METHOD void set_numphoton(unsigned np) { q0.u.w = np ; }

    template<typename T>
    SQUAD_METHOD void read_transform( const T* v16, bool skip_col3 );

#endif

};



struct quad8
{
    quad q0 ;
    quad q1 ;
    quad q2 ;
    quad q3 ;
    quad q4 ;
    quad q5 ;
    quad q6 ;
    quad q7 ;
};




#if defined(__CUDACC__) || defined(__CUDABE__)
#else

inline void quad6::zero()
{
    q0.u.x = 0 ; q0.u.y = 0 ; q0.u.z = 0 ; q0.u.w = 0 ;
    q1.u.x = 0 ; q1.u.y = 0 ; q1.u.z = 0 ; q1.u.w = 0 ;
    q2.u.x = 0 ; q2.u.y = 0 ; q2.u.z = 0 ; q2.u.w = 0 ;
    q3.u.x = 0 ; q3.u.y = 0 ; q3.u.z = 0 ; q3.u.w = 0 ;
    q4.u.x = 0 ; q4.u.y = 0 ; q4.u.z = 0 ; q4.u.w = 0 ;
    q5.u.x = 0 ; q5.u.y = 0 ; q5.u.z = 0 ; q5.u.w = 0 ;
}

inline const float* quad6::cdata() const { return &q0.f.x ; }


inline std::string quad6::desc() const
{
    std::stringstream ss ;
    ss
        << " q0.i " << q0.i << std::endl
        << " q1.f " << q1.f << std::endl
        << " q2.f " << q2.f << std::endl
        << " q3.f " << q3.f << std::endl
        << " q4.f " << q4.f << std::endl
        << " q5.f " << q5.f << std::endl
        ;
    std::string str = ss.str();
    return str ;
}


template<typename T>
inline void quad6::read_transform( const T* v, bool skip_col3  )
{
    T zero(0);
    T one(1);

    T xx =  v[0] ; T xy =  v[1] ; T xz =  v[2] ; T xw = skip_col3 ? zero :  v[3] ;
    T yx =  v[4] ; T yy =  v[5] ; T yz =  v[6] ; T yw = skip_col3 ? zero :  v[7] ;
    T zx =  v[8] ; T zy =  v[9] ; T zz = v[10] ; T zw = skip_col3 ? zero : v[11] ;
    T wx = v[12] ; T wy = v[13] ; T wz = v[14] ; T ww = skip_col3 ?  one : v[15] ;

    q2.f.x = xx ; q2.f.y = xy ; q2.f.z = xz ; q2.f.w = xw ;
    q3.f.x = yx ; q3.f.y = yy ; q3.f.z = yz ; q3.f.w = yw ;
    q4.f.x = zx ; q4.f.y = zy ; q4.f.z = zz ; q4.f.w = zw ;
    q5.f.x = wx ; q5.f.y = wy ; q5.f.z = wz ; q5.f.w = ww ;
}


#endif



#if defined(__CUDACC__) || defined(__CUDABE__)
#else


inline std::ostream& operator<<(std::ostream& os, const quad& q)
{
    os
       << "f " << q.f
       << "i " << q.i
       << "u " << q.u
       ;
    return os;
}




inline std::ostream& operator<<(std::ostream& os, const quad4& v)
{
    os
       << v.q0.f
       << v.q1.f
       << v.q2.f
       << v.q3.f
       ;
    return os;
}




inline std::ostream& operator<<(std::ostream& os, const quad6& v)
{
    os
       << v.q0.f
       << v.q1.f
       << v.q2.f
       << v.q3.f
       << v.q4.f
       << v.q5.f
       ;
    return os;
}


/**
qvals
------

qvals extracts a sequence of floats from an environment string without
specifying a delimiter between the floats instead simply the numerical
digits and + - . are used to find the floats.

**/

inline void qvals( std::vector<float>& vals, const char* key, const char* fallback, int num_expect )
{
    char* val = getenv(key);
    char* p = const_cast<char*>( ( val && strlen(val) > 0)  ? val : fallback );
    while (*p)
    {
        if( (*p >= '0' && *p <= '9') || *p == '+' || *p == '-' || *p == '.') vals.push_back(strtof(p, &p)) ;
        else p++ ;
    }
    if( num_expect > 0 ) assert( vals.size() == unsigned(num_expect) );
}

inline void qvals( std::vector<long>& vals, const char* key, const char* fallback, int num_expect )
{
    char* val = getenv(key);
    char* p = const_cast<char*>( ( val && strlen(val) > 0) ? val : fallback );
    while (*p)
    {
        if( (*p >= '0' && *p <= '9') || *p == '+' || *p == '-' ) vals.push_back(strtol(p, &p, 10)) ;
        else p++ ;
    }
    if( num_expect > 0 ) assert( vals.size() == unsigned(num_expect) );
}


inline void qvals( float& v,   const char* key, const char* fallback )
{
    std::vector<float> vals ;
    qvals( vals, key, fallback, 1 );
    v = vals[0] ;
}

inline float qenvfloat( const char* key, const char* fallback )
{
    float v ;
    qvals(v, key, fallback);
    return v ;
}

inline const char* qenv(const char* key, const char* fallback )
{
    char* val = getenv(key);
    char* p = const_cast<char*>( val ? val : fallback );
    return p ;
}

inline int qenvint( const char* key, const char* fallback )
{
    const char* p = qenv(key, fallback);
    return std::atoi(p);
}

inline void qvals( float2& v,  const char* key, const char* fallback )
{
    std::vector<float> vals ;
    qvals( vals, key, fallback, 2 );
    v.x = vals[0] ;
    v.y = vals[1] ;
}
inline void qvals( float3& v,  const char* key, const char* fallback )
{
    std::vector<float> vals ;
    qvals( vals, key, fallback, 3 );
    v.x = vals[0] ;
    v.y = vals[1] ;
    v.z = vals[2] ;
}

inline void qvals( float3& v0,  float3& v1, const char* key, const char* fallback )
{
    std::vector<float> vals ;
    qvals( vals, key, fallback, 6 );

    v0.x = vals[0] ;
    v0.y = vals[1] ;
    v0.z = vals[2] ;

    v1.x = vals[3] ;
    v1.y = vals[4] ;
    v1.z = vals[5] ;
}

inline void qvals( float4& v0,  float4& v1, const char* key, const char* fallback )
{
    std::vector<float> vals ;
    qvals( vals, key, fallback, 8 );

    v0.x = vals[0] ;
    v0.y = vals[1] ;
    v0.z = vals[2] ;
    v0.w = vals[3] ;

    v1.x = vals[4] ;
    v1.y = vals[5] ;
    v1.z = vals[6] ;
    v1.w = vals[7] ;
}

inline void qvals( std::vector<float4>& v, const char* key, const char* fallback, bool normalize_ )
{
    std::vector<float> vals ;
    qvals( vals, key, fallback, -1 );

    unsigned num_values = vals.size() ;
    assert( num_values % 4 == 0 );

    unsigned num_v = num_values/4 ;
    v.resize( num_v );

    for(unsigned i=0 ; i < num_v ; i++)
    {
        float4 vec = make_float4( vals[i*4+0], vals[i*4+1], vals[i*4+2], vals[i*4+3] );
        float3* v3 = (float3*)&vec.x ;
        if(normalize_) *v3 = normalize(*v3);

        v[i].x = vec.x ;
        v[i].y = vec.y ;
        v[i].z = vec.z ;
        v[i].w = vec.w ;
    }
}

inline void qvals( std::vector<float3>& v, const char* key, const char* fallback, bool normalize_ )
{
    std::vector<float> vals ;
    qvals( vals, key, fallback, -1 );

    unsigned num_values = vals.size() ;
    assert( num_values % 3 == 0 );

    unsigned num_v = num_values/3 ;
    v.resize( num_v );

    for(unsigned i=0 ; i < num_v ; i++)
    {
        float3 vec = make_float3( vals[i*3+0], vals[i*3+1], vals[i*3+2]) ;
        if(normalize_) vec = normalize(vec);

        v[i].x = vec.x ;
        v[i].y = vec.y ;
        v[i].z = vec.z ;
    }
}


inline void qvals( float4& v,  const char* key, const char* fallback )
{
    std::vector<float> vals ;
    qvals( vals, key, fallback, 4 );
    v.x = vals[0] ;
    v.y = vals[1] ;
    v.z = vals[2] ;
    v.w = vals[3] ;
}

inline int qvals4( float& x, float& y, float& z, float& w,  const char* key, const char* fallback )
{
    std::vector<float> vals ;
    qvals( vals, key, fallback, 4 );

    x = vals[0] ;
    y = vals[1] ;
    z = vals[2] ;
    w = vals[3] ;

    return 0 ;
}

inline int qvals3( float& x, float& y, float& z, const char* key, const char* fallback )
{
    std::vector<float> vals ;
    qvals( vals, key, fallback, 3 );

    x = vals[0] ;
    y = vals[1] ;
    z = vals[2] ;

    return 0 ;
}



inline void qvals( int& v,   const char* key, const char* fallback )
{
    std::vector<long> vals ;
    qvals( vals, key, fallback, 1 );
    v = vals[0] ;
}
inline void qvals( int2& v,  const char* key, const char* fallback )
{
    std::vector<long> vals ;
    qvals( vals, key, fallback, 2 );
    v.x = vals[0] ;
    v.y = vals[1] ;
}
inline void qvals( int3& v,  const char* key, const char* fallback )
{
    std::vector<long> vals ;
    qvals( vals, key, fallback, 3 );
    v.x = vals[0] ;
    v.y = vals[1] ;
    v.z = vals[2] ;
}
inline void qvals( int4& v,  const char* key, const char* fallback )
{
    std::vector<long> vals ;
    qvals( vals, key, fallback, 4 );
    v.x = vals[0] ;
    v.y = vals[1] ;
    v.z = vals[2] ;
    v.w = vals[3] ;
}


inline void qvals( uint3& v,  const char* key, const char* fallback, int num_expect )
{
    std::vector<long> vals ;
    qvals( vals, key, fallback, num_expect );
    v.x = vals.size() > 0 ? vals[0] : -1 ;
    v.y = vals.size() > 1 ? vals[1] : -1 ;
    v.z = vals.size() > 2 ? vals[2] : -1 ;
}

inline void qvals( uint4& v,  const char* key, const char* fallback, int num_expect )
{
    std::vector<long> vals ;
    qvals( vals, key, fallback, num_expect );
    v.x = vals.size() > 0 ? vals[0] : -1 ;
    v.y = vals.size() > 1 ? vals[1] : -1 ;
    v.z = vals.size() > 2 ? vals[2] : -1 ;
    v.w = vals.size() > 3 ? vals[3] : -1 ;
}




inline std::string quad4::desc() const
{
    std::stringstream ss ;
    ss
        << " post " << q0.f << std::endl
        << " momw " << q1.f << std::endl
        << " polw " << q2.f << std::endl
        << " flag " << q3.i << std::endl
        ;
    std::string str = ss.str();
    return str ;
}


inline std::string quad4::desc_tex_meta() const
{
    std::stringstream ss ;
    ss
        << "quad4::desc_tex_meta\n"
        << " q0.i " << q0.i << "\n"
        << " q1.f " << q1.f << "\n"
        << " q2.f " << q2.f << "\n"
        << " q3.f " << q3.f << "\n"
        ;
    std::string str = ss.str();
    return str ;
}











inline NP* quad4::zeros(size_t num) // static
{
    NP* qq = NP::Make<float>(num, 4, 4 );
    return qq ;
}

/**
quad4::select_prim
-------------------

Select subset of the input simtrace array

**/

inline NP* quad4::select_prim( const NP* _simtrace, unsigned q_globalPrimIdx ) // static
{
    quad4* simtrace = (quad4*)(_simtrace->bytes()) ;
    size_t num_simtrace = _simtrace->shape[0] ;

    size_t count0 = 0 ;
    for(size_t i=0 ; i < num_simtrace ; i++) if( simtrace[i].simtrace_globalPrimIdx() == q_globalPrimIdx ) count0 += 1 ;

    NP* _qq = zeros(count0);
    quad4* qq = (quad4*)(_qq->bytes());

    size_t count1 = 0 ;
    for(size_t i=0 ; i < num_simtrace ; i++)
    {
        const quad4& q = simtrace[i];
        if( q.simtrace_globalPrimIdx() != q_globalPrimIdx ) continue ;
        qq[count1] = q ;
        count1 += 1 ;
    }
    assert( count0 == count1 );
    return _qq ;
}







/**
quad4::ephoton
---------------

*ephoton* is used from qudarap/tests/QSimTest generate tests as the initial photon,
which gets persisted to p0.npy
The script qudarap/tests/ephoton.sh sets the envvars defining the photon
depending on the TEST envvar.

**/

inline void quad4::ephoton()
{
    qvals( q0.f ,      "EPHOTON_POST" , "0,0,0,0" );                      // position, time
    qvals( q1.f, q2.f, "EPHOTON_MOMW_POLW", "1,0,0,1,0,1,0,500" );  // direction, weight,  polarization, wavelength
    qvals( q3.i ,      "EPHOTON_FLAG", "0,0,0,0" );
    normalize_mom_pol();
    transverse_mom_pol();
}

inline void quad4::normalize_mom_pol()
{
    float3* mom = (float3*)&q1.f.x ;
    float3* pol = (float3*)&q2.f.x ;

    *mom = normalize(*mom);
    *pol = normalize(*pol);
}

inline void quad4::transverse_mom_pol()
{
    float3* mom = (float3*)&q1.f.x ;
    float3* pol = (float3*)&q2.f.x ;
    float mom_pol = fabsf( dot(*mom, *pol)) ;
    float eps = 1e-5 ;
    bool is_transverse = mom_pol < eps ;

    if(!is_transverse )
    {
        std::cout
             << " quad4::transverse_mom_pol "
             << " FAIL "
             << " mom " << *mom
             << " pol " << *pol
             << " mom_pol " << mom_pol
             << " eps " << eps
             << " is_transverse " << is_transverse
             << std::endl
             ;
    }
    assert(is_transverse);
}


inline float* quad4::get_v(int i) const
{
    float* v = nullptr ;
    switch(i)
    {
       case 0: v = (float*)&q0.f.x ; break ;
       case 1: v = (float*)&q1.f.x ; break ;
       case 2: v = (float*)&q2.f.x ; break ;
       case 3: v = (float*)&q3.f.x ; break ;
    }
    return v ;
}

inline void quad4::set_v(int i, const double* src, int n) // narrowing
{
    if(src == nullptr) return ;
    assert( n > -1 && n <= 4 );
    assert( i > -1 && i < 4 );
    float* v = get_v(i);
    if(v == nullptr) return ;
    for(int j=0 ; j < n ; j++)  v[j] = float(src[j]) ;
}

inline void quad4::zero_v(int i, int n)
{
    assert( n > -1 && n <= 4 );
    assert( i > -1 && i < 4 );
    float* v = get_v(i);
    for(int j=0 ; j < n ; j++)  v[j] = 0.f ;
}


inline void quad4::load(const std::array<double,16>& a )
{
    for(int i=0 ; i < 4 ; i++) set_v(i, &a[4*i], 4) ;
}
inline void quad4::load(const double* src, int n )
{
    if(src == nullptr) return ;
    for(int s=0 ; s < 16 ; s++)
    {
        int i = s/4 ;
        int j = s%4 ;
        float* v = get_v(i) ;
        *(v+j) = s < n ? float(src[s]) : 0. ;
    }
}


inline float quad4::maxdiff(const quad4& a, const quad4& b, int* ii, int* jj) // static
{
    std::array<float, 16> ijd;
    constexpr int ni = 4;
    constexpr int nj = 4;

    for (int i = 0; i < ni; ++i)
    {
        const float* ai = a.get_v(i);
        const float* bi = b.get_v(i);
        for (int j = 0; j < nj; ++j)
        {
            const std::size_t idx = static_cast<std::size_t>(i * nj + j);
            ijd[idx] = std::abs(ai[j] - bi[j]);
        }
    }

    const auto max_it = std::max_element(ijd.begin(), ijd.end());
    const std::size_t max_idx = static_cast<std::size_t>(std::distance(ijd.begin(), max_it));

    if (ii != nullptr) *ii = static_cast<int>(max_idx) / nj;
    if (jj != nullptr) *jj = static_cast<int>(max_idx) % nj;

    return *max_it;
}


inline float quad4::maxdiff(const quad4& a, const quad4& b, const quad4& c, int* ii, int* jj, int* kk) // static
{
    constexpr int ni = 4;
    constexpr int nj = 4;
    constexpr int nk = 3;
    std::array<float, ni * nj * nk> ijkd;

    for (int i = 0; i < ni; ++i)
    {
        const float* ai = a.get_v(i);
        const float* bi = b.get_v(i);
        const float* ci = c.get_v(i);
        for (int j = 0; j < nj; ++j)
        {
            const std::size_t base = static_cast<std::size_t>((i * nj + j) * nk);
            ijkd[base + 0] = std::abs(ai[j] - bi[j]); // k = 0: (a, b)
            ijkd[base + 1] = std::abs(ai[j] - ci[j]); // k = 1: (a, c)
            ijkd[base + 2] = std::abs(bi[j] - ci[j]); // k = 2: (b, c)
        }
    }

    const auto max_it = std::max_element(ijkd.begin(), ijkd.end());
    const int max_idx = static_cast<int>(std::distance(ijkd.begin(), max_it));

    if (kk != nullptr) *kk = max_idx % nk;
    if (jj != nullptr) *jj = (max_idx / nk) % nj;
    if (ii != nullptr) *ii = max_idx / (nj * nk);

    return *max_it;
}


inline quad4 quad4::make_ephoton()  // static
{
    quad4 q ;
    q.ephoton();
    return q ;
}

inline bool quad4::is_simtrace_hit(const quad4& p)  // static
{
    return p.q0.f.w > p.q1.f.w; // t > t_min
}

/**
quad4::simtrace_aabb
---------------------

Used by CSGFoundryIntersectPrim::collect_AABB

**/

inline size_t quad4::simtrace_aabb(float* aabb, const quad4* rays, size_t num_rays) // static
{
    float min_x =  FLT_MAX, min_y =  FLT_MAX, min_z =  FLT_MAX;
    float max_x = -FLT_MAX, max_y = -FLT_MAX, max_z = -FLT_MAX;
    size_t num_hit = 0 ;
    for (size_t i = 0; i < num_rays; ++i)
    {
        const quad4& p = rays[i];
        if (!is_simtrace_hit(p)) continue;

        const float3* ipos = p.v1();
        if (!ipos) continue;

        min_x = std::min(min_x, ipos->x);
        min_y = std::min(min_y, ipos->y);
        min_z = std::min(min_z, ipos->z);

        max_x = std::max(max_x, ipos->x);
        max_y = std::max(max_y, ipos->y);
        max_z = std::max(max_z, ipos->z);
        num_hit += 1 ;
    }
    bool any_hit = num_hit > 0 ;
    aabb[0] = any_hit ? min_x : 0.f ;
    aabb[1] = any_hit ? min_y : 0.f ;
    aabb[2] = any_hit ? min_z : 0.f ;
    aabb[3] = any_hit ? max_x : 0.f ;
    aabb[4] = any_hit ? max_y : 0.f ;
    aabb[5] = any_hit ? max_z : 0.f ;
    return num_hit ;
}



inline void quad2::eprd()
{
   qvals( q0.f, "EPRD_NRMT", "-1,0,0,100" );
   qvals( q1.i, "EPRD_FLAG", "101,0,0,10" );
   float3* nrm = normal();
   *nrm = normalize( *nrm );
}

inline quad2 quad2::make_eprd()  // static
{
    quad2 prd ;
    prd.eprd();
    return prd ;
}


inline std::string quad2::desc() const
{
    std::stringstream ss ;
    ss
        << " nrmt " << q0.f
        << " lpct " << q1.f.x
        << " flag ("
        << std::setw(5) << q1.i.y << " "
        << std::setw(5) << q1.i.z << " "
        << std::setw(5) << q1.i.w << " "
        << ")"
        ;
    std::string s = ss.str();
    return s ;
}





#endif




