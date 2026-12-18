#pragma once
/**
CSGFoundryIntersectPrim.h : Aiming to use for automated bbox tightening
=========================================================================

This currently encapsulates four types of CPU intersect:

1. OLD analytic CSG (CBT)
2. CBT analytic using CSGNode_traits
3. RPN analytic using srpn_traits
4. slow CPU triangulated intersect, looping over triangles

The scan method collects an aabb array that contains three
axis-aligned-bounding-boxes (AABB) for every globalPrimIdx.

Labels and descriptions of the three calculations of AABB are:

ana_CSGPrim
   theoretical analytic bbox obtained by combination of the bbox
   of tree nodes. As doing this calculation in a general way is difficult
   the resulting bbox for some types of shape such as ones with subtractions
   is very conservative (aka crazy too large).

tri_SMesh
   numerical axis aligned range of the Geant4 triangulated vertices of the
   corresponding SMesh. For instanced(global) shapes the coordinates of vertices
   are in the corresponding instance(global) frame.  The correctness of this
   bbox depends on the granularity of triangulation - it should however
   be much tighter than ana_CSGPrim

num_AxialRT
    numerical axis aligned range of the axial ray trace intersects incident
    onto the shape - this should be the best and tightest AABB. However
    it uses the loose ana_CSGPrim bbox as an input to control where to
    start and direct the rays - so the aabb may be inaccurate if too
    few rays land on the shape.  Comparison with tri_SMesh should enable
    such error conditions to be detected.


Note that scan iterates over all CSGPrim including ones from the final
intent:'T' triangulated compound CSGSolid. As the ana_CSGPrim shape
and bbox for these shapes will often be incorrect due to the shape
including constituents that are not supported by the implemented
analytic CSG (eg including torus or phicuts) the first ana_CSGPrim
intersect uses in that case a very slow CPU triangle intersect.

**/


#include "ssys.h"
#include "CSGFoundry.h"
#include "s_RPN.h"
#include "sbbox_axis_rays.h"
#include "SCSGMode.h"
#include "SScene.h"

#include "csg_intersect_leaf_alt.h"
#include "csg_intersect_node_alt.h"
#include "csg_intersect_tree_alt.h"

#include "csg_intersect_leaf.h"
#include "csg_intersect_node.h"
#include "csg_intersect_tree.h"

#include "stri.h"



struct CSGFoundryIntersectPrim
{
    static constexpr const char* CSGFoundryIntersectPrim__GPI = "CSGFoundryIntersectPrim__GPI" ;
    static constexpr const char* CSGFoundryIntersectPrim__NUM = "CSGFoundryIntersectPrim__NUM" ;
    static constexpr const char* CSGFoundryIntersectPrim__TRI = "CSGFoundryIntersectPrim__TRI" ;

    bool     under_ctest ;
    int              GPI ;  // set GPI to a value > -1 to just look at that single CSGPrim
    int              NUM ;  // set NUM to a value > 0 to override default number of rays
    int              TRI ;  // set TRI to 0(1) to disable(enable) the slow triangle intersection
    size_t num_rays_default ;


    NP*            _aabb ;
    float*          aabb ;
    int               ni ;
    int               nj ;
    int               nk ;

    NP*            _meta ;
    int*            meta ;


    const CSGFoundry* fd ;
    const SScene*     sc ;
    int   csg ;
    const float4* plan0 ;
    const qat4*   itra0 ;
    const sparm*  parm0 ;


    int               globalPrimIdx ;  // setting globalPrimIdx changes the below
    const CSGPrim*    prim ;

    const CSGSolid*   solid ;
    int               ridx ;
    int               primOffset ;
    int               numPrim ;
    int               localPrimIdx ; // local to the solid
    const SMeshGroup* mg ;
    const SMesh*      ms ;

    const char*     sol ;
    char            intent ;
    int             lvid ;
    const char*     lvn ;
    const float*    bb ;
    int             nodeOffset ;
    int             numNode ;

    const CSGNode* first ;
    const CSGNode* last ;
    const srpn*    first_rpn ;
    const srpn*    last_rpn ;

    sbbox_axis_rays* axial ;
    size_t         num_rays ;
    size_t         num_isect ;


    CSGFoundryIntersectPrim(const CSGFoundry* fd);

    void         setPrim(int globalPrimIdx );
    std::string getPrimLabel() const ;
    std::string descPrim() const ;
    void        savePrim(const char* base);

    size_t  intersect_axial(size_t num_rays=1'000'000);
    size_t  intersect( quad4* rays, size_t num_rays );
    bool    intersect( quad4& p );
    bool    intersect_csg( quad4& p );
    bool    intersect_tri( quad4& p );

    void collect_AABB();
    void collect_meta();
    void raytrace();

    int scan();

};


inline CSGFoundryIntersectPrim::CSGFoundryIntersectPrim(const CSGFoundry* fd_)
    :
    under_ctest(ssys::is_under_ctest()),
    GPI(ssys::getenvint(CSGFoundryIntersectPrim__GPI, -1)),
    NUM(ssys::getenvint(CSGFoundryIntersectPrim__NUM, 0)),
    TRI(ssys::getenvint(CSGFoundryIntersectPrim__TRI, under_ctest ? 0 : 1)),
    num_rays_default(GPI == -1 ? ( under_ctest ? 1'000 : 10'000 ) : 1'000'000),
    _aabb(nullptr),
    aabb( nullptr),
    ni(0),
    nj(3),
    nk(6),
    _meta(nullptr),
    meta(nullptr),
    fd(fd_),
    sc(fd->getScene()),
    csg(fd->getCSGMode()),
    plan0( fd->rpn ? fd->rpn->plan.data() : fd->plan.data() ),
    itra0( fd->rpn ? fd->rpn->itra.data() : fd->itra.data() ),
    parm0( fd->rpn ? fd->rpn->parm.data() : nullptr ),
    globalPrimIdx(-1),
    prim( nullptr ),
    solid(nullptr),
    ridx(-1),
    primOffset(-1),
    numPrim(-1),
    localPrimIdx(-1),
    mg(nullptr),
    ms(nullptr),
    sol(nullptr),
    intent('?'),
    lvid(-1),
    lvn(nullptr),
    bb( nullptr ),
    nodeOffset(-1),
    numNode(-1),
    first( nullptr ),
    last( nullptr ),
    first_rpn( nullptr ),
    last_rpn( nullptr ),
    axial( nullptr )
{
}



inline void CSGFoundryIntersectPrim::setPrim( int globalPrimIdx_ )
{
    globalPrimIdx = globalPrimIdx_ ;

    prim = fd->getPrim(globalPrimIdx) ;
    solid = fd->findSolidWithPrim(prim);
    ridx = solid->get_ridx();
    primOffset = solid->primOffset ;
    numPrim = solid->numPrim ;
    localPrimIdx = globalPrimIdx - primOffset ;

    mg   = sc->getMeshGroup(ridx);
    const std::vector<const SMesh*>& subs = mg->subs ;
    ms = subs[localPrimIdx];

    sol = solid->getLabel();
    intent = solid->getIntent();

    lvid = prim->meshIdx();
    assert( ms->lvid == lvid );


    lvn = fd->getLVName(lvid);
    bb = prim->AABB();

    nodeOffset = prim->nodeOffset() ;
    numNode = prim->numNode() ;

    first = fd->getNode(nodeOffset) ;
    last  = nullptr ;

    if(fd->rpn)
    {
        first_rpn = fd->rpn->node.data() + nodeOffset ;
        last_rpn  = first_rpn + numNode - 1 ;
    }
}



inline std::string CSGFoundryIntersectPrim::getPrimLabel() const
{
    assert(globalPrimIdx > -1);
    std::stringstream ss ;
    ss << globalPrimIdx ;
    std::string str = ss.str() ;
    return str ;
}

inline std::string CSGFoundryIntersectPrim::descPrim() const
{
    std::stringstream ss ;
    if( globalPrimIdx < 0 )
    {
        ss << "setPrim not called" ;
    }
    else
    {
        ss
           << " sol " << std::setw(4) << ( sol ? sol : "-" )
           << " globalPrimIdx " << std::setw(5) << globalPrimIdx
           << " lvid " << std::setw(3) << lvid
           << " numNode " << std::setw(3) << numNode
           << " nodeOffset " << std::setw(6) << nodeOffset
           << " lvn [" << ( lvn ? lvn : "-" ) << "]"
           ;
    }

    std::string str = ss.str() ;
    return str ;
}

inline void CSGFoundryIntersectPrim::savePrim(const char* base)
{
    if(!axial) return ;

    std::string label = getPrimLabel();
    NPFold* fold = axial->serialize();

    fold->set_meta<std::string>("sol", sol);
    fold->set_meta<int>("lvid", lvid);
    fold->set_meta<std::string>("lvn", lvn);

    fold->set_meta<int>("ridx", ridx);
    fold->set_meta<int>("primOffset", primOffset);
    fold->set_meta<int>("numPrim", numPrim);
    fold->set_meta<int>("globalPrimIdx", globalPrimIdx);
    fold->set_meta<int>("localPrimIdx", localPrimIdx);

    fold->set_meta<int>("nodeOffset", nodeOffset);
    fold->set_meta<int>("numNode", numNode);

    fold->add_subfold("ms", ms->serialize() );

    fold->save(base, label.c_str());
}



inline size_t CSGFoundryIntersectPrim::intersect( quad4* rays, size_t num_rays )
{
    assert( globalPrimIdx > -1 );
    size_t count = 0;
    for(size_t i = 0 ; i < num_rays ; i++) if(intersect(rays[i])) count += 1 ;
    return count ;
}

inline bool CSGFoundryIntersectPrim::intersect( quad4& p )
{
    return intent == 'T' ? intersect_tri(p) : intersect_csg(p) ;
}

inline bool CSGFoundryIntersectPrim::intersect_csg( quad4& p )
{
    float4& isect         = p.q0.f ;
    float3* ipos          = p.v1() ;  float t_min = p.q1.f.w ;
    float3* ray_origin    = p.v2() ;
    float3* ray_direction = p.v3() ;

    bool dumpxyz = false ;
    bool valid_isect = false ;
    switch(csg)
    {
        case CSGMode_OLD:  valid_isect                    = intersect_prim(isect, first,               plan0, itra0,        t_min, *ray_origin, *ray_direction, dumpxyz ) ; break ;
        case CSGMode_CBT:  intersect_prim_alt<CSGNode_traits>(valid_isect, isect, first,     last,     plan0, itra0, parm0, t_min, *ray_origin, *ray_direction, dumpxyz ) ; break ;
        case CSGMode_RPN:  intersect_prim_alt<srpn_traits>(   valid_isect, isect, first_rpn, last_rpn, plan0, itra0, parm0, t_min, *ray_origin, *ray_direction, dumpxyz ) ; break ;
    }
    if( valid_isect ) *ipos = (*ray_origin) + isect.w*(*ray_direction) ;
    return valid_isect ;
}

inline bool CSGFoundryIntersectPrim::intersect_tri( quad4& p )
{
    float4& isect         = p.q0.f ;
    float3* ipos          = p.v1() ;  float t_min = p.q1.f.w ;
    float3* ray_origin    = p.v2() ;
    float3* ray_direction = p.v3() ;

    bool valid_isect = false ;
    stri_hit hit = stri_cpu::trace_closest<int32_t>(ms->tri, ms->vtx, ms->nrm, *ray_origin, *ray_direction, t_min);
    valid_isect = hit.hit ;
    if( valid_isect )
    {
        isect.x = hit.nrm.x ;
        isect.y = hit.nrm.y ;
        isect.z = hit.nrm.z ;
        isect.w = hit.t ;
        *ipos = hit.pos ;
    }
    return valid_isect ;
}



inline void CSGFoundryIntersectPrim::collect_AABB()
{
    assert( globalPrimIdx < ni );
    assert( nj == 3 );
    assert( nk == 6 );

    for(int j=0 ; j < nj ; j++)
    {
        float* dst = aabb + globalPrimIdx*nj*nk + j*nk ;
        if( j == 0 )
        {
            prim->get_AABB(dst); // CSGPrim
        }
        else if( j == 1 )
        {
            ms->get_aabb(dst); // SMesh
        }
        else if( j == 2 )
        {
            const std::vector<quad4>& rays = axial->rays ;
            quad4::simtrace_aabb(dst, rays.data(), rays.size() );
        }
    }
}

inline void CSGFoundryIntersectPrim::collect_meta()
{
    int mj = _meta->shape[1] ; assert( mj == 10 );
    int idx = globalPrimIdx*mj ;

    meta[idx + 0] = globalPrimIdx ;
    meta[idx + 1] = primOffset ;
    meta[idx + 2] = numPrim ;
    meta[idx + 3] = ridx ;
    meta[idx + 4] = localPrimIdx ;
    meta[idx + 5] = lvid ;
    meta[idx + 6] = nodeOffset ;
    meta[idx + 7] = numNode ;
    meta[idx + 8] = num_rays ;
    meta[idx + 9] = num_isect ;
}




inline size_t CSGFoundryIntersectPrim::intersect_axial(size_t num_rays)
{
    assert( bb );
    delete axial ;
    axial = new sbbox_axis_rays( bb, num_rays );

    std::vector<quad4>& rays = axial->rays ;
    assert( rays.size() == num_rays );
    size_t count = intersect( rays.data(), rays.size() );


    return count ;
}


inline void CSGFoundryIntersectPrim::raytrace()
{
    std::string dp = descPrim();
    _meta->names.push_back(dp);

    bool skip_tri = intent == 'T' && TRI == 0 ;  // triangulated isect impl very slow

    if(skip_tri)
    {
        num_rays = 0 ;
        num_isect = 0 ;
    }
    else
    {
        num_rays = NUM > 0 ? NUM : num_rays_default ;
        num_isect = intersect_axial(num_rays);
    }

    float frac_isect = num_rays > 0 ? float(num_isect) / float(num_rays) : -1.f ;

    std::cout
        << " globalPrimIdx " << std::setw(5) << globalPrimIdx
        << " skip_tri " << ( skip_tri ? "Y" : "N" )
        << " num_rays  " << std::setw(7) << num_rays
        << " num_isect " << std::setw(7) << num_isect
        << " frac_isect " << std::setw(7) << std::fixed << std::setprecision(3) << frac_isect
        << " descPrim " << dp
        << "\n"
        ;

}


inline int CSGFoundryIntersectPrim::scan()
{
    if(fd == nullptr) return 0 ;

    int totalPrim = fd->getNumPrim();
    std::cout
        << "[CSGFoundryIntersectPrim::scan"
        << " totalPrim " << totalPrim
        << " GPI " << GPI
        << "\n"
        ;

    ni = totalPrim ;
    _aabb = NP::Make<float>(ni, nj, nk );
    _aabb->labels = new std::vector<std::string> {"ana_CSGPrim", "tri_SMesh", "num_AxialRT" } ;
    aabb = _aabb->values<float>();

    _meta = NP::Make<int>(ni, 10);
    meta = _meta->values<int>();
    _meta->labels = new std::vector<std::string> {"globalPrimIdx", "primOffset", "numPrim", "ridx", "localPrimIdx", "lvid", "nodeOffset", "numNode", "numRays", "numIsect" } ;


    for(int i=0 ; i < ni ; i++)
    {
        int globalPrimIdx = i ;
        if( GPI > -1 && globalPrimIdx != GPI ) continue ;

        setPrim(globalPrimIdx);

        raytrace();
        collect_AABB();
        collect_meta();

        if( GPI > -1 ) savePrim("$FOLD");
    }


    NPFold* smry = new NPFold ;
    smry->add("aabb", _aabb );
    smry->add("meta", _meta );
    smry->save("$FOLD");

    std::cout
        << "]CSGFoundryIntersectPrim::scan"
        << " totalPrim " << totalPrim
        << " GPI " << GPI
        << "\n"
        ;

    return 0 ;
}


