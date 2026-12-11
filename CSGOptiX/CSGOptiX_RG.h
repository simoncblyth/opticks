#pragma once

/**
CSGOptiX_RG.h : OptiX Ray Generation split off header
====================================================== 

* split off header to avoid code duplication between::

   CSGOptiX7.cu
   CSGOptiX7_alt.cu

**/


/*
static __forceinline__ __device__ void reorder(int bounce )
{
    // TODO: use optixHitObjectGetInstanceId() et al. to inform the coherenceHint
    if( params.SER_bounceInterval > 0u && (bounce % params.SER_bounceInterval) == 0)
    {
        switch( params.SER_hintMethod )
        {
            case 0: optixReorder()                                                                   ; break ;
            case 1: optixReorder( bounce / params.SER_bounceInterval, params.SER_coherenceHintBits ) ; break ;
            case 2: optixReorder( bounce / params.SER_bounceInterval, params.SER_coherenceHintBits ) ; break ;
            case 3: optixReorder( bounce / params.SER_bounceInterval, params.SER_coherenceHintBits ) ; break ;
        }
    }
}
*/



/**
trace : pure function, with no use of params, everything via args
-------------------------------------------------------------------

refine:false
    does single optixTrace

refine:true
    does a second optixTrace if 99 percent of the distance returned by the
    first optixTrace exceeds the refine_distance argument.
    This attempts to improve the precision of long distance intersects
    by doing a 2nd closer intersect.


Outcome of trace is to populate *prd* by payload and attribute passing.

* The former WITH_PRD macro packPointer approach is now the only approach implemented
  - as the old way has not been used in years.

* The packPointer approach 2 32-bit payload values to pass the 64-bit pointer
  as opposed to the old way that used more payload and attributes values
  to play pass the parcel from IS->CH->RG.

See __closesthit__ch to see where the payload p0-p7 comes from.
**/

template<bool refine>
static __forceinline__ __device__ void trace(
        int                    bounce,
        OptixTraversableHandle handle,
        float3                 ray_origin,
        float3                 ray_direction,
        float                  tmin,
        float                  tmax,
        quad2*                 prd,
        uint32_t               prd_p0,
        uint32_t               prd_p1,
        unsigned               visibilityMask,
        float                  refine_distance
        )
{
    const float rayTime = 0.0f ;
    OptixRayFlags rayFlags = OPTIX_RAY_FLAG_DISABLE_ANYHIT ;   // OPTIX_RAY_FLAG_NONE
    const unsigned SBToffset = 0u ;
    const unsigned SBTstride = 1u ;
    const unsigned missSBTIndex = 0u ;

    if(!refine)
    {
#if !defined(WITH_SER) || (OPTIX_VERSION < 80000)
        // Trace : old monolithic way auto invokes CH
        optixTrace(
            handle,
            ray_origin,
            ray_direction,
            tmin,
            tmax,
            rayTime,
            visibilityMask,
            rayFlags,
            SBToffset,
            SBTstride,
            missSBTIndex,
            prd_p0,
            prd_p1
            );

#else
        // Traverse+Reorder+Invoke
        optixTraverse(
            handle,
            ray_origin,
            ray_direction,
            tmin,
            tmax,
            rayTime,
            visibilityMask,
            rayFlags,
            SBToffset,
            SBTstride,
            missSBTIndex,
            prd_p0,
            prd_p1
            );

        //reorder(bounce);
        optixInvoke(prd_p0, prd_p1);
#endif
    }
    else
    {
#if !defined(WITH_SER) || (OPTIX_VERSION < 80000)
        // Trace : old monolithic way auto invokes CH
        optixTrace(
            handle,
            ray_origin,
            ray_direction,
            tmin,
            tmax,
            rayTime,
            visibilityMask,
            rayFlags,
            SBToffset,
            SBTstride,
            missSBTIndex,
            prd_p0,
            prd_p1
            );

        float t_hit = prd->distance() ;
        float t_approx = 0.99f*t_hit ;
        bool do_refine = (t_approx > refine_distance && t_hit < tmax);
        // decrease to avoid imprecise first intersect from
        // leading to giving a miss or other intersect the 2nd time
        if(do_refine)
        {
            float3 closer_ray_origin = ray_origin + t_approx*ray_direction ;
            optixTrace(
                handle,
                closer_ray_origin,
                ray_direction,
                tmin,
                tmax,
                rayTime,
                visibilityMask,
                rayFlags,
                SBToffset,
                SBTstride,
                missSBTIndex,
                prd_p0,
                prd_p1
                );

            prd->distance_add( t_approx );
        }

#else
        // Traverse(+Traverse)+Reorder+Invoke
        optixTraverse(
            handle,
            ray_origin,
            ray_direction,
            tmin,
            tmax,
            rayTime,
            visibilityMask,
            rayFlags,
            SBToffset,
            SBTstride,
            missSBTIndex,
            prd_p0,
            prd_p1
            );

        float t_hit = optixHitObjectGetRayTmax();
        float t_approx = 0.99f*t_hit ;
        bool do_refine = (t_approx > refine_distance && t_hit < tmax);

        if(do_refine)
        {
            float3 closer_ray_origin = ray_origin + t_approx*ray_direction ;
            optixTraverse(
                handle,
                closer_ray_origin,
                ray_direction,
                tmin,
                tmax,
                rayTime,
                visibilityMask,
                rayFlags,
                SBToffset,
                SBTstride,
                missSBTIndex,
                prd_p0,
                prd_p1
                );

        }

        //reorder(bounce);

        optixInvoke(prd_p0, prd_p1);   // calls CH which sets prd->distance - from closer when do_refine:true
        if(do_refine)
        {
            prd->distance_add( t_approx );
        }
#endif
    }

}




//#if !defined(PRODUCTION) && defined(WITH_RENDER)
#if defined(WITH_RENDER)

__forceinline__ __device__ uchar4 make_normal_pixel( const float3& normal, float depth )  // pure
{
    return make_uchar4(
            static_cast<uint8_t>( clamp( normal.x, 0.0f, 1.0f ) *255.0f ),
            static_cast<uint8_t>( clamp( normal.y, 0.0f, 1.0f ) *255.0f ),
            static_cast<uint8_t>( clamp( normal.z, 0.0f, 1.0f ) *255.0f ),
            static_cast<uint8_t>( clamp( depth   , 0.0f, 1.0f ) *255.0f )
            );
}

__forceinline__ __device__ uchar4 make_zdepth_pixel( float normal_depth, float depth_depth )  // pure
{
    return make_uchar4(
            static_cast<uint8_t>( clamp( normal_depth   , 0.0f, 1.0f ) *255.0f ),
            static_cast<uint8_t>( clamp( normal_depth   , 0.0f, 1.0f ) *255.0f ),
            static_cast<uint8_t>( clamp( normal_depth   , 0.0f, 1.0f ) *255.0f ),
            static_cast<uint8_t>( clamp( depth_depth    , 0.0f, 1.0f ) *255.0f )
            );
}


static __forceinline__ __device__ float3 to_float3(const float4& v)
{
    return make_float3(v.x, v.y, v.z);
}





/**
render : non-pure, uses params for viewpoint inputs and pixels output
-----------------------------------------------------------------------

Bugs with normal(0.f,0.f,0.f) via normalizing yields diddled_normal(nan,nan,nan)
which make_color manages to clamp to (0,0,0) black.

**/

static __forceinline__ __device__ void render( const uint3& idx, const uint3& dim, quad2* prd, uint32_t prd_p0, uint32_t prd_p1 )
{

#if defined(DEBUG_PIDX)
    //if(idx.x == 10 && idx.y == 10)
    //{
    //    printf("//CSGOptiX7.cu:render idx(%d,%d,%d) dim(%d,%d,%d) params.cameratype:%d params.origin_x:%d params.U(%7.3f,%7.3f,%7.3f,%7.3f) params.V(%7.3f,%7.3f,%7.3f,%7.3f) params._pad(%lld,%d,%d) \n",
    //       idx.x, idx.y, idx.z, dim.x, dim.y, dim.z, params.cameratype, params.origin_x, params.U.x, params.U.y, params.U.z, params.U.w, params.V.x, params.V.y, params.V.z, params.V.w, params._pad0, params._pad1, params._pad2 );
    //
    //}
#endif

    float2 d = 2.0f * make_float2(
            static_cast<float>(idx.x)/static_cast<float>(dim.x),
            static_cast<float>(idx.y)/static_cast<float>(dim.y)
            ) - 1.0f;


    const unsigned cameratype = params.cameratype ;
    const float3 dxyUV = d.x * to_float3(params.U) + to_float3(params.V) * ( params.traceyflip ? -d.y : d.y ) ;  // offset from eye position within pixel plane
    const float3 origin    = cameratype == 0u ? to_float3(params.eye)                     : to_float3(params.eye) + dxyUV    ;
    const float3 direction = cameratype == 0u ? normalize( dxyUV + to_float3(params.W) )  : normalize( to_float3(params.W) ) ;
    int bounce = 0 ;
    //                                          cameratype 0u:perspective,                  1u:orthographic


#if defined(DEBUG_PIDX)
    //if(idx.x == 10 && idx.y == 10) printf("//CSGOptiX7.cu:render idx(%d,%d,%d) cameratype:%d params.U(%7.3f,%7.3f,%7.3f) params.V(%7.3f,%7.3f,%7.3f) direction(%7.3f,%7.3f,%7.3f) \n",
    //     idx.x, idx.y, idx.z, cameratype, params.U.x, params.U.y, params.U.z, params.V.x, params.V.y, params.V.z, direction.x, direction.y, direction.z );
#endif

    trace<false>(
        bounce,
        params.handle,
        origin,
        direction,
        params.tmin,
        params.tmax,
        prd,
        prd_p0,
        prd_p1,
        params.vizmask,
        params.PropagateRefineDistance
    );

#if defined(DEBUG_PIDX)
    //if(idx.x == 10 && idx.y == 10) printf("//CSGOptiX7.cu:render prd.distance(%7.3f)  prd.lposcost(%7.3f)  \n", prd->distance(), prd->lposcost()  );
#endif


    const float3* normal = prd->normal();

#if defined(DEBUG_PIDX)
    //if(idx.x == 10 && idx.y == 10) printf("//CSGOptiX7.cu:render normal(%7.3f,%7.3f,%7.3f)  \n", normal->x, normal->y, normal->z );
#endif

    float3 diddled_normal = normalize(*normal)*0.5f + 0.5f ; // diddling lightens the render, with mid-grey "pedestal"

    float eye_z = -prd->distance()*dot(to_float3(params.WNORM), direction) ;
    const float& A = params.ZPROJ.z ;
    const float& B = params.ZPROJ.w ;

    float zdepth_ndc  = cameratype == 0u ? -(A + B/eye_z) : A*eye_z + B  ;  // cf SGLM::zdepth1
    float zdepth_clip = 0.5f*(zdepth_ndc + 1.f);

    if( prd->is_boundary_miss() ) zdepth_clip = 0.999f ;
    // setting miss zdepth to 1.f give black miss pixels, 0.999f gives expected mid-grey from normal of (0.f,0.f,0.f)
    // previously with zdepth of zero for miss pixels found that OpenGL record rendering did not
    // appear infront of the grey miss pixels : because they were behind them (zdepth > 0.f ) presumably

    unsigned index = idx.y * params.width + idx.x ;

    if(params.pixels)
    {
#if defined(DEBUG_PIDX)
        //if(idx.x == 10 && idx.y == 10) printf("//CSGOptiX7.cu:render/params.pixels diddled_normal(%7.3f,%7.3f,%7.3f)  \n", diddled_normal.x, diddled_normal.y, diddled_normal.z );
#endif
        //params.pixels[index] = params.rendertype == 0 ? make_normal_pixel( diddled_normal, zdepth_clip ) : make_zdepth_pixel( zdepth_clip, params.DEBUG_zdepth == 0.f ? zdepth_clip : params.DEBUG_zdepth ) ;
        params.pixels[index] = params.rendertype == 0 ? make_normal_pixel( diddled_normal, zdepth_clip ) : make_zdepth_pixel( zdepth_clip, zdepth_clip ) ;
    }
    if(params.isect)
    {
        float3 position = origin + direction*prd->distance() ;
        params.isect[index]  = make_float4( position.x, position.y, position.z, __uint_as_float(prd->identity())) ;
    }


}
#endif


#if defined(WITH_SIMULATE)

/**
simulate : uses params for input: gensteps, seeds and output photons
----------------------------------------------------------------------

Contrast with the monolithic old way with OptiXRap/cu/generate.cu:generate

This method aims to get as much as possible of its functionality from
separately implemented and tested headers.

The big thing that CSGOptiX provides is geometry intersection, only that must be here.
Everything else should be implemented and tested elsewhere, mostly in QUDARap headers.

Hence this "simulate" needs to act as a coordinator.
Params take central role in enabling this:


Params
~~~~~~~

* CPU side params including qsim.h sevent.h pointers instanciated in CSGOptiX::CSGOptiX
  and populated by CSGOptiX::init methods before being uploaded by CSGOptiX::prepareParam

COMPARE WITH qsim::mock_propagate



Is cycling of the launch_idx.x (unsigned)idx possible here ? NOT YET
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* 0xffffffff/1e9 = 4.29 billion photons in one launch would need VRAM of 275 GB::

    In [102]: (0xffffffff*4*4*4)/1e9
    Out[102]: 274.87790688   # 275 GB of photons in one launch ?


* suggests should limit max_slot to 0xffffffff (4.29 billion, on top of VRAM requirements)
* current heuristic limit of 250M photons when limited by 32 GB VRAM

* NOTE THE ABSOLUTE photon_idx IS LIKELY BEING CYCLED HOWEVER


tmin/tmin0 avoiding light leakage "tunnelling"
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ray trace tmin is used to prevent rays with origin "on" a surface (ie very close to it)
from intersecting with the surface when trying to escape from it.
For example on reflecting from a surface multiple intersects can be avoided
with a suitably chosed tmin. Using the same tmin for all steps of the photon is simple
but can have undesirable consequences. For example when generation by scintillation/cerenkov/torch
or scatter/reemission happens within tmin of a surface the photon might "tunnel"
through the surface. Globally reducing tmin would reduce the probability of tunneling but
would cause repeated intersection issues for rays starting "on" surfaces.

To avoid this dilemma a second tmin0 and the photon step flags that cause
tmin0 to be used for the next ray trace can be configured.
As shown in the below table the default photon step flags that cause tmin0
to be used for the next ray trace are TO,CK,SI,SC,RE which
are all things (generation, scattering, reemission) that mostly happen
in the bulk away from boundaries where there is less concern regarding
self intersection. As self-intersection is not so much of a concern tmin0
might be set to zero. However, there could then be a problem with self intersection
in cases where these things happen within close to surfaces.

+----------------------------------+-----------------------------------------+-------------------+
|  envvar                          |  method                                 | default           |
+==================================+=========================================+===================+
| OPTICKS_PROPAGATE_EPSILON        |  SEventConfig::PropagateEpsilon()       |  0.05f            |
+----------------------------------+-----------------------------------------+-------------------+
| OPTICKS_PROPAGATE_EPSILON0       |  SEventConfig::PropagateEpsilon0()      |  0.05f            |
+----------------------------------+-----------------------------------------+-------------------+
| OPTICKS_PROPAGATE_EPSILON0_MASK  |  SEventConfig::PropagateEpsilon0Mask()  |  TO,CK,SI,SC,RE   |
+----------------------------------+-----------------------------------------+-------------------+

**/

static __forceinline__ __device__ void simulate( const uint3& launch_idx, const uint3& dim, quad2* prd, uint32_t prd_p0, uint32_t prd_p1 )
{
    //sevent* evt = params.evt ;
    if (launch_idx.x >= params.evt->num_seed) return;

    unsigned idx = launch_idx.x ;
    unsigned genstep_idx = params.evt->seed[idx] ;
    const quad6& gs = params.evt->genstep[genstep_idx] ;
    // genstep needs the raw index, from zero for each genstep slice sub-launch

    unsigned long long photon_idx = params.photon_slot_offset + idx ;
    // 2025/10/20 change from unsigned to avoid clocking photon_idx and duplicating
    //
    // rng_state access and array recording needs the absolute photon_idx
    // for multi-launch and single-launch simulation to match.
    // The offset hides the technicality of the multi-launch from output.

    qsim* sim = params.sim ;

//#define OLD_WITHOUT_SKIPAHEAD 1
#ifdef OLD_WITHOUT_SKIPAHEAD
    RNG rng = sim->rngstate[photon_idx] ;
#else
    RNG rng ;
    sim->rng->init( rng, sim->evt->index, photon_idx );
#endif

    sctx ctx = {} ;

#if !defined(PRODUCTION) && defined(DEBUG_PIDX)
    ctx.idx = idx ;
    ctx.pidx = photon_idx ;
    ctx.pidx_debug = sim->base->pidx == photon_idx ;
#endif

    sim->generate_photon(ctx.p, rng, gs, photon_idx, genstep_idx );

    int command = START ;
    int bounce = 0 ;
#ifndef PRODUCTION
    ctx.point(params.evt, bounce);
#endif

#ifdef WITH_KERNEL_PROFILE
    unsigned long long t0, t1, t2 ;
#endif

    while( bounce < params.evt->max_bounce && ctx.p.time < params.max_time )
    {

#ifdef WITH_KERNEL_PROFILE
        bool profile = ((photon_idx & 0xff) == 0) && bounce < 64 ;
        if(profile) t0 = clock64();
#endif

        float tmin = ( ctx.p.orient_boundary_flag & params.PropagateEpsilon0Mask ) ? params.tmin0 : params.tmin ;
        switch(params.PropagateRefine)   // intersect query filling (quad2)prd
        {
            case 0u: trace<false>( bounce, params.handle, ctx.p.pos, ctx.p.mom, tmin, params.tmax, prd, prd_p0, prd_p1, params.vizmask, params.PropagateRefineDistance );  break ;
            case 1u: trace<true>(  bounce, params.handle, ctx.p.pos, ctx.p.mom, tmin, params.tmax, prd, prd_p0, prd_p1, params.vizmask, params.PropagateRefineDistance );  break ;
        }
        if( prd->boundary() == 0xffffu ) break ; // MISS FROM PHOTONS STARTING OUTSIDE WORLD, HMM COULD BE FROM TMIN/TMAX TOO
        float3* normal = prd->normal();
        *normal = normalize(*normal);   // TODO: move - see  ~/o/notes/issues/CSGOptiX_simulate_avoid_normalizing_every_normal.rst

#ifdef WITH_KERNEL_PROFILE
        if(profile) t1 = clock64();
#endif


#ifndef PRODUCTION
        ctx.trace(params.evt, bounce, prd);
#endif
        sstate state = {} ;
        command = sim->propagate(bounce, prd, rng, ctx, state );


#ifdef WITH_KERNEL_PROFILE
        if(profile && params.evt->profile )
        {
            t2 = clock64();
            // Atomically accumulate cycles for this bounce index
            atomicAdd(&params.evt->profile->trace_cycles[bounce],      (unsigned long long)(t1 - t0));
            atomicAdd(&params.evt->profile->propagate_cycles[bounce],  (unsigned long long)(t2 - t1));
            atomicAdd(&params.evt->profile->active_counts[bounce], 1);
        }
#endif


        bool done = command == BREAK ;

#if !defined(WITH_SER) || (OPTIX_VERSION < 80000)
#else

#if !defined(WITH_SER_BEST)
        if( params.SER_bounceInterval > 0u && (bounce % params.SER_bounceInterval) == 0)
        {
            unsigned dn = done ? 0u : 1u ;
            unsigned m1 = state.index.x & 0x1f ;
            unsigned m2 = state.index.y & 0x1f ;
            unsigned f2 = ctx.p.flagidx_2bit() ;
            unsigned f4 = ctx.p.flagidx_4bit() ;
            unsigned r2 = ctx.p.ir2<4>(900.0f) ;

            switch(params.SER_hintMethod)
            {
                case  0: optixReorder()                                               ; break ;
                case  1: optixReorder(  dn                                 ,  1 )     ; break ;
                case  2: optixReorder(  f2                                 ,  2 )     ; break ;
                case  3: optixReorder(  ( dn << 2 ) | f2                   ,  3 )     ; break ;
                case  4: optixReorder(  f4                                 ,  4 )     ; break ;
                case  5: optixReorder(  ( dn << 4 ) | f4                   ,  5 )     ; break ;
                case  6: optixReorder(  m1                                 ,  5 )     ; break ;
                case  7: optixReorder(  m2                                 ,  5 )     ; break ;
                case  8: optixReorder( ( m2 << 2 ) | f2                    ,  7 )     ; break ;
                case  9: optixReorder( ( m2 << 4 ) | f4                    ,  9 )     ; break ;
                case 10: optixReorder( ( r2 << 4 ) | f4                    ,  8 )     ; break ;
                case 11: optixReorder( ( m2 << 4 ) | r2                    ,  9 )     ; break ;
                case 12: optixReorder( ( dn << 7 ) | ( m2 << 2 ) | f2      ,  8 )     ; break ;
                case 13: optixReorder( ( dn << 7 ) | ( f2 << 5 ) | m2      ,  8 )     ; break ;
                case 14: optixReorder( ( dn << 9 ) | ( m2 << 4 ) | f4      , 10 )     ; break ;
                case 15: optixReorder( ( dn << 9 ) | ( f4 << 5 ) | m2      , 10 )     ; break ;
                case 16:                                                              ; break ;
            }
        }
#else
        {
            // pick best reorder hint from Release build RPN geom scan using cxs_min_ser.sh
            unsigned dn = done ? 0u : 1u ;
            unsigned f4 = ctx.p.flagidx_4bit() ;
            unsigned m2 = state.index.y & 0x1f ;
            optixReorder( ( dn << 9 ) | ( f4 << 5 ) | m2      , 10 ) ;
        }
#endif


#endif

        bounce++;
#ifndef PRODUCTION
        ctx.point(params.evt, bounce) ;
#endif
        if(done) break ;
    }
#ifndef PRODUCTION
    ctx.end(params.evt);  // write seq, tag, flat
#endif


    if( params.evt->photon )
    {
        params.evt->photon[idx] = ctx.p ;  // *idx* (not *photon_idx*) as needs to go from zero for photons from a slice of genstep array
    }

    if( params.evt->photonlite )
    {
        sphotonlite l ;
        l.init( ctx.p.identity, ctx.p.time, ctx.p.flagmask );
        l.set_lpos(prd->lposcost(), prd->lposfphi() );
        params.evt->photonlite[idx] = l ;  // *idx* (not *photon_idx*) as needs to go from zero for photons from a slice of genstep array
    }



}

#endif


//#if !defined(PRODUCTION) && defined(WITH_SIMTRACE)
#if defined(WITH_SIMTRACE)

/**
simtrace
----------

Used for making 2D cross section views of geometry intersects

Note how seeding is still needed here despite the highly artificial
nature of the center-extent grid of gensteps as the threads of the launch
still needs to access different gensteps across the grid.

TODO: Compose frames of pixels, isect and "fphoton" within the cegs window
using the positions of the intersect "photons".
Note that multiple threads may be writing to the same pixel
that is apparently not a problem, just which does it is uncontrolled.

unsigned index = iz * params.width + ix ;
if( index > 0 )
{
    params.pixels[index] = make_uchar4( 255u, 0u, 0u, 255u) ;
    params.isect[index] = make_float4( ipos.x, ipos.y, ipos.z, uint_as_float(identity)) ;
    params.fphoton[index] = p ;
}
**/


static __forceinline__ __device__ void simtrace( const uint3& launch_idx, const uint3& dim, quad2* prd, uint32_t prd_p0, uint32_t prd_p1 )
{
    unsigned idx = launch_idx.x ;
    sevent* evt  = params.evt ;
    if (idx >= evt->num_simtrace) return;    // num_slot for multi launch simtrace ?

    unsigned genstep_idx = evt->seed[idx] ;
    unsigned photon_idx  = params.photon_slot_offset + idx ;
    // photon_idx same as idx for first launch, offset beyond first for multi-launch

#if defined(DEBUG_PIDX)
    if(photon_idx == 0) printf("//CSGOptiX7.cu : simtrace idx %d photon_idx %d  genstep_idx %d evt->num_simtrace %ld \n", idx, photon_idx, genstep_idx, evt->num_simtrace );
#endif

    const quad6& gs = evt->genstep[genstep_idx] ;
    int bounce = 0 ;

    qsim* sim = params.sim ;
    RNG rng ;
    sim->rng->init(rng, 0, photon_idx) ;

    quad4 p ;
    sim->generate_photon_simtrace(p, rng, gs, photon_idx, genstep_idx );


    // HUH: this is not the layout of sevent::add_simtrace
    const float3& pos = (const float3&)p.q0.f  ;
    const float3& mom = (const float3&)p.q1.f ;


#if defined(DEBUG_PIDX)
    if(photon_idx == 0) printf("//CSGOptiX7.cu : simtrace idx %d pos.xyz %7.3f,%7.3f,%7.3f mom.xyz %7.3f,%7.3f,%7.3f  \n", idx, pos.x, pos.y, pos.z, mom.x, mom.y, mom.z );
#endif

    switch(params.PropagateRefine)
    {
        case 0u: trace<false>( bounce, params.handle, pos, mom, params.tmin, params.tmax, prd, prd_p0, prd_p1, params.vizmask, params.PropagateRefineDistance );  break ;
        case 1u: trace<true>(  bounce, params.handle, pos, mom, params.tmin, params.tmax, prd, prd_p0, prd_p1, params.vizmask, params.PropagateRefineDistance );  break ;
    }

    evt->add_simtrace( idx, p, prd, params.tmin );  // sevent
    // not photon_idx, needs to go from zero for photons from a slice of genstep array
}
#endif

/**
for angular efficiency need intersection point in object frame to get the angles
**/

extern "C" __global__ void __raygen__rg_dummy()
{
}

extern "C" __global__ void __raygen__rg()
{
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();

    //bool midpix = idx.x == dim.x/2 && idx.y == dim.y/2 && idx.z == dim.z/2 ;
    //if(midpix) printf("//__raygen_rg.midpix params.raygenmode %d  \n", params.raygenmode);

    quad2 prd ;
    prd.zero();

    uint32_t prd_p0, prd_p1 ;
    packPointer( &prd, prd_p0, prd_p1 ); // scuda_pointer.h : pack 64-bit addr into 2 uint32_t - the payload


    switch( params.raygenmode )
    {

#ifdef WITH_SIMULATE
        case SRG_SIMULATE:  simulate( idx, dim, &prd, prd_p0, prd_p1 ) ; break ;
#endif
#ifdef WITH_RENDER
        case SRG_RENDER:    render(   idx, dim, &prd, prd_p0, prd_p1 ) ; break ;
#endif
#ifdef WITH_SIMTRACE
        case SRG_SIMTRACE:  simtrace( idx, dim, &prd, prd_p0, prd_p1 ) ; break ;
#endif
    }

}


