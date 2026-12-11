#pragma once
/**
CSGOptiX_CH.h
===============

__closesthit__ch : pass attributes from __intersection__ into setPayload
--------------------------------------------------------------------------

optixGetInstanceIndex (aka iindex)
    0-based index within IAS

optixGetInstanceId (aka identity)
    user supplied instanceId,
    see IAS_Builder::Build, sysrap/sqat4.h sqat4::get_IAS_OptixInstance_instanceId
    from July 2023: carries sensor_identifier+1 as needed for QPMT

optixGetPrimitiveIndex (aka prim_idx)
    (not currently propagated)
    local index of AABB within the GAS,
    see GAS_Builder::MakeCustomPrimitivesBI_11N  (1+index-of-CSGPrim within CSGSolid/GAS).
    Note that instanced solids adds little to the number of AABB,
    most come from unfortunate repeated usage of prims in the non-instanced global
    GAS with repeatIdx 0 (JUNO up to ~4000)

optixGetRayTmax
    In intersection and CH returns the current smallest reported hitT or the tmax passed into rtTrace
    if no hit has been reported


optixGetPrimitiveType
    OPTIX_PRIMITIVE_TYPE_CUSTOM   = 0x2500    ## 9472 : GET THIS
    OPTIX_PRIMITIVE_TYPE_TRIANGLE = 0x2531    ## 9521 : HUH:GETTING ZERO WHEN EXPECT THIS ?


ana:CH
   intersect IS program populates most of the prd per-ray-data struct
   including the trace distance and local normal at intersect
   this CH program just adds instance info and transforms the normal
   from object to world space

tri:CH
   builtin triangles have no user defined intersect program, so this tri:CH
   program must populate everything that the ana:IS and ana:CH does

tri:boundary


ana:normals
   Calculation done by each shape implementation, no other choice ?

tri:normals
   Possibilities:

   1. normal from cross product of vertex positions,
      GPU float precision calc

   2. normal from barycentric weighted vertex normals
      (probably best for sphere/torus or similar with small triangles)

   3. pick normal of one of the vertices,
      profits from double precision vertex normal calculated
      ahead of time
      (probably best for cube or similar with large triangles)

   Which is best depends on the shape and how the input
   vertex normals are calculated.

**/

extern "C" __global__ void __closesthit__ch()
{
    unsigned iindex = optixGetInstanceIndex() ;
    unsigned identity = optixGetInstanceId() ;
    unsigned iindex_identity = (( iindex & 0xffffu ) << 16 ) | ( identity & 0xffffu ) ;

    OptixPrimitiveType type = optixGetPrimitiveType(); // HUH: getting type 0, when expect OPTIX_PRIMITIVE_TYPE_TRIANGLE
    const HitGroupData* hg = reinterpret_cast<HitGroupData*>( optixGetSbtDataPointer() );
    unsigned globalPrimIdx_boundary = hg->globalPrimIdx_boundary ;


#if defined(DEBUG_PIDX)
    //const uint3 idx = optixGetLaunchIndex();
    //if(idx.x == 10 && idx.y == 10) printf("//__closesthit__ch idx(%u,%u,%u) type %d \n", idx.x, idx.y, idx.z, type);
    //if(identity == 52264 || identity == 52265 || identity == 52266) printf("//__closesthit__ch iindex %u type %d identity %d \n", iindex, type, identity );
#endif

    if(type == OPTIX_PRIMITIVE_TYPE_TRIANGLE || type == 0)  // WHY GETTING ZERO HERE ?
    {
        const TriMesh& mesh = hg->mesh ;
        //unsigned globalPrimIdx_boundary = (( mesh.globalPrimIdx & 0xffffu ) << 16 ) | ( mesh.boundary & 0xffffu ) ;
        const unsigned prim_idx = optixGetPrimitiveIndex();
        const float2   barys    = optixGetTriangleBarycentrics();

        uint3 tri = mesh.indice[ prim_idx ];
        const float3 P0 = mesh.vertex[ tri.x ];
        const float3 P1 = mesh.vertex[ tri.y ];
        const float3 P2 = mesh.vertex[ tri.z ];
        const float3 P = ( 1.0f-barys.x-barys.y)*P0 + barys.x*P1 + barys.y*P2;

        //const float3 N0 = mesh.normal[ tri.x ];
        //const float3 N1 = mesh.normal[ tri.y ];
        //const float3 N2 = mesh.normal[ tri.z ];
        //const float3 Ng = ( 1.0f-barys.x-barys.y)*N0 + barys.x*N1 + barys.y*N2; // guesss
        // local normal from  bary-weighted vertex normals

        const float3 Ng = cross( P1-P0, P2-P0 );
        // local normal from cross product of vectors between vertices

        const float3 N = normalize( optixTransformNormalFromObjectToWorldSpace( Ng ) );

        float t = optixGetRayTmax() ;

        // cannot get Object frame ray_origin/direction in CH (only IS,AH)
        //const float3 ray_origin = optixGetObjectRayOrigin();
        //const float3 ray_direction = optixGetObjectRayDirection();
        //const float3 lpos = ray_origin + t*ray_direction  ;
        // HMM: could use P to give the local position ?

        float lposcost = normalize_cost(P); // scuda.h  "cosTheta" z/len of local frame position
        float lposfphi = normalize_fphi(P);


        quad2* prd = SOPTIX_getPRD<quad2>();

        prd->q0.f.x = N.x ;
        prd->q0.f.y = N.y ;
        prd->q0.f.z = N.z ;
        prd->q0.f.w = t ;

        prd->set_iindex_identity_( iindex_identity ) ;
        prd->set_globalPrimIdx_boundary_(  globalPrimIdx_boundary ) ;
        prd->set_lpos(lposcost, lposfphi);

    }
    else if(type == OPTIX_PRIMITIVE_TYPE_CUSTOM)
    {
        quad2* prd = SOPTIX_getPRD<quad2>();

        prd->set_iindex_identity_( iindex_identity ) ;

        float3* normal = prd->normal();
        *normal = optixTransformNormalFromObjectToWorldSpace( *normal ) ;
    }
}




