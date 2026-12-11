bring_the_now_validated_CSG_RPN_srpn_intersect_to_optix
=========================================================


How/where to branch between OLD/CBT/RPN geometry and intersection impl ?
-------------------------------------------------------------------------

Decided to base the branching around CSGFoundry CSGMode - and remove
the confusing sibling foundry (that was only for first dev).

* no need to upload both geometries at once
* can CSGFoundry(RPN) be used directly ?
* what SFoundry.h additions are needed for RPN ?



::

    lo] A[blyth@localhost CSGOptiX]$ l $OPTICKS_PREFIX/optix/objects-Debug/CSGOptiX_OPTIX/CSGOptiX7*
    1200 -rw-r--r--. 1 blyth blyth 1226276 Dec  9 18:29 /home/blyth/tmp/local/opticks_Debug_g411/optix/objects-Debug/CSGOptiX_OPTIX/CSGOptiX7.optixir
    [lo] A[blyth@localhost CSGOptiX]$




Need switch to Alt foundry - do that inside CSGFoundry::Load depending on SGeoConfig::CSGMode() ? NOPE
-------------------------------------------------------------------------------------------------------

* keep foundry just with a single CSGMode
* so the split happens at geometry conversion - not on loading

::

     144 int CSGOptiX::RenderMain() // static
     145 {
     146     SEventConfig::SetRGModeRender();
     147     CSGFoundry* fd = CSGFoundry::Load();
     148     CSGOptiX* cx = CSGOptiX::Create(fd) ;
     149     cx->render();
     150     delete cx ;
     151     return 0 ;
     152 }



What from CSGNode does srpn lack ?
----------------------------------

* boundary - will need to - rejigged Binding.h for this


Can I avoid Binding_alt.h - as Binding.h has no CSGNode ? YES
--------------------------------------------------------------


::


    struct RaygenData
    {
        float placeholder ;
    };

    struct MissData
    {
        float r, g, b;
    };


    struct CustomPrim
    {
        int numNode ;
        int nodeOffset ;
        int globalPrimIdx ;
    };

    struct TriMesh
    {
        unsigned boundary ;
        uint3*  indice ;  // indices of triangle vertices and normal
        float3* vertex ;
        float3* normal ;
        int globalPrimIdx ;
    };


    struct HitGroupData
    {
        union
        {
            CustomPrim prim ;
            TriMesh    mesh ;
        };
    };



Where is CustomPrim populated ?
---------------------------------

* that can work for both RPN and CBT CSGPrim - where is the split ? Just different CSGFoundry ?
* question is where the node come into play - is that just in the kernel ?

::

    0966 #ifdef WITH_SOPTIX_ACCEL
     967 void SBT::createHitgroup()
     968 {
     969     unsigned num_solid = foundry->getNumSolid();
     970     unsigned num_gas = vgas.size();
     971     unsigned tot_rec = getTotalRec();   // corresponds to the total number of enabled Prim in all enabled solids
     972


    1039             for( int k=0 ; k < num_sbt ; k++)
    1040             {
    1041                 unsigned localPrimIdx = trimesh ? j : k ;
    1042                 unsigned globalPrimIdx = primOffset + localPrimIdx ;
    1043                 const CSGPrim* prim = foundry->getPrim( globalPrimIdx );
    1044
    1045                 unsigned globalPrimIdx_1 = prim->globalPrimIdx();
    1046
    1047                 bool same_globalPrimIdx = globalPrimIdx == globalPrimIdx_1 ;
    1048                 LOG_IF(info, !same_globalPrimIdx)
    1049                     << " globalPrimIdx   " << std::setw(5) << globalPrimIdx
    1050                     << " globalPrimIdx_1 " << std::setw(5) << globalPrimIdx_1
    1051                     << " YOU PROBABLY NEED TO RECREATE THE PERSISTED CSGFoundry GEOMETRY "
    1052                     ;
    1053
    1054                 assert( globalPrimIdx == globalPrimIdx_1 );
    1055
    1056                 int boundary = foundry->getPrimBoundary_(prim);
    1057                 assert( boundary > -1 );
    1058
    1059                 //int boundary_0 = prim->boundary();
    1060                 //assert( boundary_0 == boundary );  // NOT-YET NEED TO UPDATE PERSISTED GEOM FIRST
    1061
    1062
    1063                 if( trimesh == false )  // analytic
    1064                 {
    1065                     setPrimData( hg->data.prim, prim );  // copy numNode, nodeOffset from CSGPrim into hg->data
    1066                 }
    1067                 else
    1068                 {
    1069                     setMeshData( hg->data.mesh, cmg, localPrimIdx, boundary, globalPrimIdx );
    1070                 }
    1071





    1194 /**
    1195 SBT::setPrimData
    1196 -----------------
    1197
    1198 Called from SBT::createHitgroup to populate HitGroupData for analytic geometry.
    1199
    1200 **/
    1201
    1202 void SBT::setPrimData( CustomPrim& cp, const CSGPrim* prim )
    1203 {
    1204     cp.numNode = prim->numNode();
    1205     cp.nodeOffset = prim->nodeOffset();
    1206     cp.globalPrimIdx = prim->globalPrimIdx();
    1207 }
    1208
    1209 void SBT::checkPrimData( CustomPrim& cp, const CSGPrim* prim)
    1210 {
    1211     assert( cp.numNode == prim->numNode() );
    1212     assert( cp.nodeOffset == prim->nodeOffset() );
    1213
    1214 }




FIXED : Test FAILs from CSGFoundry rejig for CSGMode
---------------------------------------------------------


::

    FAILS:  14  / 221   :  Fri Dec 11 14:03:09 2026  :  GEOM J26_4_1_opticks_Release_g411
      3  /39  Test #3  : CSGTest.CSGNodeTest                                     ***Failed                      3.29
      4  /39  Test #4  : CSGTest.CSGPrimTest                                     ***Failed                      3.25
      5  /39  Test #5  : CSGTest.CSGPrimSpecTest                                 ***Failed                      3.32
      10 /39  Test #10 : CSGTest.CSGFoundry_addPrimNodes_Test                    ***Failed                      0.14
      17 /39  Test #17 : CSGTest.CSGFoundry_findSolidIdx_Test                    ***Failed                      3.23
      22 /39  Test #22 : CSGTest.CSGFoundry_getFrame_Test                        ***Failed                      3.22
      23 /39  Test #23 : CSGTest.CSGFoundry_getMeshName_Test                     ***Failed                      3.24
      25 /39  Test #25 : CSGTest.CSGFoundryLoadTest                              ***Failed                      3.32
      26 /39  Test #26 : CSGTest.CSGScanTest                                     ***Failed                      3.55
      28 /39  Test #28 : CSGTest.CSGMakerTest                                    ***Failed                      0.16
      33 /39  Test #33 : CSGTest.CSGCopyTest                                     ***Failed                      3.27
      3  /5   Test #3  : CSGOptiXTest.CSGOptiXRenderTest                         ***Failed                      3.56
      1  /2   Test #1  : G4CXTest.G4CXRenderTest                                 ***Failed                      3.62
      2  /2   Test #2  : G4CXTest.G4CXOpticks_setGeometry_Test                   ***Failed                      3.74




