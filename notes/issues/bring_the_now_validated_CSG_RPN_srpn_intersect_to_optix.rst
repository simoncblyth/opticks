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




scratch check perf in Debug build
-----------------------------------


OPTICKS_CSG_MODE=OLD
~~~~~~~~~~~~~~~~~~~~~~


cxs_min.sh medium_evt::

    2026-12-11 16:00:30.141  141183229 : [/home/blyth/tmp/local/opticks_Debug_g411/bin/cxs_min.sh
    2026-12-11 16:00:31.305 INFO  [573618] [CSGFoundry::CreateFromSim@3239]  OPTICKS_CSG_MODE[OLD]
    2026-12-11 16:00:57.943 INFO  [573618] [CSGOptiX::prepareParamSimulate_SER@1063] [Params_Helper::desc_SER hintMethod : 15 bounceInterval : 1 coherenceHintBits : -1]
    2026-12-11 16:01:17.931  931230853 : ]/home/blyth/tmp/local/opticks_Debug_g411/bin/cxs_min.sh


    sreport.desc_ranges ranges : (7, 5, )
    .sreport.desc_ranges.descTable  ( ta,tb : range begin,end timestamps expressed as seconds from first timestamp, ab: (tb-ta) )
    [NP::descTable_ {ranges} no-DT (7, 5, )
                                                      ta                tb                ab                ia                ib          TS_DELTA
                                upload_geom 1796976033.000020 1796976057.927351          24927331                 2                 3         24.927331                       upload_geom 
                              slice_genstep 1796976057.927650 1796976057.927698                48                 7                 8          0.000048                     slice_genstep 
                       upload genstep slice 1796976057.927705 1796976057.943491             15786                 9                10          0.015786              upload genstep slice 
    ( 0)                     simulate slice 1796976057.943491 1796976077.067882          19124391                10                11         19.124391                    simulate slice 
                             download slice 1796976077.067882 1796976077.426846            358964                11                12          0.358964                    download slice 
                             concat slices  1796976077.426887 1796976077.426908                21                13                14          0.000021                    concat slices  
                               save arrays  1796976077.426924 1796976077.839062            412138                15                32          0.412138                      save arrays  
    num_timestamp 14 auto-offset from tmin 1796976033000020 2026-12-11T16:00:33.000
                                TOTAL: 12578832438720559 12578832483559238          44838679                67                90

     0 :                ta : ta
     1 :                tb : tb
     2 :                ab : ab
     3 :                ia : ia
     4 :                ib : ib

                           upload_geom : CSGOptiX__Create_HEAD:CSGOptiX__Create_TAIL:upload_geom
                         slice_genstep : A000_QSim__simulate_HEAD:A000_QSim__simulate_LBEG:slice_genstep
                  upload genstep slice : A000_QSim__simulate_PRUP:A000_QSim__simulate_PREL:upload genstep slice
                        simulate slice : A000_QSim__simulate_PREL:A000_QSim__simulate_POST:simulate slice
                        download slice : A000_QSim__simulate_POST:A000_QSim__simulate_DOWN:download slice
                        concat slices  : A000_QSim__simulate_LEND:A000_QSim__simulate_PCAT:concat slices # slice=1,max_slot_M=100
                          save arrays  : A000_QSim__simulate_BRES:A000_QSim__simulate_TAIL:save arrays # numGenstepCollected=10,numPhotonCollected=100000000,numHit=21731254
     tmin 1796976033000020 2026-12-11T16:00:33.000





OPTICKS_CSG_MODE=CBT
~~~~~~~~~~~~~~~~~~~~


::

    ]sreport.desc_runprof
    [sreport.desc_ranges ranges : (7, 5, )
    .sreport.desc_ranges.descTable  ( ta,tb : range begin,end timestamps expressed as seconds from first timestamp, ab: (tb-ta) )
    [NP::descTable_ {ranges} no-DT (7, 5, )
                                                      ta                tb                ab                ia                ib          TS_DELTA
                                upload_geom 1796976391.178557 1796976418.332772          27154215                 2                 3         27.154215                       upload_geom 
                              slice_genstep 1796976418.333107 1796976418.333173                66                 7                 8          0.000066                     slice_genstep 
                       upload genstep slice 1796976418.333181 1796976418.348642             15461                 9                10          0.015461              upload genstep slice 
    ( 0)                     simulate slice 1796976418.348642 1796976436.981631          18632989                10                11         18.632989                    simulate slice 
                             download slice 1796976436.981631 1796976437.341980            360349                11                12          0.360349                    download slice 
                             concat slices  1796976437.342020 1796976437.342041                21                13                14          0.000021                    concat slices  
                               save arrays  1796976437.342057 1796976438.072288            730231                15                32          0.730231                      save arrays  
    num_timestamp 14 auto-offset from tmin 1796976391178557 2026-12-11T16:06:31.178
                                TOTAL: 12578834957859195 12578835004752527          46893332                67                90

     0 :                ta : ta
     1 :                tb : tb
     2 :                ab : ab
     3 :                ia : ia


                           upload_geom : CSGOptiX__Create_HEAD:CSGOptiX__Create_TAIL:upload_geom
                         slice_genstep : A000_QSim__simulate_HEAD:A000_QSim__simulate_LBEG:slice_genstep
                  upload genstep slice : A000_QSim__simulate_PRUP:A000_QSim__simulate_PREL:upload genstep slice
                        simulate slice : A000_QSim__simulate_PREL:A000_QSim__simulate_POST:simulate slice
                        download slice : A000_QSim__simulate_POST:A000_QSim__simulate_DOWN:download slice
                        concat slices  : A000_QSim__simulate_LEND:A000_QSim__simulate_PCAT:concat slices # slice=1,max_slot_M=100
                          save arrays  : A000_QSim__simulate_BRES:A000_QSim__simulate_TAIL:save arrays # numGenstepCollected=10,numPhotonCollected=100000000,numHit=21731254
     tmin 1796976391178557 2026-12-11T16:06:31.178
     tmax 1796976438072288 2026-12-11T16:07:18.072
     delt         46893731        46.893731
    ]NP::descTable_ {ranges} (7, 5, )



OPTICKS_CSG_MODE=RPN
~~~~~~~~~~~~~~~~~~~~~


::

    sreport.desc_runprof
    [sreport.desc_ranges ranges : (7, 5, )
    .sreport.desc_ranges.descTable  ( ta,tb : range begin,end timestamps expressed as seconds from first timestamp, ab: (tb-ta) )
    [NP::descTable_ {ranges} no-DT (7, 5, )
                                                      ta                tb                ab                ia                ib          TS_DELTA
                                upload_geom 1796976725.220782 1796976725.565401            344619                 2                 3          0.344619                       upload_geom 
                              slice_genstep 1796976725.565711 1796976725.565778                67                 7                 8          0.000067                     slice_genstep 
                       upload genstep slice 1796976725.565786 1796976725.581310             15524                 9                10          0.015524              upload genstep slice 
    ( 0)                     simulate slice 1796976725.581310 1796976742.379256          16797946                10                11         16.797946                    simulate slice 
                             download slice 1796976742.379256 1796976742.744548            365292                11                12          0.365292                    download slice 
                             concat slices  1796976742.744597 1796976742.744619                22                13                14          0.000022                    concat slices  
                               save arrays  1796976742.744635 1796976743.485373            740738                15                32          0.740738                      save arrays  
    num_timestamp 14 auto-offset from tmin 1796976725220782 2026-12-11T16:12:05.220
                                TOTAL: 12578837129802077 12578837148066285          18264208                67                90

     0 :                ta : ta
     1 :                tb : tb
     2 :                ab : ab
     3 :                ia : ia
     4 :                ib : ib

                           upload_geom : CSGOptiX__Create_HEAD:CSGOptiX__Create_TAIL:upload_geom
                         slice_genstep : A000_QSim__simulate_HEAD:A000_QSim__simulate_LBEG:slice_genstep
                  upload genstep slice : A000_QSim__simulate_PRUP:A000_QSim__simulate_PREL:upload genstep slice
                        simulate slice : A000_QSim__simulate_PREL:A000_QSim__simulate_POST:simulate slice
                        download slice : A000_QSim__simulate_POST:A000_QSim__simulate_DOWN:download slice
                        concat slices  : A000_QSim__simulate_LEND:A000_QSim__simulate_PCAT:concat slices # slice=1,max_slot_M=100
                          save arrays  : A000_QSim__simulate_BRES:A000_QSim__simulate_TAIL:save arrays # numGenstepCollected=10,numPhotonCollected=100000000,numHit=21731254
     tmin 1796976725220782 2026-12-11T16:12:05.220
     tmax 1796976743485373 2026-12-11T16:12:23.485
     delt         18264591        18.264591
    ]NP::descTable_ {ranges} (7, 5, )





