bring_the_now_validated_CSG_RPN_srpn_intersect_to_optix
=========================================================



TODO : INVESTIGATE THIS NODELIST NOISE - CHECK THE BBOX IN USE
--------------------------------------------------------------

::

    /home/blyth/tmp/local/opticks_Release_g411/bin/cxs_min.sh : run/dbg/ncu : delete prior LOGFILE CSGOptiXSMTest.log
    2026-12-11 17:33:14.776  776919193 : [/home/blyth/tmp/local/opticks_Release_g411/bin/cxs_min.sh
    2026-12-11 17:33:15.516 INFO  [608107] [CSGFoundry::CreateFromSim@3239]  OPTICKS_CSG_MODE[RPN]
    2026-12-11 17:33:15.911 FATAL [608107] [CSGImport::importNode@681]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  for node of type discontiguous nd.lvid 270 node.lvid 270 soname uni1_1 name uni1_1 write_rpn YES
    2026-12-11 17:33:15.911 FATAL [608107] [CSGImport::importNode@681]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  for node of type discontiguous nd.lvid 269 node.lvid 269 soname uni1_0 name uni1_0 write_rpn YES
    2026-12-11 17:33:15.916 FATAL [608107] [CSGImport::importNode@681]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  for node of type contiguous nd.lvid 35 node.lvid 35 soname Waterdistributor_1 name Waterdistributor_1 write_rpn YES
    2026-12-11 17:33:15.916 FATAL [608107] [CSGImport::importNode@681]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  for node of type contiguous nd.lvid 34 node.lvid 34 soname Waterdistributor_0 name Waterdistributor_0 write_rpn YES
    2026-12-11 17:33:15.917 FATAL [608107] [CSGImport::importNode@681]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  for node of type contiguous nd.lvid 35 node.lvid 35 soname Waterdistributor_1 name Waterdistributor_1 write_rpn YES
    2026-12-11 17:33:15.917 FATAL [608107] [CSGImport::importNode@681]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  for node of type contiguous nd.lvid 34 node.lvid 34 soname Waterdistributor_0 name Waterdistributor_0 write_rpn YES
    2026-12-11 17:33:15.917 FATAL [608107] [CSGImport::importNode@681]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  for node of type contiguous nd.lvid 42 node.lvid 42 soname WaterDistributorPartIIIUnion_Seg1 name WaterDistributorPartIIIUnion_Seg1 write_rpn YES
    2026-12-11 17:33:15.924 FATAL [608107] [CSGImport::importNode@681]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  for node of type contiguous nd.lvid 247 node.lvid 247 soname Waterdistributor_3 name Waterdistributor_3 write_rpn YES
    2026-12-11 17:33:15.925 FATAL [608107] [CSGImport::importNode@681]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  for node of type contiguous nd.lvid 246 node.lvid 246 soname Waterdistributor_2 name Waterdistributor_2 write_rpn YES
    2026-12-11 17:33:15.925 FATAL [608107] [CSGImport::importNode@681]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  for node of type contiguous nd.lvid 247 node.lvid 247 soname Waterdistributor_3 name Waterdistributor_3 write_rpn YES
    2026-12-11 17:33:15.926 FATAL [608107] [CSGImport::importNode@681]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  for node of type contiguous nd.lvid 246 node.lvid 246 soname Waterdistributor_2 name Waterdistributor_2 write_rpn YES
    2026-12-11 17:33:20.990 INFO  [608107] [CSGOptiX::prepareParamSimulate_SER@1063] [Params_Helper::desc_SER hintMethod : 15 bounceInterval : 1 coherenceHintBits : -1]
    2026-12-11 17:33:31.544  544450667 : ]/home/blyth/tmp/local/opticks_Release_g411/bin/cxs_min.sh
    /home/blyth/tmp/local/opticks_Release_g411/bin/cxs_min.sh : LOGFILE CSGOptiXSMTest.log in LOGDIR /home/blyth/tmp/opticks/GEOM/J26_4_1_opticks_Release_g411/CSGOptiXSMTest/ALL1_Re


Added current solid label, mostly T12 but uni1_1 uni1_0 are F8::

    2026-12-16 12:14:05.839 INFO  [1229736] [CSGFoundry::CreateFromSim@3239]  OPTICKS_CSG_MODE[RPN]
    2026-12-16 12:14:06.732 FATAL [1229736] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype discontiguous node.lvid 270 name uni1_1 wrpn YES last_added_solid_label F8
    2026-12-16 12:14:06.733 FATAL [1229736] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype discontiguous node.lvid 269 name uni1_0 wrpn YES last_added_solid_label F8
    2026-12-16 12:14:06.751 FATAL [1229736] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 35 name Waterdistributor_1 wrpn YES last_added_solid_label T12
    2026-12-16 12:14:06.751 FATAL [1229736] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 34 name Waterdistributor_0 wrpn YES last_added_solid_label T12
    2026-12-16 12:14:06.752 FATAL [1229736] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 35 name Waterdistributor_1 wrpn YES last_added_solid_label T12
    2026-12-16 12:14:06.752 FATAL [1229736] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 34 name Waterdistributor_0 wrpn YES last_added_solid_label T12
    2026-12-16 12:14:06.752 FATAL [1229736] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 42 name WaterDistributorPartIIIUnion_Seg1 wrpn YES last_added_solid_label T12
    2026-12-16 12:14:06.773 FATAL [1229736] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 247 name Waterdistributor_3 wrpn YES last_added_solid_label T12
    2026-12-16 12:14:06.774 FATAL [1229736] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 246 name Waterdistributor_2 wrpn YES last_added_solid_label T12
    2026-12-16 12:14:06.775 FATAL [1229736] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 247 name Waterdistributor_3 wrpn YES last_added_solid_label T12
    2026-12-16 12:14:06.776 FATAL [1229736] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 246 name Waterdistributor_2 wrpn YES last_added_solid_label T12
    2026-12-16 12:14:06.904 INFO  [1229736] [CSGFoundry::CreateFromSim@3241] ]
     gas_idx  0 A mml                              3070:sWorld mg Y ps.desc SCSGPrimSpec primitiveIndexOffset    0 num_prim 3070 stride_in_bytes    64 device  0
     gas_idx  1 A mml                    5:PMT_3inch_pmt_solid mg Y ps.desc SCSG


NB even with triangulated T12 an overlarge bbox is still a problem.

* HMM: the global bb are going to be enormous ?



Q: Why the CSGImport noise with RPN but not CBT ?
A: Because CBT uses importListnode not the standard importNode for listnode::

    399     for(int i=0 ; i < bn ; i++)
    400     {
    401         int partIdx = i ;
    402         const sn* nd = nds[partIdx];
    403
    404         CSGNode* n = nullptr ;
    405         if(nd && nd->is_listnode())
    406         {
    407             n = importListnode(pr->nodeOffset(), partIdx, node, nd ) ;
    408
    409             int num_sub = nd->child.size() ;
    410             for(int j=0 ; j < num_sub ; j++)
    411             {
    412                 const sn* c = nd->child[j];
    413                 subs.push_back(c);
    414             }
    415             n->setSubNum(num_sub);
    416             n->setSubOffset(sub_offset);
    417             sub_offset += num_sub ;
    418         }
    419         else
    420         {
    421             n = importNode(pr->nodeOffset(), partIdx, node, nd ) ;
    422         }
    423         assert(n);
    424         if(root == nullptr) root = n ;   // first node becomes root
    425
    426         if(!n->is_complemented_primitive()) s_bb::IncludeAABB( bb.data(), n->AABB(), out );
    427     }



TODO : CSGFoundry_CreateFromSim_CSGPrim_Test.sh auto checking of CSGPrim bbox
-------------------------------------------------------------------------------

How to access global triangles and compare to global bbox ?

* follow what SBT::createGAS does




TODO : REVIVE geometry scan ~/o/notes/sop/geometry_scanning_to_check_for_bottlenecks.rst COMPARE CSG MODES
--------------------------------------------------------------------------------------------------------------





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




Only 14 percent between OLD and RPN - with unchanged stack in Debug build::

    16.797946/19.124391

    In [1]: 16.797946/19.124391
    Out[1]: 0.878351943337699

    In [2]: 1./(16.797946/19.124391)
    Out[2]: 1.1384958018081497






Release Build : OPTICKS_CSG_MODE=OLD
--------------------------------------

::

    [sreport.desc_ranges ranges : (7, 5, )
    .sreport.desc_ranges.descTable  ( ta,tb : range begin,end timestamps expressed as seconds from first timestamp, ab: (tb-ta) )
    [NP::descTable_ {ranges} no-DT (7, 5, )
                                                      ta                tb                ab                ia                ib          TS_DELTA
                                upload_geom 1796977763.536381 1796977780.452521          16916140                 2                 3         16.916140                       upload_geom
                              slice_genstep 1796977780.452743 1796977780.452770                27                 7                 8          0.000027                     slice_genstep
                       upload genstep slice 1796977780.452775 1796977780.474773             21998                 9                10          0.021998              upload genstep slice
    ( 0)                     simulate slice 1796977780.474773 1796977792.834383          12359610                10                11         12.359610                    simulate slice
                             download slice 1796977792.834383 1796977793.196968            362585                11                12          0.362585                    download slice
                             concat slices  1796977793.197000 1796977793.197357               357                13                14          0.000357                    concat slices
                               save arrays  1796977793.197372 1796977793.591352            393980                15                32          0.393980                      save arrays
    num_timestamp 14 auto-offset from tmin 1796977763536381 2026-12-11T16:29:23.536
                                TOTAL: 12578844484145427 12578844514200124          30054697                67                90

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
                          save arrays  : A000_QSim__simulate_BRES:A000_QSim__simulate_TAIL:save arrays # numGenstepCollected=10,numPhotonCollected=100000000,numHit=21731473
     tmin 1796977763536381 2026-12-11T16:29:23.536
     tmax 1796977793591352 2026-12-11T16:29:53.591
     delt         30054971        30.054971
    ]NP::descTable_ {ranges} (7, 5, )



Release Build : OPTICKS_CSG_MODE=CBT
--------------------------------------


::

    [sreport.desc_ranges ranges : (7, 5, )
    .sreport.desc_ranges.descTable  ( ta,tb : range begin,end timestamps expressed as seconds from first timestamp, ab: (tb-ta) )
    [NP::descTable_ {ranges} no-DT (7, 5, )
                                                      ta                tb                ab                ia                ib          TS_DELTA
                                upload_geom 1796977897.903175 1796977915.446991          17543816                 2                 3         17.543816                       upload_geom
                              slice_genstep 1796977915.447257 1796977915.447285                28                 7                 8          0.000028                     slice_genstep
                       upload genstep slice 1796977915.447291 1796977915.469344             22053                 9                10          0.022053              upload genstep slice
    ( 0)                     simulate slice 1796977915.469344 1796977927.541149          12071805                10                11         12.071805                    simulate slice
                             download slice 1796977927.541149 1796977927.900771            359622                11                12          0.359622                    download slice
                             concat slices  1796977927.900806 1796977927.900830                24                13                14          0.000024                    concat slices
                               save arrays  1796977927.900845 1796977928.630190            729345                15                32          0.729345                      save arrays
    num_timestamp 14 auto-offset from tmin 1796977897903175 2026-12-11T16:31:37.903
                                TOTAL: 12578845427609867 12578845458336560          30726693                67                90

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
                          save arrays  : A000_QSim__simulate_BRES:A000_QSim__simulate_TAIL:save arrays # numGenstepCollected=10,numPhotonCollected=100000000,numHit=21731473
     tmin 1796977897903175 2026-12-11T16:31:37.903
     tmax 1796977928630190 2026-12-11T16:32:08.630
     delt         30727015        30.727015
    ]NP::descTable_ {ranges} (7, 5, )



Release Build : OPTICKS_CSG_MODE=RPN  : GOOD TO PUSH medium_evt M100 UNDER 10s on RTX 5000
-------------------------------------------------------------------------------------------

::


    [sreport.desc_ranges ranges : (7, 5, )
    .sreport.desc_ranges.descTable  ( ta,tb : range begin,end timestamps expressed as seconds from first timestamp, ab: (tb-ta) )
    [NP::descTable_ {ranges} no-DT (7, 5, )
                                                      ta                tb                ab                ia                ib          TS_DELTA
                                upload_geom 1796977993.341162 1796977993.606300            265138                 2                 3          0.265138                       upload_geom
                              slice_genstep 1796977993.606529 1796977993.606554                25                 7                 8          0.000025                     slice_genstep
                       upload genstep slice 1796977993.606559 1796977993.629385             22826                 9                10          0.022826              upload genstep slice
    ( 0)                     simulate slice 1796977993.629385 1796978003.424311           9794926                10                11          9.794926                    simulate slice
                             download slice 1796978003.424311 1796978003.780478            356167                11                12          0.356167                    download slice
                             concat slices  1796978003.780512 1796978003.780536                24                13                14          0.000024                    concat slices
                               save arrays  1796978003.780549 1796978004.502125            721576                15                32          0.721576                      save arrays
    num_timestamp 14 auto-offset from tmin 1796977993341162 2026-12-11T16:33:13.341
                                TOTAL: 12578845985169007 12578845996329689          11160682                67                90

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
                          save arrays  : A000_QSim__simulate_BRES:A000_QSim__simulate_TAIL:save arrays # numGenstepCollected=10,numPhotonCollected=100000000,numHit=21731473
     tmin 1796977993341162 2026-12-11T16:33:13.341
     tmax 1796978004502125 2026-12-11T16:33:24.502
     delt         11160963        11.160963
    ]NP::descTable_ {ranges} (7, 5, )



::

    In [3]: 12.359610/9.794926
    Out[3]: 1.2618380169487753

    In [4]: 1./(12.359610/9.794926)
    Out[4]: 0.7924947470025349






Lots of stack reduction - didnt move needle much::

    +//#define CSG_ISECT_SIZE 15
    +#define CSG_ISECT_SIZE 4    // try agressively small stack - on edge of what can work for JUNO solids



::

    sreport.desc_ranges.descTable  ( ta,tb : range begin,end timestamps expressed as seconds from first timestamp, ab: (tb-ta) )
    [NP::descTable_ {ranges} no-DT (7, 5, )
                                                      ta                tb                ab                ia                ib          TS_DELTA
                                upload_geom 1796978393.488836 1796978393.726006            237170                 2                 3          0.237170                       upload_geom
                              slice_genstep 1796978393.726244 1796978393.726268                24                 7                 8          0.000024                     slice_genstep
                       upload genstep slice 1796978393.726273 1796978393.749249             22976                 9                10          0.022976              upload genstep slice
    ( 0)                     simulate slice 1796978393.749249 1796978403.396768           9647519                10                11          9.647519                    simulate slice
                             download slice 1796978403.396768 1796978403.754770            358002                11                12          0.358002                    download slice
                             concat slices  1796978403.754804 1796978403.754827                23                13                14          0.000023                    concat slices
                               save arrays  1796978403.754841 1796978404.488265            733424                15                32          0.733424                      save arrays
    num_timestamp 14 auto-offset from tmin 1796978393488836 2026-12-11T16:39:53.488
                                TOTAL: 12578848785597015 12578848796596153          10999138                67                90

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
                          save arrays  : A000_QSim__simulate_BRES:A000_QSim__simulate_TAIL:save arrays # numGenstepCollected=10,numPhotonCollected=100000000,numHit=21731473
     tmin 1796978393488836 2026-12-11T16:39:53.488
     tmax 1796978404488265 2026-12-11T16:40:04.488
     delt         10999429        10.999429
    ]NP::descTable_ {ranges} (7, 5, )

    ]sreport.desc_ranges





Try SER scan to avoid 1st evt effects
--------------------------------------

CSGOptiX_RG.h::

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



::

    OPTICKS_CSG_MODE=OLD cxs_min_ser.sh   ## winner is 14, note 16 is without optixReorder  12.7->21.6

::

    [NP::descTable_ {evsmry} no-DT (17, 9, )
                index         timestamp           genstep            photon               hit            launch         dt_upload       dt_simulate       dt_download          TS_DELTA
                    0 1796979144.737469                 1         100000000          21731473                 1             22082          14487217            358520                 -
                    1 1796979159.992939                 1         100000000          21724850                 1              2898          13919188            357808         15.255470
                    2 1796979174.657066                 1         100000000          21729003                 1              2560          13536450            372672         14.664127
                    3 1796979188.950964                 1         100000000          21726099                 1              2526          13598370            357729         14.293898
                    4 1796979203.283916                 1         100000000          21729685                 1              2575          13528480            356328         14.332952
                    5 1796979217.550196                 1         100000000          21729187                 1              2564          13598885            356996         14.266280
                    6 1796979231.889907                 1         100000000          21728365                 1              2603          14257436            356408         14.339711
                    7 1796979246.880505                 1         100000000          21718575                 1              2564          13890723            355674         14.990598
                    8 1796979261.499788                 1         100000000          21730869                 1              2653          12992382            357906         14.619283
                    9 1796979275.225213                 1         100000000          21728370                 1              2563          12849069            356701         13.725425
                   10 1796979288.806998                 1         100000000          21728703                 1              2480          13583709            357366         13.581785
                   11 1796979303.126835                 1         100000000          21733806                 1              2509          13849866            360305         14.319837
                   12 1796979317.720431                 1         100000000          21731955                 1              2545          12942175            357305         14.593596
                   13 1796979331.393674                 1         100000000          21728814                 1              2493          12898330            355906         13.673243
                   14 1796979345.022863                 1         100000000          21731534                 1              2485          12783776            358041         13.629189
                   15 1796979358.542217                 1         100000000          21722846                 1              2489          12800883            359852         13.519354
                   16 1796979372.084970                 1         100000000          21727574                 1              2568          21586095            356743         13.542753
    num_timestamp 17 auto-offset from tmin 1796979144737469 2026-12-11T16:52:24.737
                  136 30548647421365951                17        1700000000         369381708                17             63157         237103034           6092260




::

    OPTICKS_CSG_MODE=RPN cxs_min_ser.sh   ## winner is 15

    sreport.desc_evsmry evsmry : (17, 9, )
    .sreport.desc_evsmry.descTable  ( evsmry contains counts and times derived from ranges )
    [NP::descTable_ {evsmry} no-DT (17, 9, )
                index         timestamp           genstep            photon               hit            launch         dt_upload       dt_simulate       dt_download          TS_DELTA
                    0 1796979769.413935                 1         100000000          21731473                 1             22863          11529840            360881                 -
                    1 1796979782.044404                 1         100000000          21724850                 1              2898          11202312            364088         12.630469
                    2 1796979794.337917                 1         100000000          21729003                 1              2892          10767669            358439         12.293513
                    3 1796979806.197049                 1         100000000          21726099                 1              2943          10800400            360744         11.859132
                    4 1796979818.080714                 1         100000000          21729685                 1              2893          10687085            359115         11.883665
                    5 1796979832.895281                 1         100000000          21729187                 1              2756          10709333            359941         14.814567
                    6 1796979844.692934                 1         100000000          21728365                 1              4906          11172953            360696         11.797653
                    7 1796979856.936464                 1         100000000          21718575                 1              2916          10877657            358595         12.243530
                    8 1796979868.878583                 1         100000000          21730869                 1              2973          10187322            358404         11.942119
                    9 1796979880.134177                 1         100000000          21728370                 1              2902          10136838            361897         11.255594
                   10 1796979891.330974                 1         100000000          21728703                 1              3006          10777235            359652         11.196797
                   11 1796979903.200757                 1         100000000          21733806                 1              2739          10891963            360389         11.869783
                   12 1796979915.162446                 1         100000000          21731955                 1              2905          10142090            358441         11.961689
                   13 1796979926.376378                 1         100000000          21728814                 1              2871          10124373            358002         11.213932
                   14 1796979937.555934                 1         100000000          21731534                 1              3346          10025773            359367         11.179556
                   15 1796979948.646879                 1         100000000          21722846                 1              2908          10021999            363304         11.090945
                   16 1796979959.752726                 1         100000000          21727574                 1              2755          17049807            360428         11.105847
    num_timestamp 17 auto-offset from tmin 1796979769413935 2026-12-11T17:02:49.413
                  136 30548657735637552                17        1700000000         369381708                17             71472         187104649           6122383

     0 :             index : index
     1 :         timestamp : timestamp



Within Release build - improvement from both SER + RPN more than 2x::

     21.58/10.02  2.153








