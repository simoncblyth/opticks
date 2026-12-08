how_to_configure_geometry_for_tri_not_analytic_intersection
============================================================


Getting a geometry persisted even with issues
----------------------------------------------

When a geometry has something that the Opticks translation
is unable to handle asserts will typically be triggered with errors and backtrace like::

    sn::increase_zmax_ lvid 65 _zmax   37.50 dz    1.00 new_zmax   38.50
    sn::increase_zmax_ lvid 65 _zmax  -33.50 dz    1.00 new_zmax  -32.50
    sn::PhiCut phi0 0.000174533 phi1 6.28301 expect NO  expect_phi YES expect_cross_product NO  cross_product -0.000349066 is_wedge NO  is_pacman YES PACMAN_ALLOWED [sn__PhiCut_PACMAN_ALLOWED] 0
    python: /data1/blyth/local/opticks_Debug/include/SysRap/sn.h:3383: static sn* sn::PhiCut(double, double): Assertion `expect_cross_product' failed.
     *** Break *** abort

    #10 0x00007f2d60c37886 in __assert_fail () from /lib64/libc.so.6
    #11 0x00007f2d2a71e164 in sn::PhiCut (phi0=0.00017453292519943296, phi1=6.2830107742543868) at /data1/blyth/local/opticks_Debug/include/SysRap/sn.h:3369
    #12 0x00007f2d2a739c8a in U4Polycone::init_phicut (this=0x7fffd8c4b0f0) at /data1/blyth/local/opticks_Debug/include/U4/U4Polycone.h:468
    #13 0x00007f2d2a7395f0 in U4Polycone::init (this=0x7fffd8c4b0f0) at /data1/blyth/local/opticks_Debug/include/U4/U4Polycone.h:307
    #14 0x00007f2d2a73938f in U4Polycone::U4Polycone (this=0x7fffd8c4b0f0, polycone_=0xb416300, lvid_=82, depth_=0, level_=-1) at /data1/blyth/local/opticks_Debug/include/U4/U4Polycone.h:252
    #15 0x00007f2d2a738754 in U4Polycone::Convert (polycone=0xb416300, lvid=82, depth=0, level=-1) at /data1/blyth/local/opticks_Debug/include/U4/U4Polycone.h:159
    #16 0x00007f2d2a73d027 in U4Solid::init_Polycone (this=0x7fffd8c4b430) at /data1/blyth/local/opticks_Debug/include/U4/U4Solid.h:887
    #17 0x00007f2d2a73b27e in U4Solid::init_Constituents (this=0x7fffd8c4b430) at /data1/blyth/local/opticks_Debug/include/U4/U4Solid.h:406
    #18 0x00007f2d2a73b12a in U4Solid::init (this=0x7fffd8c4b430) at /data1/blyth/local/opticks_Debug/include/U4/U4Solid.h:381
    #19 0x00007f2d2a73affc in U4Solid::U4Solid (this=0x7fffd8c4b430, solid_=0xb416300, lvid_=82, depth_=0, level_=-1) at /data1/blyth/local/opticks_Debug/include/U4/U4Solid.h:368
    #20 0x00007f2d2a73af08 in U4Solid::Convert (solid=0xb416300, lvid=82, depth=0, level=-1) at /data1/blyth/local/opticks_Debug/include/U4/U4Solid.h:349
    #21 0x00007f2d2a741522 in U4Tree::initSolid (this=0xd8a8200, so=0xb416300, lvid=82) at /data1/blyth/local/opticks_Debug/include/U4/U4Tree.h:713
    #22 0x00007f2d2a74147a in U4Tree::initSolid (this=0xd8a8200, lv=0xb417680) at /data1/blyth/local/opticks_Debug/include/U4/U4Tree.h:681
    #23 0x00007f2d2a741410 in U4Tree::initSolids_r (this=0xd8a8200, pv=0xb416240) at /data1/blyth/local/opticks_Debug/include/U4/U4Tree.h:674
    #24 0x00007f2d2a7413ab in U4Tree::initSolids_r (this=0xd8a8200, pv=0xbe4ce90) at /data1/blyth/local/opticks_Debug/include/U4/U4Tree.h:671
    #25 0x00007f2d2a7413ab in U4Tree::initSolids_r (this=0xd8a8200, pv=0xb421070) at /data1/blyth/local/opticks_Debug/include/U4/U4Tree.h:671
    #26 0x00007f2d2a7413ab in U4Tree::initSolids_r (this=0xd8a8200, pv=0xb4210d0) at /data1/blyth/local/opticks_Debug/include/U4/U4Tree.h:671
    #27 0x00007f2d2a7413ab in U4Tree::initSolids_r (this=0xd8a8200, pv=0xb40e030) at /data1/blyth/local/opticks_Debug/include/U4/U4Tree.h:671
    #28 0x00007f2d2a74111b in U4Tree::initSolids (this=0xd8a8200) at /data1/blyth/local/opticks_Debug/include/U4/U4Tree.h:614
    #29 0x00007f2d2a73f900 in U4Tree::init (this=0xd8a8200) at /data1/blyth/local/opticks_Debug/include/U4/U4Tree.h:299
    #30 0x00007f2d2a73f337 in U4Tree::U4Tree (this=0xd8a8200, st_=0x74a33f0, top_=0xb40e030, sid_=0x0) at /data1/blyth/local/opticks_Debug/include/U4/U4Tree.h:270
    #31 0x00007f2d2a73e860 in U4Tree::Create (st=0x74a33f0, top=0xb40e030, sid=0x0) at /data1/blyth/local/opticks_Debug/include/U4/U4Tree.h:226
    #32 0x00007f2d2a6e4108 in G4CXOpticks::setGeometry (this=0xd8a9040, world=0xb40e030) at /home/blyth/opticks/g4cx/G4CXOpticks.cc:305
    #33 0x00007f2d2a6e2ac1 in G4CXOpticks::SetGeometry (world=0xb40e030) at /home/blyth/opticks/g4cx/G4CXOpticks.cc:79
    #34 0x00007f2d2a6e2d70 in G4CXOpticks::SetGeometry_JUNO (world=0xb40e030, sd=0x7484700, jpmt=0xd516ae0, jlut=0xd58b740) at /home/blyth/opticks/g4cx/G4CXOpticks.cc:117
    #35 0x00007f2d26b42414 in LSExpDetectorConstruction_Opticks::Setup (opticksMode=1, world=0xb40e030, sd=0x7484700, ppd=0x7261670, psd=0x72075b0, pmtscan=0x0) at /home/blyth/junosw/Simulation/DetSimV2/DetSimOptions/src/LSExpDetectorConstruction_Opticks.cc:47
    #36 0x00007f2d26b064a6 in LSExpDetectorConstruction::setupOpticks (this=0xafffee0, world=0xb40e030) at /home/blyth/junosw/Simulation/DetSimV2/DetSimOptions/src/LSExpDetectorConstruction.cc:472
    #37 0x00007f2d26b05d46 in LSExpDetectorConstruction::Construct (this=0xafffee0) at /home/blyth/junosw/Simulation/DetSimV2/DetSimOptions/src/LSExpDetectorConstruction.cc:393
    #38 0x00007f2d2ffb692e in G4RunManager::InitializeGeometry() () from /cvmfs/juno.ihep.ac.cn/el9_amd64_gcc11/Release/J25.7.2/ExternalLibs/Geant4/10.04.p02.juno/lib64/libG4run.so


In order to get the geometry persisted for investigation it will often be necessary to add envvar exclusions that
avoid the triggered asserts and set those envvars in the script that configures the options for geometry conversion
eg Examples/Tutorial/share/opticks_juno.sh with the block::

   ######## CHANGES FOR EMFCoils #########################################
   export OJ_INITIALIZE_TUT_DETSIM_OPTION=--emf-coils-system
   export U4Polycone__ENABLE_PHICUT=1
   export sn__PhiCut_PACMAN_ALLOWED=1
   #######################################################################


Where is the tri/ana decision made ?
--------------------------------------

All solids have triangulated versions created at translation but
configuration is needed to select the use of the triangles. There is
also some automation of switching to tri for solids that contain G4Torus
for example.


triangulation decision at tree level
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

stree.h::

    0649     static void FindForceTriangulateLVID(std::vector<int>& lvid, const std::vector<std::string>& _sonames, const char* _force_triangulate_solid, char delim=','  );
     650     std::string descForceTriangulateLVID() const ;
     651     bool        is_force_triangulate( int lvid ) const ; // HMM: is_manual_triangulate would be better name
     652     bool        is_auto_triangulate( int lvid ) const ;  // WIP: automate decision, avoiding hassle with geometry updates that change/add solid names
     653     bool        is_triangulate(int lvid) const ;  // OR of the above


::

    5260 /**
    5261 stree::is_force_triangulate
    5262 ----------------------------
    5263 **/
    5264
    5265
    5266 inline bool stree::is_force_triangulate( int lvid ) const
    5267 {
    5268     return slist::Contains( force_triangulate_lvid, lvid );
    5269 }
    5270
    5271 /**
    5272 stree::is_auto_triangulate
    5273 ----------------------------
    5274
    5275 WIP: to reproduce the manual list of lvid also need to judge
    5276 based on the CSG complexity, depth etc.. even with supported
    5277 nodes
    5278
    5279 **/
    5280
    5281
    5282 inline bool stree::is_auto_triangulate( int lvid ) const
    5283 {
    5284     const sn* root = sn::GetLVRoot(lvid);
    5285     assert( root );
    5286
    5287     const char* names = "torus,notsupported,cutcylinder,phicut,halfspace" ;
    5288     const char* NAMES = ssys::getenvvar(stree__is_auto_triangulate_NAMES, names);
    5289     std::vector<int> tcq ;
    5290     CSG::TypeCodeVec(tcq, NAMES, ',');
    5291     int minsubdepth = 0;  // 0:entire tree
    5292     int count = root->typecodes_count(tcq, minsubdepth );
    5293     return count > 0 ;
    5294 }
    5295


    5297 /**
    5298 stree::is_triangulate
    5299 ------------------------
    5300
    5301 How the result of stree::is_triangulate is used is spread over
    5302 the geometry handling of sysrap, CSG and CSGOptiX packages.
    5303 Relevant methods/fields include:
    5304
    5305 stree::tri
    5306     vector of snode : subset of nds which are triangulated (currently only global, non-instanced nodes)
    5307     (tri vector is populated by stree::factorize/stree::collectGlobalNodes, based on stree::is_triangulate)
    5308
    5309 stree::rem
    5310     vector of snode : subset of nds which are remainder nodes : left following factorization
    5311     (rem vector is populated by stree::factorize/stree::collectGlobalNodes, based on stree::is_triangulate)
    5312
    5313 stree::get_ridx_type
    5314     returns 'R' 'F' or 'T' (depending on get_num_remainder (always 1), get_num_factor, get_num_triangulated (0 or 1))
    5315
    5316     'R' analytic global solid
    5317     'T' triangulated global solid
    5318     'F' analytic factor solid
    5319     ## NB no 'Q' for triangulated factor solid : NOT YET IMPLEMENTED
    5320
    5321
    5322 void CSGSolid::setIntent(char _intent)
    5323    invoked by the below importers, where _intent is one of::
    5324
    5325 CSGImport::importSolid
    5326 CSGImport::importSolidGlobal
    5327 CSGImport::importSolidFactor
    5328
    5329 CSGFoundry::isSolidTrimesh
    5330    returns true when CSGFoundry::getSolidIntent yields 'T' ... this is
    5331    used extensively by the below CSGOptiX methods to setup the GPU geometry
    5332
    5333 CSGOptiX/SBT::createGAS
    5334    depending on CSGFoundry::isSolidTrimesh switches between the mesh and analytic buildInput
    5335    passed to SOPTIX_Accel::Create
    5336
    5337 CSGOptiX/SBT::createHitgroup
    5338
    5339
    5340 In order to dump the triangulation status, need to dump the compound CSGSolid
    5341
    5342 **/
    5343
    5344
    5345 inline bool stree::is_triangulate( int lvid ) const
    5346 {
    5347     return is_force_triangulate(lvid) || is_auto_triangulate(lvid);
    5348 }



Where is_triangulate is used
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

::

    [lo] A[blyth@localhost opticks]$ opticks-f is_triangulate
    ./sysrap/stree.h:    bool        is_triangulate(int lvid) const ;  // OR of the above
    ./sysrap/stree.h:        bool it = is_triangulate(lvid) ;
    ./sysrap/stree.h:            << " is_triangulate " << ( it ? "YES" : "NO " )
    ./sysrap/stree.h:        bool it = is_triangulate(lvid) ;
    ./sysrap/stree.h:            << " is_triangulate " << ( it ? "YES" : "NO " )
    ./sysrap/stree.h:stree::is_triangulate
    ./sysrap/stree.h:How the result of stree::is_triangulate is used is spread over
    ./sysrap/stree.h:    (tri vector is populated by stree::factorize/stree::collectGlobalNodes, based on stree::is_triangulate)
    ./sysrap/stree.h:    (rem vector is populated by stree::factorize/stree::collectGlobalNodes, based on stree::is_triangulate)
    ./sysrap/stree.h:inline bool stree::is_triangulate( int lvid ) const
    ./sysrap/stree.h:        bool do_triangulate = is_triangulate(nd.lvid) ;



do_triangulate decision dictates how the global (snode)nds[.repeat_index=0] are split into (snode)tri and (snode)rem vectors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

::

    5752 inline void stree::collectGlobalNodes()
    5753 {
    5754     assert( rem.size() == 0u );
    5755     assert( tri.size() == 0u );
    5756
    5757     for(int nidx=0 ; nidx < int(nds.size()) ; nidx++)
    5758     {
    5759         const snode& nd = nds[nidx] ;
    5760         assert( nd.index == nidx );
    5761         bool do_triangulate = is_triangulate(nd.lvid) ;
    5762         bool do_triangulate_non_global = nd.repeat_index > 0 && do_triangulate ;
    5763
    5764         if( do_triangulate_non_global ) std::cerr
    5765             << "stree::collectGlobalNodes"
    5766             << " nidx " << nidx
    5767             << " nd.lvid " << nd.lvid
    5768             << " soname[nd.lvid] " << soname[nd.lvid]
    5769             << " do_triangulate " << ( do_triangulate ? "YES" : "NO " )
    5770             << " do_triangulate_non_global " << ( do_triangulate_non_global ? "YES" : "NO " )
    5771             << "\n"
    5772             ;
    5773
    5774
    5775         if( nd.repeat_index == 0 )
    5776         {
    5777             std::vector<snode>& dst = do_triangulate ? tri : rem  ;
    5778             dst.push_back(nd) ;
    5779         }
    5780         else
    5781         {
    5782
    5783             assert( do_triangulate == false && "triangulate solid is currently only supported for remainder nodes" );
    5784             // HMM: FOR TRI FACTOR NODES NEED TO OPERATE WITH THE SUBTREES : AS ALL OF THE FUTURE CSGSolid
    5785             // HAS TO BE TRI TOGETHER : SO CAN DO NOTHING HERE
    5786         }
    5787     }
    5788     if(level>0) std::cout
    5789        << "stree::collectGlobalNodes "
    5790        << descNodes()
    5791        << descForceTriangulateLVID()
    5792        << std::endl
    5793        ;
    5794 }




















How to inspect triangulation info for a persisted geometry
-----------------------------------------------------------

::

    [lo] A[blyth@localhost SSim]$ GEOM st
    cd /home/blyth/junosw/InstallArea/Release_g411_main/.opticks/GEOM/J26_4_1_opticks_Release_g411/CSGFoundry/SSim/stree


    [lo] A[blyth@localhost stree]$ head -20 desc/solids.txt
    [stree::desc_solids num_soname 472
     lvid   0 is_force_triangulate NO  is_auto_triangulate NO  is_triangulate NO  soname[lvid]                                             sTopRock_domeAir sn::rbrief
      0 : sn::brief tc    2 cm  0 lv   0 xf Y pa N bb N pt N nc  2 dp  0 tg in bb.desc -
      1 : sn::brief tc  105 cm  0 lv   0 xf Y pa Y bb Y pt Y nc  0 dp  1 tg cy bb.desc [-26760.000,-26760.000,-28125.000, 26760.000, 26760.000, 28125.000]
      1 : sn::brief tc  110 cm  1 lv   0 xf Y pa Y bb Y pt Y nc  0 dp  1 tg bo bb.desc [-37520.000,-53520.000,-38125.000, 37520.000, 53520.000, 38125.000]

     lvid   1 is_force_triangulate NO  is_auto_triangulate NO  is_triangulate NO  soname[lvid]                                      sTopRock_dome_plusUpper sn::rbrief
      0 : sn::brief tc    1 cm  0 lv   1 xf Y pa N bb N pt N nc  2 dp  0 tg un bb.desc -
      1 : sn::brief tc    2 cm  0 lv   1 xf Y pa N bb N pt Y nc  2 dp  1 tg in bb.desc -
      2 : sn::brief tc  105 cm  0 lv   1 xf Y pa Y bb Y pt Y nc  0 dp  2 tg cy bb.desc [-36760.000,-36760.000,-38125.000, 36760.000, 36760.000, 38125.000]
      2 : sn::brief tc  110 cm  1 lv   1 xf Y pa Y bb Y pt Y nc  0 dp  2 tg bo bb.desc [-47520.000,-73520.000,-39125.000, 47520.000, 73520.000, 39125.000]
      1 : sn::brief tc  110 cm  0 lv   1 xf Y pa Y bb Y pt Y nc  0 dp  1 tg bo bb.desc [ -2750.000,-54550.000,-15000.000,  2750.000, 54550.000, 15000.000]

     lvid   2 is_force_triangulate NO  is_auto_triangulate NO  is_triangulate NO  soname[lvid]                                                 sDomeRockBox sn::rbrief
      0 : sn::brief tc  110 cm  0 lv   2 xf Y pa Y bb Y pt N nc  0 dp  0 tg bo bb.desc [-38125.000,-34500.000,-13000.000, 38125.000, 34500.000, 13000.000]

     lvid   3 is_force_triangulate NO  is_auto_triangulate NO  is_triangulate NO  soname[lvid]                                                 PoolCoversub sn::rbrief
      0 : sn::brief tc    2 cm  0 lv   3 xf Y pa N bb N pt N nc  2 dp  0 tg in bb.desc -
      1 : sn::brief tc  105 cm  0 lv   3 xf Y pa Y bb Y pt Y nc  0 dp  1 tg cy bb.desc [-21800.000,-21800.000,    -2.000, 21800.000, 21800.000,     2.000]
      1 : sn::brief tc  105 cm  1 lv   3 xf Y pa Y bb Y pt Y nc  0 dp  1 tg cy bb.desc [  -750.000,  -750.000,    -4.000,   750.000,   750.000,     4.000]








