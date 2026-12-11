CSGFoundry_CreateFromSim_Intersect_Test_DEBUG_STACK_how_big_do_the_stacks_need_to_be
=====================================================================================

TODO
----

* once back in GPU measurement context - measure impact of adjusting stack sizes
* revisit theoretical stack estimate with different AI


stackmax over all (two measurments + two Gemini estimates)
------------------------------------------------------------

::

    [stackmax_over_all  a_mis/a_mts/mis/mts   4  4  9  6]   
    [CSGFoundry_CreateFromSim_Intersect_Test


Are mis:15 and mts:4 overkill ?
------------------------------------

* mis:15 is too conservative, mts:4 is too daring


mis:15
----------


csg_isect.h::

    #define CSG_ISECT_SIZE 15

    struct csg_isect
    {
        float4 data[CSG_ISECT_SIZE] ;
        int    side[CSG_ISECT_SIZE] ;
        int curr ;
    #ifdef DEBUG_STACK
        int currmax ;
    #endif
    };



mts:4
-------


csg_span.h::

     26 #ifndef SPAN_STACK_SIZE
     27 #define SPAN_STACK_SIZE 4
     28 #endif
     29
     ..
     46 struct csg_span
     47 {
     48     uint32_t span[SPAN_STACK_SIZE]; // bits [15:0] = int16_t beginIdx, bits [31:16] = int16_t endIdx
     49     float    tmin[SPAN_STACK_SIZE];
     50     int      curr; // -1 when empty
     51 #ifdef DEBUG_STACK
     52     int      currmax ;
     53 #endif
     54 };



Shapes with the largest stack sizes
------------------------------------

::

     idx[191] lvid[275] [F]  [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7904   7904   7904] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  3  2    341     79] tag in LVN[HamamatsuR12860Tail]
     idx[203] lvid[287] [F]  [ F2] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7700   7700   7700] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  3  2    341     79] tag in LVN[NNVTMCPPMTTail]
     idx[224] lvid[464] [F]  [ F5] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4787   4787   4787] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  3  3   1392   1392] tag in LVN[PMT_8inch_inner1_solid]


Increase the stats for those::


    LVN=HamamatsuR12860Tail ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh      ## bowl shape with elegant thin lip
    LVN=NNVTMCPPMTTail      ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh      ## another bowl shape with elegant thin lip
    LVN=PMT_8inch_inner1_solid ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh   ## just looks like a closed sphere slice - why all the stack ?

    idx[  0] lvid[275] [F]  [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[ 788015 788015 788015] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  3  2   8046   6543] tag in LVN[HamamatsuR12860Tail]
    idx[  0] lvid[287] [F]  [ F2] isect(ALT_RPN,ALT_CBT,STD_CBT)[ 769600 769600 769600] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  3  3   6852   6852] tag in LVN[NNVTMCPPMTTail]
    idx[  0] lvid[464] [F]  [ F5] isect(ALT_RPN,ALT_CBT,STD_CBT)[ 478562 478562 478562] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  3  3 114342 114342] tag in LVN[PMT_8inch_inner1_solid]



HamamatsuR12860Tail::

    sn::render mode 4 TYPETAG
                   in

             un                in

       un       cy       in       !cy

    cy    zs          !cy   !zs



NNVTMCPPMTTail::

    sn::desc pid 1482 idx 1482 typecode   2 num_node  11 num_leaf   6 maxdepth  3 is_positive_form Y lvid 287 xform Y tag in
    sn::render mode 4 TYPETAG
                   in

             un                in

       un       cy       in       !cy

    zs    cy          !zs   !cy


PMT_8inch_inner1_solid::

    sn::render mode 4 TYPETAG
                   in

             un       cy

       un       cy

    sp    co










Use CSGRec to determine maximum stack sizes during intersection test
----------------------------------------------------------------------


::

    2026-12-09 15:19:38.000 INFO  [190831] [CSGFoundry_CreateFromSim_Intersect_Test::intersect_all@173] iterating over num_lv=472
     idx[  0] lvid[  0] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   5609   5609   5609] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0      0] tag in LVN[sTopRock_domeAir]
     idx[  1] lvid[  1] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   5590   5590   5590] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0      0] tag un LVN[sTopRock_dome_plusUpper]
     idx[  2] lvid[  2] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[  10000  10000  10000] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[sDomeRockBox]
     idx[  3] lvid[  3] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7868   7868   7868] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0   2060] tag in LVN[PoolCoversub]
     idx[  4] lvid[  4] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[  10000  10000  10000] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[sElecRoom1]
     idx[  5] lvid[  5] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[  10000  10000  10000] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[sElecRoom2]
     idx[  6] lvid[  6] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9456   9456   9456] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[Upper_LS_tube]
     idx[  7] lvid[  7] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9456   9456   9456] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[Upper_Steel_tube]
     idx[  8] lvid[  8] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9456   9456   9456] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[Upper_Chimney]
     idx[  9] lvid[  9] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8401   8401   8401] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[pipeA]
     idx[ 10] lvid[ 10] [F]  [ F9] isect(ALT_RPN,ALT_CBT,STD_CBT)[  10000  10000  10000] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[sBar_0]
     idx[ 11] lvid[ 11] [F]  [ F9] isect(ALT_RPN,ALT_CBT,STD_CBT)[  10000  10000  10000] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[sBar_1]
     idx[ 12] lvid[ 12] [F]  [ F9] isect(ALT_RPN,ALT_CBT,STD_CBT)[  10000  10000  10000] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[sPanelTape]
     idx[ 13] lvid[ 13] [F]  [ F9] isect(ALT_RPN,ALT_CBT,STD_CBT)[  10000  10000  10000] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[sPanel]
     idx[ 14] lvid[ 14] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9998   9998   9998] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[sPlane_0]
     idx[ 15] lvid[ 15] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9998   9998   9998] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[sWall_0]
     idx[ 16] lvid[ 16] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9999   9999   9999] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[sWall_1]
     idx[ 17] lvid[ 17] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9999   9999   9999] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[sPlane_1]
     idx[ 18] lvid[ 18] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[  10000  10000  10000] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[sWall_2]
     idx[ 19] lvid[ 19] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[  10000  10000  10000] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag in LVN[sAirTT]
     idx[ 20] lvid[ 20] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7561   7561   7561] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0    182] tag un LVN[sExpHallPlusER2]
     idx[ 21] lvid[ 21] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8886   8886   8886] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[sExpRockWithMiddle]
     idx[ 22] lvid[ 22] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[  10000  10000  10000] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[sTopRock]
     idx[ 23] lvid[ 23] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9426   9426   9426] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[AirGapWaterDistributorPipe_0]
     idx[ 24] lvid[ 24] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9426   9426   9426] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[AirGapWaterDistributorPipe_1]
     idx[ 25] lvid[ 25] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9426   9426   9426] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[AirGapWaterDistributorPipe_2]
     idx[ 26] lvid[ 26] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8049   8049   8049] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0   2060] tag in LVN[sAirGap]
     idx[ 27] lvid[ 27] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9421   9421   9421] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0    752] tag in LVN[sTyvek_shell]
     idx[ 28] lvid[ 28] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9460   9460   9460] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[WaterDistributorPipePartIII_0]
     idx[ 29] lvid[ 29] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9460   9460   9460] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[WaterDistributorPipePartIII_1]
     idx[ 30] lvid[ 30] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9460   9460   9460] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[WaterDistributorPipePartIII_2]
     idx[ 31] lvid[ 36] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7514   7514   7514] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[LowerWaterDistributorSeg1_First_0]
     idx[ 32] lvid[ 37] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9459   9459   9459] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[LowerWaterDistributorSeg1_Second_0]
     idx[ 33] lvid[ 38] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7514   7514   7514] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[LowerWaterDistributorSeg1_First_1]
     idx[ 34] lvid[ 39] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9459   9459   9459] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[LowerWaterDistributorSeg1_Second_1]
     idx[ 35] lvid[ 40] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7514   7514   7514] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[LowerWaterDistributorSeg1_First_2]
     idx[ 36] lvid[ 41] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9459   9459   9459] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[LowerWaterDistributorSeg1_Second_2]
     idx[ 37] lvid[ 43] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   1715   1715   1715] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      2] tag in LVN[s_EMFsupport_ring1]
     idx[ 38] lvid[ 44] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    970    970    970] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring2]
     idx[ 39] lvid[ 45] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    657    657    657] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring3]
     idx[ 40] lvid[ 46] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    512    512    512] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring4]
     idx[ 41] lvid[ 47] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    403    403    403] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring5]
     idx[ 42] lvid[ 48] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    338    338    338] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring6]
     idx[ 43] lvid[ 49] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    295    295    295] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring7]
     idx[ 44] lvid[ 50] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    268    268    268] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring8]
     idx[ 45] lvid[ 51] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    250    250    250] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring9]
     idx[ 46] lvid[ 52] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    237    237    237] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring10]
     idx[ 47] lvid[ 53] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    228    228    228] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring11]
     idx[ 48] lvid[ 54] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    226    226    226] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring12]
     idx[ 49] lvid[ 55] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    227    227    227] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring13]
     idx[ 50] lvid[ 56] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    236    236    236] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring14]
     idx[ 51] lvid[ 57] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    250    250    250] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring15]
     idx[ 52] lvid[ 58] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    272    272    272] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring16]
     idx[ 53] lvid[ 59] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    293    293    293] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring17]
     idx[ 54] lvid[ 60] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    336    336    336] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring18]
     idx[ 55] lvid[ 61] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    398    398    398] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring19]
     idx[ 56] lvid[ 62] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    499    499    499] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring20]
     idx[ 57] lvid[ 63] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    634    634    634] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring21]
     idx[ 58] lvid[ 64] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    895    895    895] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      1] tag in LVN[s_EMFsupport_ring22]
     idx[ 59] lvid[ 65] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   1627   1627   1627] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      2] tag in LVN[s_EMFsupport_ring23]
     idx[ 60] lvid[ 66] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7398   7398   7398] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[s_EMF_bar_box_810mm]
     idx[ 61] lvid[ 67] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   6683   6683   6683] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[s_EMF_bar_box_920mm]
     idx[ 62] lvid[ 68] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4227   4227   4227] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[s_EMF_bar_box_910mm]
     idx[ 63] lvid[ 69] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   3110   3110   3110] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[s_EMF_bar_box_930mm]
     idx[ 64] lvid[ 70] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   2819   2819   2819] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[s_EMF_bar_box_900mm]
     idx[ 65] lvid[ 71] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   3008   3008   3008] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[s_EMF_bar_box_890mm]
     idx[ 66] lvid[ 72] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   3549   3549   3549] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[s_EMF_bar_box_876mm]
     idx[ 67] lvid[ 73] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4834   4834   4834] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[s_EMF_bar_box_860mm]
     idx[ 68] lvid[ 74] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[  10000  10000  10000] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[s_EMF_bar_box_760mm]
     idx[ 69] lvid[ 75] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8374   8374   8374] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[s_EMF_bar_box_859mm]
     idx[ 70] lvid[ 76] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   2941   2941   2941] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[s_EMF_bar_box_871mm]
     idx[ 71] lvid[ 77] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   3196   3196   3196] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[s_EMF_bar_box_879mm]
     idx[ 72] lvid[ 78] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   3602   3602   3602] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[s_EMF_bar_box_892mm]
     idx[ 73] lvid[ 79] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4405   4405   4405] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[s_EMF_bar_box_830mm]
     idx[ 74] lvid[ 80] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[    169    169    169] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      0] tag in LVN[s_EMFcoil_holder_ring1_seg1]
     idx[ 75] lvid[ 81] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[     84     84     84] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      0] tag in LVN[s_EMFcoil_holder_ring2_seg1]
     idx[ 76] lvid[ 82] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[     60     60     60] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      0] tag in LVN[s_EMFcoil_holder_ring3_seg1]
     idx[ 77] lvid[ 83] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[     46     46     46] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      0] tag in LVN[s_EMFcoil_holder_ring4_seg1]
     idx[ 78] lvid[ 84] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[     34     34     34] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      0] tag in LVN[s_EMFcoil_holder_ring5_seg1]
     idx[ 79] lvid[ 85] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[     31     31     31] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      0] tag in LVN[s_EMFcoil_holder_ring6_seg1]
     idx[ 80] lvid[ 86] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[     29     29     29] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      0] tag in LVN[s_EMFcoil_holder_ring7_seg1]
     idx[ 81] lvid[114] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[     21     21     21] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      0] tag in LVN[s_EMFcoil_holder_ring15_seg1]
     idx[ 82] lvid[119] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[     21     21     21] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      0] tag in LVN[s_EMFcoil_holder_ring17_seg1]
     idx[ 83] lvid[147] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[     34     34     34] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      0] tag in LVN[s_EMFcoil_holder_ring28_seg1]
     idx[ 84] lvid[148] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[     46     46     46] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0      0] tag in LVN[s_EMFcoil_holder_ring29_seg1]
     idx[ 85] lvid[159] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4348   4348   4348] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GZ1.A01_02_FlangeI_Web_FlangeII]
     idx[ 86] lvid[160] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   3733   3733   3733] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GZ1.A02_03_FlangeI_Web_FlangeII]
     idx[ 87] lvid[161] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8585   8585   8585] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GZ1.A03_04_FlangeI_Web_FlangeII]
     idx[ 88] lvid[162] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8585   8585   8585] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GZ1.A04_05_FlangeI_Web_FlangeII]
     idx[ 89] lvid[163] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8585   8585   8585] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GZ1.A05_06_FlangeI_Web_FlangeII]
     idx[ 90] lvid[164] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8585   8585   8585] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GZ1.A06_07_FlangeI_Web_FlangeII]
     idx[ 91] lvid[165] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9677   9677   9677] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GZ1.B01_02_FlangeI_Web_FlangeII]
     idx[ 92] lvid[166] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9669   9669   9669] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GZ1.B02_03_FlangeI_Web_FlangeII]
     idx[ 93] lvid[167] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9664   9664   9664] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GZ1.B03_04_FlangeI_Web_FlangeII]
     idx[ 94] lvid[168] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9664   9664   9664] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GZ1.B04_05_FlangeI_Web_FlangeII]
     idx[ 95] lvid[169] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9664   9664   9664] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GZ1.B05_06_FlangeI_Web_FlangeII]
     idx[ 96] lvid[170] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9664   9664   9664] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GZ1.B06_07_FlangeI_Web_FlangeII]
     idx[ 97] lvid[171] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8239   8239   8239] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[ZC2.A02_B02_FlangeI_Web_FlangeII]
     idx[ 98] lvid[172] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   6652   6652   6652] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[ZC2.A03_B03_FlangeI_Web_FlangeII]
     idx[ 99] lvid[173] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   6531   6531   6531] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[ZC2.A04_B04_FlangeI_Web_FlangeII]
     idx[100] lvid[174] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   6533   6533   6533] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[ZC2.A05_B05_FlangeI_Web_FlangeII]
     idx[101] lvid[175] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   6310   6310   6310] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[ZC2.A06_B06_FlangeI_Web_FlangeII]
     idx[102] lvid[176] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   2991   2991   2991] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[ZC2.A02_B03_FlangeI_Web_FlangeII]
     idx[103] lvid[177] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   1816   1816   1816] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[ZC2.A03_B04_FlangeI_Web_FlangeII]
     idx[104] lvid[178] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   1766   1766   1766] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[ZC2.A04_B05_FlangeI_Web_FlangeII]
     idx[105] lvid[179] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   1727   1727   1727] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[ZC2.A05_B06_FlangeI_Web_FlangeII]
     idx[106] lvid[180] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9925   9925   9925] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[ZC2.B01_B01_FlangeI_Web_FlangeII]
     idx[107] lvid[181] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9925   9925   9925] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[ZC2.B03_B03_FlangeI_Web_FlangeII]
     idx[108] lvid[182] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9925   9925   9925] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  1   3173   3173] tag un LVN[ZC2.B05_B05_FlangeI_Web_FlangeII]
     idx[109] lvid[183] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9918   9918   9918] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[ZC2.A03_A03_FlangeI_Web_FlangeII]
     idx[110] lvid[184] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9918   9918   9918] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[ZC2.A05_A05_FlangeI_Web_FlangeII]
     idx[111] lvid[185] [F]  [F11] isect(ALT_RPN,ALT_CBT,STD_CBT)[   5695   5695   5695] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0     53] tag in LVN[PMT_20inch_edge_solid]
     idx[112] lvid[186] [F]  [F11] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8356   8356   8356] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0     44] tag in LVN[PMT_20inch_plate_solid]
     idx[113] lvid[187] [F]  [F11] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7658   7658   7658] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0    265] tag in LVN[PMT_20inch_tube_solid]
     idx[114] lvid[188] [F]  [F11] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8615   8615   8615] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[PMT_20inch_mcp_solid]
     idx[115] lvid[189] [F]  [F11] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8028   8028   8028] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag zs LVN[PMT_20inch_inner_solid_head]
     idx[116] lvid[190] [F]  [F11] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8027   8027   8027] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag zs LVN[PMT_20inch_pmt_solid_head]
     idx[117] lvid[191] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7461   7461   7461] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[sWaterAttLenMesaureEquipinner]
     idx[118] lvid[192] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7549   7549   7549] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[sWaterAttLenMesaureEquip]
     idx[119] lvid[193] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[  10000  10000  10000] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[sWaterAttLenMeasureEquipShield]
     idx[120] lvid[194] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9448   9448   9448] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[WaterDistributorPipeOuter_0]
     idx[121] lvid[195] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9448   9448   9448] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[WaterDistributorPipeOuter_1]
     idx[122] lvid[196] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9448   9448   9448] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[WaterDistributorPipeOuter_2]
     idx[123] lvid[197] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9451   9451   9451] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[LowerWaterDistributorSeg2_0]
     idx[124] lvid[198] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9451   9451   9451] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[LowerWaterDistributorSeg2_1]
     idx[125] lvid[199] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9451   9451   9451] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[LowerWaterDistributorSeg2_2]
     idx[126] lvid[201] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   5828   5828   5828] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw1.up10_up11_FlangeI_Web_FlangeII]
     idx[127] lvid[202] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   6414   6414   6414] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw1.up09_up10_FlangeI_Web_FlangeII]
     idx[128] lvid[203] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   5469   5469   5469] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw1.up08_up09_FlangeI_Web_FlangeII]
     idx[129] lvid[204] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4865   4865   4865] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw1.up07_up08_FlangeI_Web_FlangeII]
     idx[130] lvid[205] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4581   4581   4581] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw1.up06_up07_FlangeI_Web_FlangeII]
     idx[131] lvid[206] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4487   4487   4487] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw1.up05_up06_FlangeI_Web_FlangeII]
     idx[132] lvid[207] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4538   4538   4538] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw1.up04_up05_FlangeI_Web_FlangeII]
     idx[133] lvid[208] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4798   4798   4798] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw1.up03_up04_FlangeI_Web_FlangeII]
     idx[134] lvid[209] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   5421   5421   5421] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw1.up02_up03_FlangeI_Web_FlangeII]
     idx[135] lvid[210] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   6560   6560   6560] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw1.up01_up02_FlangeI_Web_FlangeII]
     idx[136] lvid[211] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8499   8499   8499] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw2.equ_up01_FlangeI_Web_FlangeII]
     idx[137] lvid[212] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8532   8532   8532] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw2.equ_bt01_FlangeI_Web_FlangeII]
     idx[138] lvid[213] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   6685   6685   6685] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw3.bt01_bt02_FlangeI_Web_FlangeII]
     idx[139] lvid[214] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   5550   5550   5550] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw3.bt02_bt03_FlangeI_Web_FlangeII]
     idx[140] lvid[215] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4866   4866   4866] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw2.bt03_bt04_FlangeI_Web_FlangeII]
     idx[141] lvid[216] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4578   4578   4578] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw2.bt04_bt05_FlangeI_Web_FlangeII]
     idx[142] lvid[217] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4488   4488   4488] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw1.bt05_bt06_FlangeI_Web_FlangeII]
     idx[143] lvid[218] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4601   4601   4601] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw1.bt06_bt07_FlangeI_Web_FlangeII]
     idx[144] lvid[219] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4929   4929   4929] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw1.bt07_bt08_FlangeI_Web_FlangeII]
     idx[145] lvid[220] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   5533   5533   5533] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw1.bt08_bt09_FlangeI_Web_FlangeII]
     idx[146] lvid[221] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   6492   6492   6492] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw1.bt09_bt10_FlangeI_Web_FlangeII]
     idx[147] lvid[222] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   5873   5873   5873] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLw1.bt10_bt11_FlangeI_Web_FlangeII]
     idx[148] lvid[223] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8160   8160   8160] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb3.up11_FlangeI_Web_FlangeII]
     idx[149] lvid[224] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8645   8645   8645] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb4.up10_FlangeI_Web_FlangeII]
     idx[150] lvid[225] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8607   8607   8607] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb3.up09_FlangeI_Web_FlangeII]
     idx[151] lvid[226] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8567   8567   8567] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb2.up08_FlangeI_Web_FlangeII]
     idx[152] lvid[227] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8493   8493   8493] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb2.up07_FlangeI_Web_FlangeII]
     idx[153] lvid[228] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8421   8421   8421] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb2.up06_FlangeI_Web_FlangeII]
     idx[154] lvid[229] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8429   8429   8429] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb1.up05_FlangeI_Web_FlangeII]
     idx[155] lvid[230] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8538   8538   8538] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb1.up04_FlangeI_Web_FlangeII]
     idx[156] lvid[231] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8736   8736   8736] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb1.up03_FlangeI_Web_FlangeII]
     idx[157] lvid[232] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9061   9061   9061] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb1.up02_FlangeI_Web_FlangeII]
     idx[158] lvid[233] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9475   9475   9475] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb1.up01_FlangeI_Web_FlangeII]
     idx[159] lvid[234] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9833   9833   9833] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb2.equ_FlangeI_Web_FlangeII]
     idx[160] lvid[235] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9471   9471   9471] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb2.bt01_FlangeI_Web_FlangeII]
     idx[161] lvid[236] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9078   9078   9078] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb1.bt02_FlangeI_Web_FlangeII]
     idx[162] lvid[237] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8764   8764   8764] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb2.bt03_FlangeI_Web_FlangeII]
     idx[163] lvid[238] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8558   8558   8558] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb2.bt04_FlangeI_Web_FlangeII]
     idx[164] lvid[239] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8402   8402   8402] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb1.bt05_FlangeI_Web_FlangeII]
     idx[165] lvid[240] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8350   8350   8350] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb1.bt06_FlangeI_Web_FlangeII]
     idx[166] lvid[241] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8369   8369   8369] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb1.bt07_FlangeI_Web_FlangeII]
     idx[167] lvid[242] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8469   8469   8469] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb1.bt08_FlangeI_Web_FlangeII]
     idx[168] lvid[243] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8552   8552   8552] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb3.bt09_FlangeI_Web_FlangeII]
     idx[169] lvid[244] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8596   8596   8596] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb3.bt10_FlangeI_Web_FlangeII]
     idx[170] lvid[245] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8130   8130   8130] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[GLb3.bt11_FlangeI_Web_FlangeII]
     idx[171] lvid[248] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9449   9449   9449] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[WaterDistributorPipeInner_0]
     idx[172] lvid[249] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9449   9449   9449] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[WaterDistributorPipeInner_1]
     idx[173] lvid[250] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9449   9449   9449] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[WaterDistributorPipeInner_2]
     idx[174] lvid[251] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9449   9449   9449] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[LowerWaterDistributorSeg3_0]
     idx[175] lvid[252] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9449   9449   9449] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[LowerWaterDistributorSeg3_1]
     idx[176] lvid[253] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9449   9449   9449] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[LowerWaterDistributorSeg3_2]
     idx[177] lvid[259] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7419   7419   7419] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[sTarget_T]
     idx[178] lvid[260] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9401   9401   9401] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0   1993] tag in LVN[sWaterTube]
     idx[179] lvid[261] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7493   7493   7493] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag in LVN[sChimneySteel]
     idx[180] lvid[262] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7454   7454   7454] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[sAcrylic_T]
     idx[181] lvid[263] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7283   7283   7283] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[sBotChimneySSEnclosureLS_PartI_II_III]
     idx[182] lvid[264] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   6781   6781   6781] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  0      0      0] tag un LVN[sBotChimneySSEnclosure_PartI_II_III]
     idx[183] lvid[265] [F]  [F10] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8104   8104   8104] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[sStrut_0]
     idx[184] lvid[266] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   1766   1766   1766] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[sStrut_1]
     idx[185] lvid[267] [F]  [ F6] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7985   7985   7985] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag sp LVN[sStrutBallhead]
     idx[186] lvid[268] [F]  [ F7] isect(ALT_RPN,ALT_CBT,STD_CBT)[   6896   6896   6896] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0    637] tag in LVN[base_steel]
     idx[187] lvid[269] [F]  [ F8] isect(ALT_RPN,ALT_CBT,STD_CBT)[   5225   5225   5225] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0     13] tag un LVN[uni1_0]
     idx[188] lvid[270] [F]  [ F8] isect(ALT_RPN,ALT_CBT,STD_CBT)[   5247   5247   5247] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0     13] tag un LVN[uni1_1]
     idx[189] lvid[271] [F]  [ F8] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7444   7444   7444] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2     40     40] tag in LVN[uni_acrylic1]
     idx[190] lvid[274] [F]  [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8043   8043   8043] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0    269] tag in LVN[HamamatsuR12860sMask]
     idx[191] lvid[275] [F]  [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7904   7904   7904] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  3  2    341     79] tag in LVN[HamamatsuR12860Tail]
     idx[192] lvid[276] [F]  [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7112   7112   7112] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0      2] tag in LVN[HamamatsuR12860_PMT_20inch_plate_solid]
     idx[193] lvid[277] [F]  [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[   5415   5415   5415] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0     40] tag in LVN[HamamatsuR12860_PMT_20inch_outer_edge_solid]
     idx[194] lvid[278] [F]  [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7219   7219   7219] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0    184] tag in LVN[HamamatsuR12860_PMT_20inch_inner_edge_solid]
     idx[195] lvid[279] [F]  [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4070   4070   4070] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0      2] tag in LVN[HamamatsuR12860_PMT_20inch_inner_ring_solid]
     idx[196] lvid[280] [F]  [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7164   7164   7164] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0    184] tag in LVN[HamamatsuR12860_PMT_20inch_dynode_tube_solid]
     idx[197] lvid[281] [F]  [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8382   8382   8382] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[HamamatsuR12860_PMT_20inch_grid_solid]
     idx[198] lvid[282] [F]  [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4989   4989   4989] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0      1] tag in LVN[HamamatsuR12860_PMT_20inch_shield_solid]
     idx[199] lvid[283] [F]  [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8127   8127   8127] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[HamamatsuR12860_PMT_20inch_inner_solid_1_4]
     idx[200] lvid[284] [F]  [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8127   8127   8127] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[HamamatsuR12860_PMT_20inch_pmt_solid_1_4]
     idx[201] lvid[285] [F]  [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8965   8965   8965] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[HamamatsuR12860sMask_virtual]
     idx[202] lvid[286] [F]  [ F2] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8038   8038   8038] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      0    269] tag in LVN[NNVTMCPPMTsMask]
     idx[203] lvid[287] [F]  [ F2] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7700   7700   7700] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  3  2    341     79] tag in LVN[NNVTMCPPMTTail]
     idx[204] lvid[288] [F]  [ F2] isect(ALT_RPN,ALT_CBT,STD_CBT)[   5695   5695   5695] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0     53] tag in LVN[NNVTMCPPMT_PMT_20inch_edge_solid]
     idx[205] lvid[289] [F]  [ F2] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8356   8356   8356] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0     44] tag in LVN[NNVTMCPPMT_PMT_20inch_plate_solid]
     idx[206] lvid[290] [F]  [ F2] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7658   7658   7658] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  1      0    265] tag in LVN[NNVTMCPPMT_PMT_20inch_tube_solid]
     idx[207] lvid[291] [F]  [ F2] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8615   8615   8615] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[NNVTMCPPMT_PMT_20inch_mcp_solid]
     idx[208] lvid[292] [F]  [ F2] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8028   8028   8028] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag zs LVN[NNVTMCPPMT_PMT_20inch_inner_solid_head]
     idx[209] lvid[293] [F]  [ F2] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8027   8027   8027] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag zs LVN[NNVTMCPPMT_PMT_20inch_pmt_solid_head]
     idx[210] lvid[294] [F]  [ F2] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8971   8971   8971] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[NNVTMCPPMTsMask_virtual]
     idx[211] lvid[295] [F]  [ F1] isect(ALT_RPN,ALT_CBT,STD_CBT)[   6922   6922   6922] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag zs LVN[PMT_3inch_inner1_solid_ell_helper]
     idx[212] lvid[296] [F]  [ F1] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8570   8570   8570] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag zs LVN[PMT_3inch_inner2_solid_ell_helper]
     idx[213] lvid[297] [F]  [ F1] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8146   8146   8146] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag zs LVN[PMT_3inch_body_solid_ell_ell_helper]
     idx[214] lvid[298] [F]  [ F1] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9419   9419   9419] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[PMT_3inch_cntr_solid]
     idx[215] lvid[299] [F]  [ F1] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8176   8176   8176] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[PMT_3inch_pmt_solid]
     idx[216] lvid[456] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7753   7753   7753] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[sInnerWater_T]
     idx[217] lvid[457] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7753   7753   7753] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[sInnerReflectorInCD_T]
     idx[218] lvid[458] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7858   7858   7858] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[sOuterWaterInCD_T]
     idx[219] lvid[459] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7858   7858   7858] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[sOuterReflectorInCD_T]
     idx[220] lvid[460] [F]  [ F4] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7947   7947   7947] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  0      0      0] tag in LVN[mask_PMT_20inch_vetosMask]
     idx[221] lvid[461] [F]  [ F4] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7799   7799   7799] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[PMT_20inch_veto_inner_solid_1_2]
     idx[222] lvid[462] [F]  [ F4] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7836   7836   7836] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[PMT_20inch_veto_pmt_solid_1_2]
     idx[223] lvid[463] [F]  [ F4] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9318   9318   9318] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[mask_PMT_20inch_vetosMask_virtual]
     idx[224] lvid[464] [F]  [ F5] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4787   4787   4787] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  3  3   1392   1392] tag in LVN[PMT_8inch_inner1_solid]
     idx[225] lvid[465] [F]  [ F5] isect(ALT_RPN,ALT_CBT,STD_CBT)[   6220   6220   6220] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  2  2      4    697] tag in LVN[PMT_8inch_inner2_solid]
     idx[226] lvid[466] [F]  [ F5] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7295   7295   7295] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[PMT_8inch_body_solid]
     idx[227] lvid[467] [F]  [ F5] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7295   7295   7295] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[PMT_8inch_pmt_solid]
     idx[228] lvid[468] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9422   9422   9422] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[sOuterWaterPool]
     idx[229] lvid[469] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   9422   9422   9422] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag cy LVN[sPoolLining]
     idx[230] lvid[470] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8026   8026   8026] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [  1  0      0      0] tag un LVN[sBottomRock_withLowerRect]
     idx[231] lvid[471] [R]  [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[  10000  10000  10000] diff(ab,bc,ac,abc)[      0      0      0      0] good [Y] CSGRec::max_per_shape [ -1 -1      0      0] tag bo LVN[sWorld]
    [CSGFoundry_CreateFromSim_Intersect_Test
             num_lv[472]





SELECT=mis_exceeds_5 DUMP=1 ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh::


::

    2026-12-10 14:09:18.113 INFO  [336662] [CSGFoundry_CreateFromSim_Intersect_Test::intersect_all@180] iterating over num_lv=472 SELECT [mis_exceeds_5]
     idx[ 20] lvid[ 20] [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7561   7561   7561] diff [     0] good [Y] CSGRec::max_entry a_mis/mts,x_mis/mts [  2  2      0    182] mis/mts  [  7  4] tag un LVN[sExpHallPlusER2] 
     idx[180] lvid[262] [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7454   7454   7454] diff [     0] good [Y] CSGRec::max_entry a_mis/mts,x_mis/mts [  2  1      0      0] mis/mts  [  9  5] tag un LVN[sAcrylic_T] 
     idx[182] lvid[264] [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   6781   6781   6781] diff [     0] good [Y] CSGRec::max_entry a_mis/mts,x_mis/mts [  3  1      0      0] mis/mts  [  7  6] tag un LVN[sBotChimneySSEnclosure_PartI_II_III] 
     idx[183] lvid[265] [F10] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8104   8104   8104] diff [     0] good [Y] CSGRec::max_entry a_mis/mts,x_mis/mts [  2  1      0      0] mis/mts  [  7  4] tag un LVN[sStrut_0] 
     idx[184] lvid[266] [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   1766   1766   1766] diff [     0] good [Y] CSGRec::max_entry a_mis/mts,x_mis/mts [  2  1      0      0] mis/mts  [  7  4] tag un LVN[sStrut_1] 
     idx[191] lvid[275] [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7904   7904   7904] diff [     0] good [Y] CSGRec::max_entry a_mis/mts,x_mis/mts [  4  3    341     79] mis/mts  [  7  6] tag in LVN[HamamatsuR12860Tail] 
     idx[199] lvid[283] [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8127   8127   8127] diff [     0] good [Y] CSGRec::max_entry a_mis/mts,x_mis/mts [  2  1      0      0] mis/mts  [  7  4] tag un LVN[HamamatsuR12860_PMT_20inch_inner_solid_1_4] 
     idx[200] lvid[284] [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[   8127   8127   8127] diff [     0] good [Y] CSGRec::max_entry a_mis/mts,x_mis/mts [  2  1      0      0] mis/mts  [  7  4] tag un LVN[HamamatsuR12860_PMT_20inch_pmt_solid_1_4] 
     idx[203] lvid[287] [ F2] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7700   7700   7700] diff [     0] good [Y] CSGRec::max_entry a_mis/mts,x_mis/mts [  4  3    341     79] mis/mts  [  7  6] tag in LVN[NNVTMCPPMTTail] 
     idx[224] lvid[464] [ F5] isect(ALT_RPN,ALT_CBT,STD_CBT)[   4787   4787   4787] diff [     0] good [Y] CSGRec::max_entry a_mis/mts,x_mis/mts [  4  4   1392   1392] mis/mts  [  7  4] tag in LVN[PMT_8inch_inner1_solid] 
     idx[225] lvid[465] [ F5] isect(ALT_RPN,ALT_CBT,STD_CBT)[   6220   6220   6220] diff [     0] good [Y] CSGRec::max_entry a_mis/mts,x_mis/mts [  3  3      4    697] mis/mts  [  7  4] tag in LVN[PMT_8inch_inner2_solid] 

    sn::desc pid   30 idx   30 typecode   1 num_node   7 num_leaf   4 maxdepth  3 is_positive_form Y lvid  20 xform Y tag un
    sn::render mode 4 TYPETAG
                   un       
                            
             un       bo    
                            
       in       bo          
                            
    bo    !bo               
                            
                            
                            



    sn::desc pid 1321 idx 1321 typecode   1 num_node   9 num_leaf   5 maxdepth  4 is_positive_form Y lvid 262 xform Y tag un
    sn::render mode 4 TYPETAG
                         un       
                                  
                   un       cy    
                                  
             un       cy          
                                  
       un       cy                
                                  
    sp    cy                      
                                  
                                  
                                  



    sn::desc pid 1335 idx 1335 typecode   1 num_node  11 num_leaf   6 maxdepth  3 is_positive_form Y lvid 264 xform Y tag un
    sn::render mode 4 TYPETAG
                   un                   
                                        
             un                un       
                                        
       un       zs       un       cy    
                                        
    cy    cy          cy    co          
                                        
                                        
                                        



    sn::desc pid 1346 idx 1346 typecode   1 num_node   7 num_leaf   4 maxdepth  3 is_positive_form Y lvid 265 xform Y tag un
    sn::render mode 4 TYPETAG
                   un       
                            
             un       cy    
                            
       un       cy          
                            
    cy    cy                
                            
                            
                            



    sn::desc pid 1353 idx 1353 typecode   1 num_node   7 num_leaf   4 maxdepth  3 is_positive_form Y lvid 266 xform Y tag un
    sn::render mode 4 TYPETAG
                   un       
                            
             un       cy    
                            
       un       cy          
                            
    cy    cy                
                            
                            
                            



    sn::desc pid 1426 idx 1426 typecode   2 num_node  11 num_leaf   6 maxdepth  3 is_positive_form Y lvid 275 xform Y tag in
    sn::render mode 4 TYPETAG
                   in                   
                                        
             un                in       
                                        
       un       cy       in       !cy   
                                        
    cy    zs          !cy   !zs         
                                        
                                        
                                        



    sn::desc pid 1456 idx 1456 typecode   1 num_node   7 num_leaf   4 maxdepth  3 is_positive_form Y lvid 283 xform Y tag un
    sn::render mode 4 TYPETAG
                   un       
                            
             un       co    
                            
       un       zs          
                            
    zs    cy                
                            
                            
                            



    sn::desc pid 1463 idx 1463 typecode   1 num_node   7 num_leaf   4 maxdepth  3 is_positive_form Y lvid 284 xform Y tag un
    sn::render mode 4 TYPETAG
                   un       
                            
             un       co    
                            
       un       zs          
                            
    zs    cy                
                            
                            
                            



    sn::desc pid 1482 idx 1482 typecode   2 num_node  11 num_leaf   6 maxdepth  3 is_positive_form Y lvid 287 xform Y tag in
    sn::render mode 4 TYPETAG
                   in                   
                                        
             un                in       
                                        
       un       cy       in       !cy   
                                        
    zs    cy          !zs   !cy         
                                        
                                        
                                        



    sn::desc pid 1699 idx 1699 typecode   2 num_node   7 num_leaf   4 maxdepth  3 is_positive_form Y lvid 464 xform Y tag in
    sn::render mode 4 TYPETAG
                   in       
                            
             un       cy    
                            
       un       cy          
                            
    sp    co                
                            
                            
                            



    sn::desc pid 1706 idx 1706 typecode   2 num_node   7 num_leaf   4 maxdepth  3 is_positive_form Y lvid 465 xform Y tag in
    sn::render mode 4 TYPETAG
                   in       
                            
             un       !cy   
                            
       un       cy          
                            
    sp    co                
                            
                            
                            


    [CSGFoundry_CreateFromSim_Intersect_Test
             num_lv[472]
           LVN_SKIP[-]
                LVN[ALL]
                NUM[10000]
     total_diff_lvs[0]
     total_skip_tri[240]
          DEBUG_ALT[YES]
       DEBUG_RECORD[NO]
        DEBUG_STACK[YES]
    ]CSGFoundry_CreateFromSim_Intersect_Test
    Python 3.13.2 | packaged by Anaconda, Inc. | (main, Feb  6 2025, 18:56:02) [GCC 11.2.0]
    Type 'copyright', 'credits' or 'license' for more information
    IPython 9.1.0 -- An enhanced Interactive Python. Type '?' for help.
    Tip: Run your doctests from within IPython for development and debugging. The special %doctest_mode command toggles a mode where the prompt, output and exceptions display matches as closely as possible that of the default Python interpreter.
    pvplt MODE:2 
    rerun pdb with a specific LVN - not ALL






SELECT=mts_exceeds_5 DUMP=1 ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh::


    2026-12-10 14:12:32.131 INFO  [337111] [CSGFoundry_CreateFromSim_Intersect_Test::intersect_all@180] iterating over num_lv=472 SELECT [mts_exceeds_5]
     idx[182] lvid[264] [ R0] isect(ALT_RPN,ALT_CBT,STD_CBT)[   6781   6781   6781] diff [     0] good [Y] CSGRec::max_entry a_mis/mts,x_mis/mts [  3  1      0      0] mis/mts  [  7  6] tag un LVN[sBotChimneySSEnclosure_PartI_II_III] 
     idx[191] lvid[275] [ F3] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7904   7904   7904] diff [     0] good [Y] CSGRec::max_entry a_mis/mts,x_mis/mts [  4  3    341     79] mis/mts  [  7  6] tag in LVN[HamamatsuR12860Tail] 
     idx[203] lvid[287] [ F2] isect(ALT_RPN,ALT_CBT,STD_CBT)[   7700   7700   7700] diff [     0] good [Y] CSGRec::max_entry a_mis/mts,x_mis/mts [  4  3    341     79] mis/mts  [  7  6] tag in LVN[NNVTMCPPMTTail] 

    sn::desc pid 1335 idx 1335 typecode   1 num_node  11 num_leaf   6 maxdepth  3 is_positive_form Y lvid 264 xform Y tag un
    sn::render mode 4 TYPETAG
                   un                   
                                        
             un                un       
                                        
       un       zs       un       cy    
                                        
    cy    cy          cy    co          
                                        
                                        
                                        



    sn::desc pid 1426 idx 1426 typecode   2 num_node  11 num_leaf   6 maxdepth  3 is_positive_form Y lvid 275 xform Y tag in
    sn::render mode 4 TYPETAG
                   in                   
                                        
             un                in       
                                        
       un       cy       in       !cy   
                                        
    cy    zs          !cy   !zs         
                                        
                                        
                                        



    sn::desc pid 1482 idx 1482 typecode   2 num_node  11 num_leaf   6 maxdepth  3 is_positive_form Y lvid 287 xform Y tag in
    sn::render mode 4 TYPETAG
                   in                   
                                        
             un                in       
                                        
       un       cy       in       !cy   
                                        
    zs    cy          !zs   !cy         
                                        
                                        
                                        


    [CSGFoundry_CreateFromSim_Intersect_Test
             num_lv[472]
           LVN_SKIP[-]
                LVN[ALL]
                NUM[10000]
     total_diff_lvs[0]
     total_skip_tri[240]
          DEBUG_ALT[YES]
       DEBUG_RECORD[NO]
        DEBUG_STACK[YES]
    ]CSGFoundry_CreateFromSim_Intersect_Test
    Python 3.13.2 | packaged by Anaconda, Inc. | (main, Feb  6 2025, 18:56:02) [GCC 11.2.0]
    Type 'copyright', 'credits' or 'license' for more information
    IPython 9.1.0 -- An enhanced Interactive Python. Type '?' for help.
    Tip: You can find how to type a LaTeX symbol by back-completing it, eg `\θ<tab>` will expand to `\theta`.
    pvplt MODE:2 
    rerun pdb with a specific LVN - not ALL





