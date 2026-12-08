srpn_traits_intersect_shakedown
================================



After exclude triangulated get the below CBT vs RPN diff
----------------------------------------------------------

* note bc 0 column showing that ALT_CBT and STD_CBT intersects exactly match (changing to Kensler_LUT makes no difference)




::

    ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh



    2026-12-08 15:16:50.317 INFO  [1432] [CSGFoundry_CreateFromSim_Intersect_Test::intersect_all@145] iterating over num_lv=472
    --- lvid[ 43] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     5072     1715     1715] diff(ab,bc,ac,abc)[     3729        0     3729     3729] LVN[s_EMFsupport_ring1] 
    --- lvid[ 44] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4586      970      970] diff(ab,bc,ac,abc)[     3849        0     3849     3849] LVN[s_EMFsupport_ring2] 
    --- lvid[ 45] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4384      657      657] diff(ab,bc,ac,abc)[     3894        0     3894     3894] LVN[s_EMFsupport_ring3] 
    --- lvid[ 46] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4286      512      512] diff(ab,bc,ac,abc)[     3910        0     3910     3910] LVN[s_EMFsupport_ring4] 
    --- lvid[ 47] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4210      403      403] diff(ab,bc,ac,abc)[     3923        0     3923     3923] LVN[s_EMFsupport_ring5] 
    --- lvid[ 48] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4163      338      338] diff(ab,bc,ac,abc)[     3925        0     3925     3925] LVN[s_EMFsupport_ring6] 
    --- lvid[ 49] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4138      295      295] diff(ab,bc,ac,abc)[     3931        0     3931     3931] LVN[s_EMFsupport_ring7] 
    --- lvid[ 50] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4119      268      268] diff(ab,bc,ac,abc)[     3936        0     3936     3936] LVN[s_EMFsupport_ring8] 
    --- lvid[ 51] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4105      250      250] diff(ab,bc,ac,abc)[     3935        0     3935     3935] LVN[s_EMFsupport_ring9] 
    --- lvid[ 52] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4098      237      237] diff(ab,bc,ac,abc)[     3939        0     3939     3939] LVN[s_EMFsupport_ring10] 
    --- lvid[ 53] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4092      228      228] diff(ab,bc,ac,abc)[     3940        0     3940     3940] LVN[s_EMFsupport_ring11] 
    --- lvid[ 54] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4091      226      226] diff(ab,bc,ac,abc)[     3939        0     3939     3939] LVN[s_EMFsupport_ring12] 
    --- lvid[ 55] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4092      227      227] diff(ab,bc,ac,abc)[     3940        0     3940     3940] LVN[s_EMFsupport_ring13] 
    --- lvid[ 56] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4097      236      236] diff(ab,bc,ac,abc)[     3939        0     3939     3939] LVN[s_EMFsupport_ring14] 
    --- lvid[ 57] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4105      250      250] diff(ab,bc,ac,abc)[     3935        0     3935     3935] LVN[s_EMFsupport_ring15] 
    --- lvid[ 58] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4123      272      272] diff(ab,bc,ac,abc)[     3936        0     3936     3936] LVN[s_EMFsupport_ring16] 
    --- lvid[ 59] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4136      293      293] diff(ab,bc,ac,abc)[     3931        0     3931     3931] LVN[s_EMFsupport_ring17] 
    --- lvid[ 60] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4161      336      336] diff(ab,bc,ac,abc)[     3924        0     3924     3924] LVN[s_EMFsupport_ring18] 
    --- lvid[ 61] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4205      398      398] diff(ab,bc,ac,abc)[     3924        0     3924     3924] LVN[s_EMFsupport_ring19] 
    --- lvid[ 62] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4277      499      499] diff(ab,bc,ac,abc)[     3913        0     3913     3913] LVN[s_EMFsupport_ring20] 
    --- lvid[ 63] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4370      634      634] diff(ab,bc,ac,abc)[     3899        0     3899     3899] LVN[s_EMFsupport_ring21] 
    --- lvid[ 64] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4536      895      895] diff(ab,bc,ac,abc)[     3864        0     3864     3864] LVN[s_EMFsupport_ring22] 
    --- lvid[ 65] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     5014     1627     1627] diff(ab,bc,ac,abc)[     3738        0     3738     3738] LVN[s_EMFsupport_ring23] 
    --- lvid[ 80] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     2288      169      169] diff(ab,bc,ac,abc)[     2132        0     2132     2132] LVN[s_EMFcoil_holder_ring1_seg1] 
    --- lvid[ 81] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     2234       84       84] diff(ab,bc,ac,abc)[     2155        0     2155     2155] LVN[s_EMFcoil_holder_ring2_seg1] 
    --- lvid[ 82] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     2222       60       60] diff(ab,bc,ac,abc)[     2165        0     2165     2165] LVN[s_EMFcoil_holder_ring3_seg1] 
    --- lvid[ 83] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     2211       46       46] diff(ab,bc,ac,abc)[     2168        0     2168     2168] LVN[s_EMFcoil_holder_ring4_seg1] 
    --- lvid[ 84] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     2203       34       34] diff(ab,bc,ac,abc)[     2172        0     2172     2172] LVN[s_EMFcoil_holder_ring5_seg1] 
    --- lvid[ 85] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     2202       31       31] diff(ab,bc,ac,abc)[     2174        0     2174     2174] LVN[s_EMFcoil_holder_ring6_seg1] 
    --- lvid[ 86] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     2201       29       29] diff(ab,bc,ac,abc)[     2175        0     2175     2175] LVN[s_EMFcoil_holder_ring7_seg1] 
    --- lvid[114] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     2198       21       21] diff(ab,bc,ac,abc)[     2179        0     2179     2179] LVN[s_EMFcoil_holder_ring15_seg1] 
    --- lvid[119] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     2198       21       21] diff(ab,bc,ac,abc)[     2180        0     2180     2180] LVN[s_EMFcoil_holder_ring17_seg1] 
    --- lvid[147] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     2203       34       34] diff(ab,bc,ac,abc)[     2172        0     2172     2172] LVN[s_EMFcoil_holder_ring28_seg1] 
    --- lvid[148] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     2211       46       46] diff(ab,bc,ac,abc)[     2168        0     2168     2168] LVN[s_EMFcoil_holder_ring29_seg1] 


    --- lvid[268] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     6910     6896     6896] diff(ab,bc,ac,abc)[      333        0      333      333] LVN[base_steel] 
    --- lvid[271] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7444     7444     7444] diff(ab,bc,ac,abc)[        6        0        6        6] LVN[uni_acrylic1] 
    --- lvid[274] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8043     8043     8043] diff(ab,bc,ac,abc)[     2365        0     2365     2365] LVN[HamamatsuR12860sMask] 
    --- lvid[275] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7904     7904     7904] diff(ab,bc,ac,abc)[     3022        0     3022     3022] LVN[HamamatsuR12860Tail] 
    --- lvid[283] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8127     8127     8127] diff(ab,bc,ac,abc)[        1        0        1        1] LVN[HamamatsuR12860_PMT_20inch_inner_solid_1_4] 
    --- lvid[286] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8038     8038     8038] diff(ab,bc,ac,abc)[     2407        0     2407     2407] LVN[NNVTMCPPMTsMask] 
    [CSGFoundry_CreateFromSim_Intersect_Test
             num_lv[472]
           LVN_SKIP[-]
                LVN[ALL]
                NUM[10000]
     total_diff_lvs[40]
     total_skip_tri[240]
    ]CSGFoundry_CreateFromSim_Intersect_Test
    Python 3.13.2 | packaged by Anaconda, Inc. | (main, Feb  6 2025, 18:56:02) [GCC 11.2.0]






s_EMFsupport_ring1 and s_EMFcoil_holder_ring* : very clear RPN vs CBT difference - as if a subtraction not done
------------------------------------------------------------------------------------------------------------------


::

    LVN=s_EMFsupport_ring1     ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh   ## bump up the stats

    LVN=s_EMFsupport_ring1 J=0 ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh pdb
    LVN=s_EMFsupport_ring1 J=1 ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh pdb
    LVN=s_EMFsupport_ring1 J=2 ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh pdb



    LVN=s_EMFcoil_holder_ring1_seg1     ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh     ## bump up the stats

    LVN=s_EMFcoil_holder_ring1_seg1 J=0 ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh pdb
    LVN=s_EMFcoil_holder_ring1_seg1 J=1 ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh pdb
    LVN=s_EMFcoil_holder_ring1_seg1 J=2 ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh pdb





