CSGFoundry_CreateFromSim_CSGPrim_Test_compare_bbox_between_ana_and_tri
========================================================================


Some big bbox diffs between the analytic and triangulated
-----------------------------------------------------------

* the many diffs from T12 tri solid are not surprising

   * the reason things get triangulated is that it uses G4VSolid that are not supported by analytic intersection like phicuts
   * when things like phicut are used - they cut away triangles but not the analytic bbox - so big diffs are to be expected

* big diffs in R0 are more of a concern - they need investigation

   * they can hint at bugs/performance losses


* TODO: compare with elv/emm scan results



::


    [lo] A[blyth@localhost opticks]$ SELECT=mxd100 CSG/tests/CSGFoundry_CreateFromSim_CSGPrim_Test.sh
             BASH_SOURCE : CSG/tests/CSGFoundry_CreateFromSim_CSGPrim_Test.sh
                     bin : CSGFoundry_CreateFromSim_CSGPrim_Test
                    GEOM : J26_4_1_opticks_Release_g411
                    BASE :
                    FOLD : /tmp/blyth/opticks/CSGFoundry_CreateFromSim_CSGPrim_Test
                   check :
                  script :
                    LVID :
                    NDID :
              scsg_level :
    SLOG::EnvLevel adjusting loglevel by envvar   key CSGFoundry level INFO fallback DEBUG upper_level INFO
    2026-12-16 15:54:42.772 INFO  [1267860] [CSGFoundry::CreateFromSim@3269]  OPTICKS_CSG_MODE[RPN]
    2026-12-16 15:54:43.686 FATAL [1267860] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype discontiguous node.lvid 270 name uni1_1 wrpn YES last_added_solid_label F8
    2026-12-16 15:54:43.687 FATAL [1267860] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype discontiguous node.lvid 269 name uni1_0 wrpn YES last_added_solid_label F8
    2026-12-16 15:54:43.706 FATAL [1267860] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 35 name Waterdistributor_1 wrpn YES last_added_solid_label T12
    2026-12-16 15:54:43.706 FATAL [1267860] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 34 name Waterdistributor_0 wrpn YES last_added_solid_label T12
    2026-12-16 15:54:43.706 FATAL [1267860] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 35 name Waterdistributor_1 wrpn YES last_added_solid_label T12
    2026-12-16 15:54:43.707 FATAL [1267860] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 34 name Waterdistributor_0 wrpn YES last_added_solid_label T12
    2026-12-16 15:54:43.707 FATAL [1267860] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 42 name WaterDistributorPartIIIUnion_Seg1 wrpn YES last_added_solid_label T12
    2026-12-16 15:54:43.729 FATAL [1267860] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 247 name Waterdistributor_3 wrpn YES last_added_solid_label T12
    2026-12-16 15:54:43.730 FATAL [1267860] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 246 name Waterdistributor_2 wrpn YES last_added_solid_label T12
    2026-12-16 15:54:43.731 FATAL [1267860] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 247 name Waterdistributor_3 wrpn YES last_added_solid_label T12
    2026-12-16 15:54:43.731 FATAL [1267860] [CSGImport::importNode@685]  NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED  nodetype contiguous node.lvid 246 name Waterdistributor_2 wrpn YES last_added_solid_label T12
    2026-12-16 15:54:43.858 INFO  [1267860] [CSGFoundry::CreateFromSim@3271] ]

     sol   R0 gpi      3 prbb [-35000.000,-54550.000,-14270.000, 41250.000, 54550.000, 59250.000] msbb [-35000.000,-54551.754, 33247.637, 41250.000, 54548.246, 59250.000] mxd  47517.637 lvid   1 sTopRock_dome_plusUpper
     sol   R0 gpi      4 prbb [-25000.000,-26760.000, -4270.000, 31250.000, 26760.000, 49250.000] msbb [-25000.000,-24260.801, 33248.258, 31250.000, 24260.801, 49250.000] mxd  37518.258 lvid   0 sTopRock_domeAir
     sol   R0 gpi      6 prbb [-31250.000,-44550.000, 22250.000, 31250.000, 44550.000, 33250.000] msbb [-24998.420,-44549.660, 22249.658, 31250.000, 44549.539, 33250.000] mxd   6251.580 lvid  20 sExpHallPlusER2

Viz those::

     PIDX=3 ~/o/sysrap/tests/SSceneLoadTest.sh pdb    ## bbox extends a long way below the shape "hangar with wings"
     PIDX=4 ~/o/sysrap/tests/SSceneLoadTest.sh pdb    ## bbox extends a long way below the shape "hangar" - also does not get close to sides
     PIDX=6 ~/o/sysrap/tests/SSceneLoadTest.sh pdb    ## bbox on x-side can be tightened


     sol   R0 gpi    716 prbb [  7005.729,-18202.762,  7739.305, 13748.209,-10362.585, 16076.721] msbb [  7005.729,-17153.340,  8704.770, 13748.209,-11412.006, 15111.257] mxd   1049.422 lvid  80 s_EMFcoil_holder_ring1_seg1
     sol   R0 gpi    717 prbb [  4351.679,-20459.102,  4485.613, 15750.258, -7208.840, 18582.213] msbb [  4351.679,-18682.047,  6120.499, 15750.258, -8985.896, 16947.326] mxd   1777.056 lvid  81 s_EMFcoil_holder_ring2_seg1
     sol   R0 gpi    718 prbb [  1504.211,-22471.393,  1009.186, 17576.354, -3790.752, 20886.572] msbb [  1504.211,-19963.971,  3316.004, 17576.354, -6298.172, 18579.754] mxd   2507.422 lvid  82 s_EMFcoil_holder_ring3_seg1


     PIDX=716 ~/o/sysrap/tests/SSceneLoadTest.sh pdb   ## shape is a complete tilted ring - thats not tight to bbox in Y and Z, X looks tight
     PIDX=717 ~/o/sysrap/tests/SSceneLoadTest.sh pdb   ## shape is a complete tilted ring - thats not tight to bbox in Y and Z, X looks tight
     PIDX=718 ~/o/sysrap/tests/SSceneLoadTest.sh pdb



     sol   R0 gpi    719 prbb [  -613.804,-23696.713, -1567.106, 18720.750, -1225.361, 22345.596] msbb [  -613.804,-20679.457,  1208.759, 18720.750, -4242.617, 19569.730] mxd   3017.256 lvid  83 s_EMFcoil_holder_ring4_seg1
     sol   R0 gpi    720 prbb [ -3217.599,-24893.998, -4723.406, 19884.100,  1954.530, 23848.922] msbb [ -3217.599,-21288.029, -1405.927, 19884.100, -1651.439, 20531.443] mxd   3605.969 lvid  84 s_EMFcoil_holder_ring5_seg1
     sol   R0 gpi    721 prbb [ -5434.063,-25642.469, -7400.655, 20661.090,  4684.263, 24874.314] msbb [ -5434.063,-21568.695, -3652.797, 20661.090,   610.489, 21126.457] mxd   4073.773 lvid  85 s_EMFcoil_holder_ring6_seg1
     sol   R0 gpi    722 prbb [ -7377.692,-26072.682, -9740.386, 21164.271,  7097.083, 25561.072] msbb [ -7377.692,-21616.531, -5640.743, 21164.271,  2640.932, 21461.428] mxd   4456.150 lvid  86 s_EMFcoil_holder_ring7_seg1
     sol   R0 gpi    723 prbb [-17616.281,-23340.303,-21889.561, 19876.359, 20229.570, 24483.098] msbb [-17616.281,-17485.379,-16503.051, 19876.359, 14374.646, 19096.588] mxd   5854.924 lvid 114 s_EMFcoil_holder_ring15_seg1
     sol   R0 gpi    724 prbb [-19229.879,-21360.980,-23749.738, 18453.129, 22430.084, 22858.385] msbb [-19229.879,-15476.307,-18335.859, 18453.129, 16545.412, 17444.506] mxd   5884.674 lvid 119 s_EMFcoil_holder_ring17_seg1
     sol   R0 gpi    725 prbb [-19860.709, -1986.724,-23822.080,  3240.990, 24861.805,  4750.247] msbb [-19860.709,  1619.245,-20504.602,  3240.990, 21255.836,  1432.768] mxd   3605.969 lvid 147 s_EMFcoil_holder_ring28_seg1
     sol   R0 gpi    726 prbb [-18697.361,  1193.167,-22318.756,   637.194, 23664.520,  1593.948] msbb [-18697.361,  4210.423,-19542.891,   637.194, 20647.264, -1181.918] mxd   3017.256 lvid 148 s_EMFcoil_holder_ring29_seg1



     sol  T12 gpi   3249 prbb [ -1225.791, -1225.791, 21070.000,  1225.791,  1225.791, 21540.000] msbb [ -1342.054, -1342.032, 21032.018,  1342.070,  1342.071, 21577.975] mxd    116.281 lvid  35 Waterdistributor_1
     sol  T12 gpi   3250 prbb [ -1219.998, -1219.998, 21070.000,  1219.998,  1219.998, 21540.000] msbb [ -1336.770, -1336.749, 21037.018,  1336.786,  1336.788, 21572.975] mxd    116.789 lvid  34 Waterdistributor_0
     sol  T12 gpi   3251 prbb [ -1225.791, -1225.791,-21547.000,  1225.791,  1225.791,-21077.000] msbb [ -1342.054, -1342.032,-21584.982,  1342.070,  1342.071,-21039.025] mxd    116.281 lvid  35 Waterdistributor_1
     sol  T12 gpi   3252 prbb [ -1219.998, -1219.998,-21547.000,  1219.998,  1219.998,-21077.000] msbb [ -1336.770, -1336.749,-21579.982,  1336.786,  1336.788,-21044.025] mxd    116.789 lvid  34 Waterdistributor_0

     sol  T12 gpi   3254 prbb [ -9119.603,-26268.514,-11830.609, 21465.736,  9275.520, 25998.320] msbb [  3244.047, -1016.655,  2800.334, 21407.594,  4500.217, 21333.295] mxd  25251.859 lvid  87 s_EMFcoil_holder_ring8_seg1
     sol  T12 gpi   3255 prbb [ -9119.603,-26268.514,-11830.609, 21465.736,  9275.520, 25998.320] msbb [ -9119.567,-21493.143, -7357.723, 10423.809, -2647.505, 21344.000] mxd  11923.024 lvid  88 s_EMFcoil_holder_ring8_seg2
     sol  T12 gpi   3256 prbb [ -9119.603,-26268.514,-11830.609, 21465.736,  9275.520, 25998.320] msbb [ 13168.321,-15449.103, -7375.708, 21407.594, -2930.457,   490.607] mxd  25507.713 lvid  89 s_EMFcoil_holder_ring8_seg3
     sol  T12 gpi   3257 prbb [-10686.866,-26261.416,-13704.811, 21592.551, 11251.027, 26219.547] msbb [  2362.200,   390.452,  1737.244, 21531.188,  6210.992, 21295.900] mxd  26651.867 lvid  90 s_EMFcoil_holder_ring9_seg1
     sol  T12 gpi   3258 prbb [-10686.866,-26261.416,-13704.811, 21592.551, 11251.027, 26219.547] msbb [-10686.839,-21221.369, -6726.054,  2666.832, -1332.986, 21307.199] mxd  18925.719 lvid  91 s_EMFcoil_holder_ring9_seg2
     sol  T12 gpi   3259 prbb [-10686.866,-26261.416,-13704.811, 21592.551, 11251.027, 26219.547] msbb [  5719.784,-19227.221, -8981.134,  9911.433,-16920.148, -7995.069] mxd  34214.617 lvid  92 s_EMFcoil_holder_ring9_seg3
     sol  T12 gpi   3260 prbb [-10686.866,-26261.416,-13704.811, 21592.551, 11251.027, 26219.547] msbb [ 12986.970,-14720.548, -8987.323, 16464.438,-11409.420, -8016.225] mxd  34235.773 lvid  93 s_EMFcoil_holder_ring9_seg4
     sol  T12 gpi   3261 prbb [-10686.866,-26261.416,-13704.811, 21592.551, 11251.027, 26219.547] msbb [ 18445.896, -8883.195, -6757.431, 21531.188, -1631.625,  -702.349] mxd  29132.762 lvid  94 s_EMFcoil_holder_ring9_seg5
     sol  T12 gpi   3262 prbb [-12121.985,-26097.066,-15415.431, 21584.301, 13073.307, 26273.838] msbb [-12121.825,-20834.055, -6065.157, 21520.221,  7810.295, 21431.975] mxd   9350.273 lvid  95 s_EMFcoil_holder_ring10_seg1
     sol  T12 gpi   3263 prbb [-12121.985,-26097.066,-15415.431, 21584.301, 13073.307, 26273.838] msbb [  1793.365,-19945.223,-10573.566, 18193.424, -8155.792, -8086.366] mxd  34360.203 lvid  96 s_EMFcoil_holder_ring10_seg2
     sol  T12 gpi   3264 prbb [-12121.985,-26097.066,-15415.431, 21584.301, 13073.307, 26273.838] msbb [ 20056.488, -4960.157, -6108.108, 21520.221,  -379.288, -1839.179] mxd  32178.473 lvid  97 s_EMFcoil_holder_ring10_seg3
     sol  T12 gpi   3265 prbb [-13426.404,-25784.561,-16964.516, 21448.273, 14743.407, 26169.949] msbb [-13426.239,-20338.965, -7876.176, 21381.971,  9297.811, 21160.111] mxd   9088.340 lvid  98 s_EMFcoil_holder_ring11_seg1
     sol  T12 gpi   3266 prbb [-13426.404,-25784.561,-16964.516, 21448.273, 14743.407, 26169.949] msbb [  1873.875,-19131.492,-11222.548,  5543.153,-17545.666, -9822.380] mxd  35992.328 lvid  99 s_EMFcoil_holder_ring11_seg2
     sol  T12 gpi   3267 prbb [-13426.404,-25784.561,-16964.516, 21448.273, 14743.407, 26169.949] msbb [ 15049.017,-10648.411,-11198.713, 17584.449, -7707.364, -9839.378] mxd  36009.328 lvid 100 s_EMFcoil_holder_ring11_seg4
     sol  T12 gpi   3268 prbb [-13426.404,-25784.561,-16964.516, 21448.273, 14743.407, 26169.949] msbb [ 19546.590, -4557.422, -7823.179, 21381.971,   824.115, -2918.416] mxd  32972.992 lvid 101 s_EMFcoil_holder_ring11_seg5
     sol  T12 gpi   3269 prbb [-14627.782,-25352.326,-18386.148, 21209.203, 16293.779, 25938.607] msbb [-14627.611,-19755.240, -6443.161, 21141.068, 10697.803, 20790.424] mxd  11942.987 lvid 102 s_EMFcoil_holder_ring12_seg1
     sol  T12 gpi   3270 prbb [-14627.782,-25352.326,-18386.148, 21209.203, 16293.779, 25938.607] msbb [ -2552.182,-19461.277,-11232.828,  1433.153,-18332.986, -9009.618] mxd  34948.227 lvid 103 s_EMFcoil_holder_ring12_seg2
     sol  T12 gpi   3271 prbb [-14627.782,-25352.326,-18386.148, 21209.203, 16293.779, 25938.607] msbb [  5298.417,-16725.016,-13237.810, 13445.772,-10966.979,-12564.018] mxd  38502.625 lvid 104 s_EMFcoil_holder_ring12_seg3
     sol  T12 gpi   3272 prbb [-14627.782,-25352.326,-18386.148, 21209.203, 16293.779, 25938.607] msbb [ 16793.930, -7318.228,-11373.246, 19257.691, -3633.704, -9052.632] mxd  34991.238 lvid 105 s_EMFcoil_holder_ring12_seg4
     sol  T12 gpi   3273 prbb [-14627.782,-25352.326,-18386.148, 21209.203, 16293.779, 25938.607] msbb [ 20602.615,  -279.134, -6257.521, 21141.068,  1990.107, -3953.073] mxd  35230.398 lvid 106 s_EMFcoil_holder_ring12_seg5
     sol  T12 gpi   3274 prbb [-15721.751,-24795.293,-19674.926, 20862.725, 17719.350, 25574.410] msbb [-15721.738,-19082.297, -8425.432, 20793.168, 12006.540, 20318.646] mxd  11249.494 lvid 107 s_EMFcoil_holder_ring13_seg1
     sol  T12 gpi   3275 prbb [-15721.751,-24795.293,-19674.926, 20862.725, 17719.350, 25574.410] msbb [ -2481.421,-18601.121,-10904.746, -2145.813,-18454.256,-10681.141] mxd  36255.551 lvid 108 s_EMFcoil_holder_ring13_seg2
     sol  T12 gpi   3276 prbb [-15721.751,-24795.293,-19674.926, 20862.725, 17719.350, 25574.410] msbb [  1982.698,-17200.402,-14419.172, 15509.048, -7447.115,-12885.339] mxd  38459.750 lvid 109 s_EMFcoil_holder_ring13_seg3
     sol  T12 gpi   3277 prbb [-15721.751,-24795.293,-19674.926, 20862.725, 17719.350, 25574.410] msbb [ 18083.562, -3907.620,-11053.458, 18301.021, -3625.925,-10851.184] mxd  36425.594 lvid 110 s_EMFcoil_holder_ring13_seg4
     sol  T12 gpi   3278 prbb [-15721.751,-24795.293,-19674.926, 20862.725, 17719.350, 25574.410] msbb [ 19854.561,  -354.546, -8338.542, 20793.168,  3117.103, -4941.259] mxd  35576.312 lvid 111 s_EMFcoil_holder_ring13_seg5
     sol  T12 gpi   3279 prbb [-16712.678,-24118.529,-20836.248, 20413.203, 19025.191, 25082.760] msbb [-16712.502,-17935.980, -5304.008, 20342.619, 13227.800, 19749.277] mxd  15532.240 lvid 112 s_EMFcoil_holder_ring14_seg1
     sol  T12 gpi   3280 prbb [-16712.678,-24118.529,-20836.248, 20413.203, 19025.191, 25082.760] msbb [ -5411.169,-18193.260,-15502.785, 18938.625,  -524.519,-10285.741] mxd  35368.500 lvid 113 s_EMFcoil_holder_ring14_seg2
     sol  T12 gpi   3281 prbb [-18431.688,-22459.596,-22833.779, 19251.320, 21331.469, 23774.342] msbb [-18431.508,-15978.886, -6209.362, 19179.674, 15447.016, 18360.766] mxd  16624.418 lvid 115 s_EMFcoil_holder_ring16_seg1
     sol  T12 gpi   3282 prbb [-18431.688,-22459.596,-22833.779, 19251.320, 21331.469, 23774.342] msbb [-10077.684,-16573.973,-10275.121, -9271.805,-16466.389, -9530.768] mxd  37797.859 lvid 116 s_EMFcoil_holder_ring16_seg2
     sol  T12 gpi   3283 prbb [-18431.688,-22459.596,-22833.779, 19251.320, 21331.469, 23774.342] msbb [ -5359.417,-16195.763,-17420.256, 17047.473,    97.926,-13218.352] mxd  36992.695 lvid 117 s_EMFcoil_holder_ring16_seg3
     sol  T12 gpi   3284 prbb [-18431.688,-22459.596,-22833.779, 19251.320, 21331.469, 23774.342] msbb [ 18535.252,  3637.673,-10330.332, 18839.885,  4477.520, -9536.345] mxd  36966.938 lvid 118 s_EMFcoil_holder_ring16_seg4
     sol  T12 gpi   3285 prbb [-19854.920,-20259.082,-24458.492, 17637.723, 23310.791, 21914.164] msbb [-19854.740,-12949.201, -5254.949, 17380.814, 17456.086, 16527.955] mxd  19203.543 lvid 120 s_EMFcoil_holder_ring18_seg1
     sol  T12 gpi   3286 prbb [-19854.920,-20259.082,-24458.492, 17637.723, 23310.791, 21914.164] msbb [-13656.850,-14325.850,-10682.995,-12102.341,-13995.839, -9020.352] mxd  37306.629 lvid 121 s_EMFcoil_holder_ring18_seg2
     sol  T12 gpi   3287 prbb [-19854.920,-20259.082,-24458.492, 17637.723, 23310.791, 21914.164] msbb [ -8441.683,-14275.233,-19072.303, 16148.565,  3567.811,-13804.028] mxd  35718.191 lvid 122 s_EMFcoil_holder_ring18_seg3
     sol  T12 gpi   3288 prbb [-19854.920,-20259.082,-24458.492, 17637.723, 23310.791, 21914.164] msbb [ 17277.684,  7027.615,-10741.325, 17566.439,  8345.791, -9359.623] mxd  37132.602 lvid 123 s_EMFcoil_holder_ring18_seg4
     sol  T12 gpi   3289 prbb [-20391.764,-19054.703,-25058.154, 16734.119, 24089.018, 20860.854] msbb [-20391.586,-12426.025, -7815.489, 16663.533, 18291.627, 15527.370] mxd  17242.664 lvid 124 s_EMFcoil_holder_ring19_seg1
     sol  T12 gpi   3290 prbb [-20391.764,-19054.703,-25058.154, 16734.119, 24089.018, 20860.854] msbb [-12745.470,-13257.113,-19724.539, 16452.312,  8003.454,-11384.443] mxd  32245.297 lvid 125 s_EMFcoil_holder_ring19_seg2
     sol  T12 gpi   3291 prbb [-20841.283,-17748.861,-25549.805, 15743.191, 24765.781, 19699.529] msbb [-20841.027,-11685.735,-10381.330, 15673.637, 19053.002, 14443.933] mxd  15168.475 lvid 126 s_EMFcoil_holder_ring20_seg1
     sol  T12 gpi   3292 prbb [-20841.283,-17748.861,-25549.805, 15743.191, 24765.781, 19699.529] msbb [-11143.970,-12023.519,-20294.158, 15035.110,  7363.416,-13617.687] mxd  33317.215 lvid 127 s_EMFcoil_holder_ring20_seg2
     sol  T12 gpi   3293 prbb [-21187.762,-16323.290,-25914.002, 14649.223, 25322.816, 18410.752] msbb [-21187.592, -9223.452, -7333.634, 14377.208, 19726.760, 13262.587] mxd  18580.367 lvid 128 s_EMFcoil_holder_ring21_seg2
     sol  T12 gpi   3294 prbb [-21187.762,-16323.290,-25914.002, 14649.223, 25322.816, 18410.752] msbb [-15720.666,-10727.232,-20765.838, 14581.090, 11019.145,-10618.530] mxd  29029.281 lvid 129 s_EMFcoil_holder_ring21_seg3
     sol  T12 gpi   3295 prbb [-21426.344,-14773.589,-26144.785, 13448.333, 25754.379, 16989.680] msbb [-21426.111, -8462.226, -9674.472, 13382.030, 20308.789, 11979.891] mxd  16470.312 lvid 130 s_EMFcoil_holder_ring22_seg1
     sol  T12 gpi   3296 prbb [-21426.344,-14773.589,-26144.785, 13448.333, 25754.379, 16989.680] msbb [-14120.641, -9327.995,-21134.996, 13128.211, 10401.893,-13421.020] mxd  30410.699 lvid 131 s_EMFcoil_holder_ring22_seg2
     sol  T12 gpi   3297 prbb [-21562.373,-13103.488,-26248.676, 12143.914, 26066.885, 15440.595] msbb [ 11959.792, 14727.562,-10123.447, 12079.835, 15069.562, -9689.656] mxd  33522.164 lvid 132 s_EMFcoil_holder_ring23_seg1
     sol  T12 gpi   3298 prbb [-21562.373,-13103.488,-26248.676, 12143.914, 26066.885, 15440.595] msbb [-21562.252, -5297.256, -6225.526, 11178.025, 20803.598, 10598.642] mxd  20023.148 lvid 133 s_EMFcoil_holder_ring23_seg2
     sol  T12 gpi   3299 prbb [-21562.373,-13103.488,-26248.676, 12143.914, 26066.885, 15440.595] msbb [-18082.547, -7840.222,-21406.734, 12079.835, 12614.289, -9630.087] mxd  25070.682 lvid 134 s_EMFcoil_holder_ring23_seg3
     sol  T12 gpi   3300 prbb [-21569.162,-11283.222,-26192.707, 10710.256, 26229.223, 13731.651] msbb [-21569.156, -5088.474, -9978.688, 10553.318, 21189.164,  9094.804] mxd  16214.019 lvid 135 s_EMFcoil_holder_ring24_seg1
     sol  T12 gpi   3301 prbb [-21569.162,-11283.222,-26192.707, 10710.256, 26229.223, 13731.651] msbb [-15916.138, -6243.057,-21269.061, -2338.810, -2766.594,-13256.366] mxd  28995.816 lvid 136 s_EMFcoil_holder_ring24_seg2
     sol  T12 gpi   3302 prbb [-21569.162,-11283.222,-26192.707, 10710.256, 26229.223, 13731.651] msbb [  3313.154,  1300.793,-21280.357, 10648.892, 13346.570,-13190.245] mxd  26921.896 lvid 137 s_EMFcoil_holder_ring24_seg3
     sol  T12 gpi   3303 prbb [-21442.346, -9307.714,-25971.480,  9142.993, 26236.320, 11857.451] msbb [  8705.788, 15944.146,-11340.536,  9084.852, 17301.672, -9462.591] mxd  30148.133 lvid 138 s_EMFcoil_holder_ring25_seg1
     sol  T12 gpi   3304 prbb [-21442.346, -9307.714,-25971.480,  9142.993, 26236.320, 11857.451] msbb [-21442.344, -1245.064, -6091.940,  7596.665, 21461.002,  7464.159] mxd  19879.539 lvid 139 s_EMFcoil_holder_ring25_seg2
     sol  T12 gpi   3305 prbb [-21442.346, -9307.714,-25971.480,  9142.993, 26236.320, 11857.451] msbb [-19120.668, -4532.411,-21306.453, -3220.656, -1234.820, -9532.042] mxd  27471.141 lvid 140 s_EMFcoil_holder_ring25_seg3
     sol  T12 gpi   3306 prbb [-21442.346, -9307.714,-25971.480,  9142.993, 26236.320, 11857.451] msbb [  2131.599,  2615.311,-21317.158,  9084.852, 14030.343,-13650.264] mxd  25507.715 lvid 141 s_EMFcoil_holder_ring25_seg4
     sol  T12 gpi   3307 prbb [-21140.881, -7129.276,-25534.230,  7401.082, 26040.488,  9767.227] msbb [-21140.746, -1285.897,-10223.826,  7063.126, 21584.504,  5667.812] mxd  15310.404 lvid 142 s_EMFcoil_holder_ring26_seg1
     sol  T12 gpi   3308 prbb [-21140.881, -7129.276,-25534.230,  7401.082, 26040.488,  9767.227] msbb [-16515.662, -2673.228,-21434.830,  7346.829, 14650.708,-13670.054] mxd  23437.281 lvid 143 s_EMFcoil_holder_ring26_seg2
     sol  T12 gpi   3309 prbb [-20637.701, -4716.457,-24847.473,  5457.454, 25610.273,  7427.496] msbb [  4673.821, 16824.654,-12366.393,  5407.855, 18859.607, -9365.662] mxd  25311.521 lvid 144 s_EMFcoil_holder_ring27_seg1
     sol  T12 gpi   3310 prbb [-20637.701, -4716.457,-24847.473,  5457.454, 25610.273,  7427.496] msbb [-20637.699,  2976.506, -6608.429,  3476.923, 21536.641,  3679.751] mxd  18239.043 lvid 145 s_EMFcoil_holder_ring27_seg2
     sol  T12 gpi   3311 prbb [-20637.701, -4716.457,-24847.473,  5457.454, 25610.273,  7427.496] msbb [-19416.523,  -642.776,-21099.838,  5407.855, 15197.837, -9317.883] mxd  16745.379 lvid 146 s_EMFcoil_holder_ring27_seg3
     sol  T12 gpi   3312 prbb [-17552.963,  3758.558,-20859.730, -1480.821, 22439.197,  -982.345] msbb [ -3605.052, 17016.521,-13177.586, -1511.349, 19609.482, -8314.273] mxd  13947.910 lvid 149 s_EMFcoil_holder_ring30_seg1
     sol  T12 gpi   3313 prbb [-17552.963,  3758.558,-20859.730, -1480.821, 22439.197,  -982.345] msbb [-17405.568, 10827.334, -6826.093, -4901.773, 19931.834, -3289.026] mxd  14033.637 lvid 150 s_EMFcoil_holder_ring30_seg2
     sol  T12 gpi   3314 prbb [-17552.963,  3758.558,-20859.730, -1480.821, 22439.197,  -982.345] msbb [-17541.969,  6266.019,-18553.016, -1511.349, 16030.311, -8411.812] mxd   7429.467 lvid 151 s_EMFcoil_holder_ring30_seg3
     sol  T12 gpi   3315 prbb [-15726.867,  7176.646,-18555.371, -4328.289, 20426.908, -4458.772] msbb [ -7659.032, 16572.314,-13110.891, -4349.925, 18649.918, -7817.721] mxd   9395.668 lvid 152 s_EMFcoil_holder_ring31_seg1
     sol  T12 gpi   3316 prbb [-15726.867,  7176.646,-18555.371, -4328.289, 20426.908, -4458.772] msbb [-14754.836, 14094.031, -7091.981, -8831.822, 18405.545, -6093.607] mxd  11463.390 lvid 153 s_EMFcoil_holder_ring31_seg2
     sol  T12 gpi   3317 prbb [-15726.867,  7176.646,-18555.371, -4328.289, 20426.908, -4458.772] msbb [-15726.867,  8953.721,-16920.562, -4349.925, 15884.809, -7802.453] mxd   4542.100 lvid 154 s_EMFcoil_holder_ring31_seg3
     sol  T12 gpi   3318 prbb [-13812.143, 10228.927,-16157.891, -6895.016, 18272.031, -7604.453] msbb [ -7196.768, 16122.549,-12583.000, -6947.352, 16553.039,-11928.853] mxd   6615.375 lvid 155 s_EMFcoil_holder_ring32_seg2
     sol  T12 gpi   3319 prbb [-13812.143, 10228.927,-16157.891, -6895.016, 18272.031, -7604.453] msbb [-13812.143, 12319.530,-11247.933, -7483.968, 17195.334, -8594.988] mxd   4909.958 lvid 156 s_EMFcoil_holder_ring32_seg3
     sol  T12 gpi   3320 prbb [-13812.143, 10228.927,-16157.891, -6895.016, 18272.031, -7604.453] msbb [-13538.288, 11594.946,-12570.628,-13180.701, 11956.334,-11916.218] mxd   6315.697 lvid 157 s_EMFcoil_holder_ring32_seg4
     sol  T12 gpi   3321 prbb [-13812.143, 10228.927,-16157.891, -6895.016, 18272.031, -7604.453] msbb [-12716.653, 11305.600,-15167.382, -6908.125, 15519.984,-13240.579] mxd   5636.126 lvid 158 s_EMFcoil_holder_ring32_seg5

     sol  T12 gpi   3323 prbb [ -1225.791, -1225.791, 18596.000,  1225.791,  1225.791, 19066.000] msbb [ -1342.054, -1342.032, 18558.018,  1342.070,  1342.071, 19103.975] mxd    116.281 lvid 247 Waterdistributor_3
     sol  T12 gpi   3324 prbb [ -1219.998, -1219.998, 18596.000,  1219.998,  1219.998, 19066.000] msbb [ -1336.770, -1336.749, 18563.018,  1336.786,  1336.788, 19098.975] mxd    116.789 lvid 246 Waterdistributor_2
     sol  T12 gpi   3325 prbb [ -1225.791, -1225.791,-19073.000,  1225.791,  1225.791,-18603.000] msbb [ -1342.054, -1342.032,-19110.982,  1342.070,  1342.071,-18565.025] mxd    116.281 lvid 247 Waterdistributor_3
     sol  T12 gpi   3326 prbb [ -1219.998, -1219.998,-19073.000,  1219.998,  1219.998,-18603.000] msbb [ -1336.770, -1336.749,-19105.982,  1336.786,  1336.788,-18570.025] mxd    116.789 lvid 246 Waterdistributor_2




Look into the R0 diffs
-------------------------


::


    2026-12-16 16:09:46.455 INFO  [1269862] [CSGFoundry::CreateFromSim@3271] ]
     sol   R0 gpi      3 prbb [-35000.000,-54550.000,-14270.000, 41250.000, 54550.000, 59250.000] msbb [-35000.000,-54551.754, 33247.637, 41250.000, 54548.246, 59250.000] mxd  47517.637 lvid   1 sTopRock_dome_plusUpper

    sn::desc pid    3 idx    3 typecode   1 num_node   5 num_leaf   3 maxdepth  2 is_positive_form Y lvid   1 xform Y tag un
    sn::render mode 4 TYPETAG
             un

       in       bo

    cy    !bo





     sol   R0 gpi      4 prbb [-25000.000,-26760.000, -4270.000, 31250.000, 26760.000, 49250.000] msbb [-25000.000,-24260.801, 33248.258, 31250.000, 24260.801, 49250.000] mxd  37518.258 lvid   0 sTopRock_domeAir

    sn::desc pid    0 idx    0 typecode   2 num_node   3 num_leaf   2 maxdepth  1 is_positive_form Y lvid   0 xform Y tag in
    sn::render mode 4 TYPETAG
       in

    cy    !bo





     sol   R0 gpi      6 prbb [-31250.000,-44550.000, 22250.000, 31250.000, 44550.000, 33250.000] msbb [-24998.420,-44549.660, 22249.658, 31250.000, 44549.539, 33250.000] mxd   6251.580 lvid  20 sExpHallPlusER2

    sn::desc pid   30 idx   30 typecode   1 num_node   7 num_leaf   4 maxdepth  3 is_positive_form Y lvid  20 xform Y tag un
    sn::render mode 4 TYPETAG
                   un

             un       bo

       in       bo

    bo    !bo





     sol   R0 gpi    716 prbb [  7005.729,-18202.762,  7739.305, 13748.209,-10362.585, 16076.721] msbb [  7005.729,-17153.340,  8704.770, 13748.209,-11412.006, 15111.257] mxd   1049.422 lvid  80 s_EMFcoil_holder_ring1_seg1

    sn::desc pid  279 idx  279 typecode   2 num_node   5 num_leaf   3 maxdepth  2 is_positive_form Y lvid  80 xform Y tag in
    sn::render mode 4 TYPETAG
       in

    cy       in

          !cy   !cy





     sol   R0 gpi    717 prbb [  4351.679,-20459.102,  4485.613, 15750.258, -7208.840, 18582.213] msbb [  4351.679,-18682.047,  6120.499, 15750.258, -8985.896, 16947.326] mxd   1777.056 lvid  81 s_EMFcoil_holder_ring2_seg1

    sn::desc pid  284 idx  284 typecode   2 num_node   5 num_leaf   3 maxdepth  2 is_positive_form Y lvid  81 xform Y tag in
    sn::render mode 4 TYPETAG
       in

    cy       in

          !cy   !cy






sTopRock_domeAir
-----------------

::

    A[blyth@localhost issues]$ jgr sTopRock_domeAir
    ./Simulation/DetSimV2/DetSimOptions/src/RockConstruction.cc:    solidTopRock_domeAir = new G4SubtractionSolid("sTopRock_domeAir", solidTopRock_tubAir, solidTopRock_tubAir_sub, 0, trans_tubAir_sub);


 sol   R0 gpi      4 prbb [-25000.000,-26760.000, -4270.000, 31250.000, 26760.000, 49250.000] msbb [-25000.000,-24260.801, 33248.258, 31250.000, 24260.801, 49250.000] mxd  37518.258 lvid   0 sTopRock_domeAir

    sn::desc pid    0 idx    0 typecode   2 num_node   3 num_leaf   2 maxdepth  1 is_positive_form Y lvid   0 xform Y tag in
    sn::render mode 4 TYPETAG
       in

    cy    !bo




    [SSceneLoadTest::findSubMesh LVID 0
    SScene::findSubMesh lvid 0 num_mg 13
    ]SSceneLoadTest::findSubMesh LVID 0 subs.size 1
    [SScene::descSubMesh
    [SMeshGroup::DescSubMesh num_subs 1
       0 : SMesh::descRange   ce [  3125.000,     0.000, 41249.129, 28125.000] bb [-25000.000,-24260.801, 33248.258, 31250.000, 24260.801, 49250.000] lvid   0                      so[sTopRock_domeAir]
    ]SMeshGroup::DescSubMesh
    ]SScene::descSubMesh
    [lo] A[blyth@localhost tests]$




::

    280 void
    281 TopRockConstruction::makeTopRockDomeAirLogical() {
    282     //Dome Air
    283     G4VSolid* solidTopRock_tubAir = new G4Tubs("sTopRock_tubAir", 0, m_expHall_domeRadius, m_expHallXLen_tot/2., 0, 360*deg);
    284     G4VSolid* solidTopRock_tubAir_sub = new G4Box("sTopRock_tubAir_sub", 2 * m_expHall_domeRadius - m_expHall_domeHeight, 2 * m_expHall_domeRadius, m_topRockX);
    285     G4ThreeVector trans_tubAir_sub(m_expHall_domeRadius, 0, 0);
    286     solidTopRock_domeAir = new G4SubtractionSolid("sTopRock_domeAir", solidTopRock_tubAir, solidTopRock_tubAir_sub, 0, trans_tubAir_sub);
    287     logicTopRock_domeAir = new G4LogicalVolume(solidTopRock_domeAir, Air, "lDomeAir", 0, 0, 0);
    288
    289     G4VisAttributes* visatt = new G4VisAttributes(G4Colour(0.9, 0.5, 0.));
    290     // visatt -> SetForceWireframe(true);
    291     visatt -> SetForceAuxEdgeVisible(true);
    292     visatt -> SetForceSolid(true);
    293     logicTopRock_domeAir->SetVisAttributes(visatt);
    294 }













