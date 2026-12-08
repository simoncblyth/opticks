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




Notable that both the above prim with issues are right sided trees::

    [lo] A[blyth@localhost opticks]$ LVN=s_EMFsupport_ring1     ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh













    lo] A[blyth@localhost sysrap]$  ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh
             GEOM_METHOD : local sourcing of ~/.opticks/GEOM/GEOM.sh
                    GEOM : J26_4_1_opticks_Release_g411
                 NOXGEOM :
    External_CFBaseFromGEOM : _CFBaseFromGEOM
         _CFBaseFromGEOM :
             BASH_SOURCE : /home/blyth/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh
                     bin : CSGFoundry_CreateFromSim_Intersect_Test
                    GEOM : J26_4_1_opticks_Release_g411
                    BASE :
                    FOLD : /tmp/blyth/opticks/CSGFoundry_CreateFromSim_Intersect_Test
                   check :
                  script : CSGFoundry_CreateFromSim_Intersect_Test.py
                     LVN : s_EMFsupport_ring1
                     NUM : 1000000
                NUM_NOTE :
                     LOG :
              scsg_level :
    [CSGImport::importPrim_RPN dump_LVID:0 dump_LVN:1 node.lvid 43 idx_rc 0 LVID -1 lvn s_EMFsupport_ring1 soname s_EMFsupport_ring1 primIdx 223 nn 5(total nodes)
    [rt.render

    sn::desc pid  150 idx  150 typecode   2 num_node   5 num_leaf   3 maxdepth  2 is_positive_form Y lvid  43 xform Y tag in


    preorder  sn::desc_order [150 151 152 153 154 ]
    inorder   sn::desc_order [151 150 153 152 154 ]
    postorder sn::desc_order [151 153 154 152 150 ]




    sn::desc pid  150 idx  150 typecode   2 num_node   5 num_leaf   3 maxdepth  2 is_positive_form Y lvid  43 xform Y tag in
    sn::render mode 4 TYPETAG
       in

    cy       in

          !cy   !cy


    sn::desc pid  150 idx  150 typecode   2 num_node   5 num_leaf   3 maxdepth  2 is_positive_form Y lvid  43 xform Y tag in
    sn::render mode 5 PID
       150

    151      152

          153   154



    [s_RPN.desc_pri [spri priIdx   223 numNode  5 nodeOffset    253]
    PRIM leaf                  cylinder is_identity_transform    N is_complement            N index                           238  lv 43
    PRIM leaf                  cylinder is_identity_transform    N is_complement            Y index                           239  lv 43
    PRIM leaf                  cylinder is_identity_transform    N is_complement            Y index                           240  lv 43
    OPER oper              intersection left         1 right        1  lv 43
    OPER oper              intersection left         1 right        3  lv 43
    ]s_RPN.desc_pri


    2026-12-08 19:23:11.039 INFO  [48222] [CSGFoundry_CreateFromSim_Intersect_Test::intersect_all@145] iterating over num_lv=472
    --- lvid[ 43] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[   507854   173221   173221] diff(ab,bc,ac,abc)[   372086        0   372086   372086] LVN[s_EMFsupport_ring1]
    [CSGFoundry_CreateFromSim_Intersect_Test
         num_lv[472]
       LVN_SKIP[-]
            LVN[s_EMFsupport_ring1]
            NUM[1000000]
    total_diff_lvs[1]
    total_skip_tri[0]
    ]CSGFoundry_CreateFromSim_Intersect_Test




::

    In [27]: f.base
    Out[27]: '/tmp/blyth/opticks/CSGFoundry_CreateFromSim_Intersect_Test/s_EMFsupport_ring1'

    In [28]: np.all( f.simtrace[:,1] == f.simtrace[:,2] )
    Out[28]: np.True_

    In [29]: np.all( f.simtrace[:,0] == f.simtrace[:,1] )
    Out[29]: np.False_

    In [30]: w = np.where( f.simtrace[:,0] != f.simtrace[:,1] )


    In [32]: w0 = np.unique(w[0])

    In [33]: w0
    Out[33]: array([    83,     91,    104,    125,    130, ..., 999884, 999892, 999905, 999921, 999926], shape=(372086,))



    In [35]: f.simtrace[w0][0]
    Out[35]:
    array([[[    0.   ,     0.   ,    -1.   ,  2640.359],
            [ -976.185,   906.468, 21452.389,     0.   ],
            [  -17.843,  3366.674, 21430.996,     0.   ],
            [   -0.363,    -0.932,     0.008,     0.   ]],

           [[    0.883,     0.47 ,    -0.   ,  4572.31 ],
            [-1677.404,  -893.667, 21468.041,     0.   ],
            [  -17.843,  3366.674, 21430.996,     0.   ],
            [   -0.363,    -0.932,     0.008,     0.   ]],

           [[    0.883,     0.47 ,    -0.   ,  4572.31 ],
            [-1677.404,  -893.667, 21468.041,     0.   ],
            [  -17.843,  3366.674, 21430.996,     0.   ],
            [   -0.363,    -0.932,     0.008,     0.   ]]], dtype=float32)


All discrepant RPN intersect have normals in -Z direction::

    In [36]: f.simtrace[w0,0,0]
    Out[36]:
    array([[   0.   ,    0.   ,   -1.   , 2640.359],
           [   0.   ,    0.   ,   -1.   , 1991.676],
           [   0.   ,    0.   ,   -1.   , 2484.166],
           [   0.   ,    0.   ,   -1.   , 1619.254],
           [   0.   ,    0.   ,   -1.   , 2844.302],
           ...,
           [   0.   ,    0.   ,   -1.   , 1944.043],
           [   0.   ,    0.   ,   -1.   , 1885.534],
           [   0.   ,    0.   ,   -1.   , 3705.448],
           [   0.   ,    0.   ,   -1.   , 2046.068],
           [   0.   ,    0.   ,   -1.   , 3343.584]], shape=(372086, 4), dtype=float32)

    In [37]: np.all(  f.simtrace[w0,0,0,0] == 0. )
    Out[37]: np.True_

    In [38]: np.all(  f.simtrace[w0,0,0,1] == 0. )
    Out[38]: np.True_

    In [39]: np.all(  f.simtrace[w0,0,0,2] == -1. )
    Out[39]: np.True_




uni_acrylic1
-------------

With uni_acrylic1 the discrepant RPN isect almost all have normals in +Z direction::

    In [12]: f.simtrace[w0,0,0,2]
    Out[12]:
    array([1., 1., 1., 1., 1., 1., 1., 0., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.,
           1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.,
           1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.,
           1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.,
           1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.,
           1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 0., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.,
           1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.,
           1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.], dtype=float32)

    In [13]: f.base
    Out[13]: '/tmp/blyth/opticks/CSGFoundry_CreateFromSim_Intersect_Test/uni_acrylic1'





HamamatsuR12860sMask : this one might be explained by coincident face subtraction
-----------------------------------------------------------------------------------

* J=0 ALT_RPN the base is closed but not at a seam around the edge
* J=1 ALT_CBT the base is open

::


    sn::desc pid 1419 idx 1419 typecode   2 num_node   7 num_leaf   4 maxdepth  2 is_positive_form Y lvid 274 xform Y tag in
    sn::render mode 4 TYPETAG
             in

       un          in

    zs    cy    !zs   !cy



    [s_RPN.desc_pri [spri priIdx  3085 numNode  7 nodeOffset  13043]
    PRIM leaf                   zsphere is_identity_transform    N is_complement            N index                          8064  lv 274
    PRIM leaf                  cylinder is_identity_transform    N is_complement            N index                          8065  lv 274
    OPER oper                     union left         1 right        1  lv 274
    PRIM leaf                   zsphere is_identity_transform    N is_complement            Y index                          8066  lv 274
    PRIM leaf                  cylinder is_identity_transform    N is_complement            Y index                          8067  lv 274
    OPER oper              intersection left         1 right        1  lv 274
    OPER oper              intersection left         3 right        3  lv 274
    ]s_RPN.desc_pri


    2026-12-08 19:46:38.130 INFO  [50478] [CSGFoundry_CreateFromSim_Intersect_Test::intersect_all@145] iterating over num_lv=472
    --- lvid[274] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[   805694   805694   805694] diff(ab,bc,ac,abc)[   239462        0   239462   239462] LVN[HamamatsuR12860sMask]
    [CSGFoundry_CreateFromSim_Intersect_Test
             num_lv[472]
           LVN_SKIP[-]
                LVN[HamamatsuR12860sMask]
                NUM[1000000]
     total_diff_lvs[1]
     total_skip_tri[0]
    ]CSGFoundry_CreateFromSim_Intersect_Test



The discrepant RPN isect all have normal in -Z direction::

    In [2]: f.base
    Out[2]: '/tmp/blyth/opticks/CSGFoundry_CreateFromSim_Intersect_Test/HamamatsuR12860sMask'

    In [3]: np.all(f.simtrace[:,1] == f.simtrace[:,2] )
    Out[3]: np.True_

    In [4]: w = np.where(f.simtrace[:,0] != f.simtrace[:,1] )

    In [5]: w
    Out[5]:
    (array([ 16383,  16383,  16383,  16383,  16383, ..., 983168, 983168, 983168, 983168, 983168], shape=(1676234,)),
     array([0, 0, 0, 0, 1, ..., 0, 0, 1, 1, 1], shape=(1676234,)),
     array([0, 1, 2, 3, 0, ..., 2, 3, 0, 1, 2], shape=(1676234,)))

    In [6]: w0 = np.unique(w[0])



    In [8]: f.simtrace[w0,0,0]
    Out[8]:
    array([[  0.   ,   0.   ,  -1.   , 659.057],
           [  0.   ,   0.   ,  -1.   , 524.024],
           [  0.   ,   0.   ,  -1.   , 373.226],
           [  0.   ,   0.   ,  -1.   , 456.028],
           [  0.   ,   0.   ,  -1.   , 301.06 ],
           ...,
           [  0.   ,   0.   ,  -1.   , 321.413],
           [  0.   ,   0.   ,  -1.   , 578.544],
           [  0.   ,   0.   ,  -1.   , 438.496],
           [  0.   ,   0.   ,  -1.   , 359.142],
           [  0.   ,   0.   ,  -1.   , 651.828]], shape=(239462, 4), dtype=float32)

    In [9]: np.all( f.simtrace[w0,0,0,0] == 0. )
    Out[9]: np.True_

    In [10]: np.all( f.simtrace[w0,0,0,1] == 0. )
    Out[10]: np.True_

    In [11]: np.all( f.simtrace[w0,0,0,2] == -1. )
    Out[11]: np.True_



HamamatsuR12860Tail : breakfast bowl : RPN with lid, CBT without lid - again could be coincident face subtraction effect
--------------------------------------------------------------------------------------------------------------------------

Q: is uncoincide running for the alt CSGFoundry ?
A: yes, its done from U4Solid - so happens upstream


::

    sn::render mode 4 TYPETAG
                   in

             un                in

       un       cy       in       !cy

    cy    zs          !cy   !zs



    [s_RPN.desc_pri [spri priIdx  3086 numNode 11 nodeOffset  13050]
    PRIM leaf                  cylinder is_identity_transform    Y is_complement            N index                          8068  lv 275
    PRIM leaf                   zsphere is_identity_transform    N is_complement            N index                          8069  lv 275
    OPER oper                     union left         1 right        1  lv 275
    PRIM leaf                  cylinder is_identity_transform    N is_complement            N index                          8070  lv 275
    OPER oper                     union left         3 right        1  lv 275
    PRIM leaf                  cylinder is_identity_transform    Y is_complement            Y index                          8071  lv 275
    PRIM leaf                   zsphere is_identity_transform    N is_complement            Y index                          8072  lv 275
    OPER oper              intersection left         1 right        1  lv 275
    PRIM leaf                  cylinder is_identity_transform    N is_complement            Y index                          8073  lv 275
    OPER oper              intersection left         3 right        1  lv 275
    OPER oper              intersection left         5 right        5  lv 275
    ]s_RPN.desc_pri




    ]CSGFoundry::desc_findSolidWithPrim numPrim 3650 R 3070 F 176 T 404 R+F+T 3650

    2026-12-08 20:00:06.823 INFO  [51720] [CSGFoundry_CreateFromSim_Intersect_Test::intersect_all@145] iterating over num_lv=472
    --- lvid[275] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[   788015   788015   788015] diff(ab,bc,ac,abc)[   304204        0   304204   304204] LVN[HamamatsuR12860Tail]
    [CSGFoundry_CreateFromSim_Intersect_Test
             num_lv[472]





Discrepants all with normal in +Z direction::


    In [1]: f.base
    Out[1]: '/tmp/blyth/opticks/CSGFoundry_CreateFromSim_Intersect_Test/HamamatsuR12860Tail'

    In [2]: np.all(f.simtrace[:,1] == f.simtrace[:,2] )
    Out[2]: np.True_

    In [3]: w = np.where(f.simtrace[:,0] != f.simtrace[:,1] )

    In [4]: w0 = np.unique(w[0])

    In [5]: f.simtrace[w0,0,0]
    Out[5]:
    array([[  0.   ,   0.   ,   1.   , 353.825],
           [  0.   ,   0.   ,   1.   , 442.244],
           [  0.   ,   0.   ,   1.   , 245.116],
           [  0.   ,   0.   ,   1.   , 390.638],
           [  0.   ,   0.   ,   1.   , 482.488],
           ...,
           [  0.   ,   0.   ,   1.   , 401.083],
           [  0.   ,   0.   ,   1.   , 295.732],
           [  0.   ,   0.   ,   1.   , 330.56 ],
           [  0.   ,   0.   ,   1.   , 274.06 ],
           [  0.   ,   0.   ,   1.   , 458.989]], shape=(304204, 4), dtype=float32)

    In [10]: np.all( f.simtrace[w0,0,0,:3] == [0.,0.,1.] )
    Out[10]: np.True_





HamamatsuR12860_PMT_20inch_inner_solid_1_4 - no viz diff
--------------------------------------------------------------



::


    sn::render mode 4 TYPETAG
                   un

             un       co

       un       zs

    zs    cy



    [s_RPN.desc_pri [spri priIdx  3088 numNode  7 nodeOffset  13068]
    PRIM leaf                   zsphere is_identity_transform    N is_complement            N index                          8078  lv 283
    PRIM leaf                  cylinder is_identity_transform    N is_complement            N index                          8079  lv 283
    OPER oper                     union left         1 right        1  lv 283
    PRIM leaf                   zsphere is_identity_transform    N is_complement            N index                          8080  lv 283
    OPER oper                     union left         3 right        1  lv 283
    PRIM leaf                      cone is_identity_transform    N is_complement            N index                          8081  lv 283
    OPER oper                     union left         5 right        1  lv 283
    ]s_RPN.desc_pri


    2026-12-08 20:11:29.773 INFO  [52794] [CSGFoundry_CreateFromSim_Intersect_Test::intersect_all@145] iterating over num_lv=472
    --- lvid[283] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[   808960   808960   808960] diff(ab,bc,ac,abc)[       39        0       39       39] LVN[HamamatsuR12860_PMT_20inch_inner_solid_1_4]
    [CSGFoundry_CreateFromSim_Intersect_Test
             num_lv[472]
           LVN_SKIP[-]
                LVN[HamamatsuR12860_PMT_20inch_inner_solid_1_4]
                NUM[1000000]
     total_diff_lvs[1]
     total_skip_tri[0]
    ]CSGFoundry_CreateFromSim_Intersect_Test




    In [1]: f.base
    Out[1]: '/tmp/blyth/opticks/CSGFoundry_CreateFromSim_Intersect_Test/HamamatsuR12860_PMT_20inch_inner_solid_1_4'

    In [2]: np.all(f.simtrace[:,1] == f.simtrace[:,2] )
    Out[2]: np.True_

    In [3]: w = np.where(f.simtrace[:,0] != f.simtrace[:,1] )

    In [4]: w0 = np.unique(w[0]) ; w0
    Out[4]:
    array([  7378,  19109,  25849,  71793,  79981, 184388, 273963, 282986, 338237, 357677, 406090, 408014, 414165, 414910, 439670, 509226, 557691, 606512, 627603, 647047, 658582, 707741, 751292, 777674,
           795368, 817947, 824597, 835700, 874324, 895561, 963218, 967559, 973419, 974084, 974580, 979371, 989354, 991923, 997248])

    In [5]: w0.shape
    Out[5]: (39,)


Distance matches, normal direction is off for 39/M1 - maybe hitting a seam - actually those are just below the equator - could be seam::

    In [7]: w
    Out[7]:
    (array([  7378,   7378,   7378,  19109,  19109,  19109,  25849,  25849,  25849,  71793,  71793,  71793,  79981,  79981,  79981, 184388, 184388, 184388, 273963, 273963, 273963, 282986, 282986, 282986,
            338237, 338237, 338237, 357677, 357677, 357677, 406090, 406090, 406090, 408014, 408014, 408014, 414165, 414165, 414165, 414910, 414910, 414910, 439670, 439670, 439670, 509226, 509226, 509226,
            557691, 557691, 557691, 606512, 606512, 606512, 627603, 627603, 627603, 647047, 647047, 647047, 658582, 658582, 658582, 707741, 707741, 707741, 751292, 751292, 751292, 777674, 777674, 777674,
            795368, 795368, 795368, 817947, 817947, 817947, 824597, 824597, 824597, 835700, 835700, 835700, 874324, 874324, 874324, 895561, 895561, 895561, 963218, 963218, 963218, 967559, 967559, 967559,
            973419, 973419, 973419, 974084, 974084, 974084, 974580, 974580, 974580, 979371, 979371, 979371, 989354, 989354, 989354, 991923, 991923, 991923, 997248, 997248, 997248]),
     array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
     array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0,
            1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2]))



The discrepant normals all with very little Z::

    In [9]: f.simtrace[w0,:,0]
    Out[9]:
    array([[[ -0.207,   0.714,   0.001, 285.56 ],
            [ -0.278,   0.96 ,   0.   , 285.56 ],
            [ -0.278,   0.96 ,   0.   , 285.56 ]],

           [[  0.368,   0.646,   0.   , 257.542],
            [  0.495,   0.869,   0.   , 257.542],
            [  0.495,   0.869,   0.   , 257.542]],

           [[ -0.442,   0.597,   0.   , 276.198],
            [ -0.595,   0.804,   0.   , 276.198],
            [ -0.595,   0.804,   0.   , 276.198]],

           ...

           [[  0.717,  -0.194,   0.   , 267.429],
            [  0.965,  -0.261,   0.   , 267.429],
            [  0.965,  -0.261,   0.   , 267.429]],

           [[  0.738,  -0.085,   0.001, 245.408],
            [  0.993,  -0.115,   0.   , 245.408],
            [  0.993,  -0.115,   0.   , 245.408]],

           [[  0.737,   0.092,   0.   , 274.383],
            [  0.992,   0.124,   0.   , 274.383],
            [  0.992,   0.124,   0.   , 274.383]],


And all positioned just south of the equator at z ~ -4.9::


    In [10]: f.simtrace[w0,:,1]
    Out[10]:
    array([[[ -69.308,  239.16 ,   -4.893,    0.   ],
            [ -69.308,  239.16 ,   -4.893,    0.   ],
            [ -69.308,  239.16 ,   -4.893,    0.   ]],

           [[ 123.227,  216.37 ,   -4.931,    0.   ],
            [ 123.227,  216.37 ,   -4.931,    0.   ],
            [ 123.227,  216.37 ,   -4.931,    0.   ]],

           [[-148.044,  200.21 ,   -4.908,    0.   ],
            [-148.044,  200.21 ,   -4.908,    0.   ],
            [-148.044,  200.21 ,   -4.908,    0.   ]],

           [[-188.8  ,  162.344,   -4.909,    0.   ],
            [-188.8  ,  162.344,   -4.909,    0.   ],
            [-188.8  ,  162.344,   -4.909,    0.   ]],

           ...

           [[ -89.056, -232.53 ,   -4.938,    0.   ],
            [ -89.056, -232.53 ,   -4.938,    0.   ],
            [ -89.056, -232.53 ,   -4.938,    0.   ]],

           [[  55.082, -242.831,   -4.926,    0.   ],
            [  55.082, -242.831,   -4.926,    0.   ],
            [  55.082, -242.831,   -4.926,    0.   ]],

           [[ -78.384, -236.341,   -4.949,    0.   ],
            [ -78.384, -236.341,   -4.949,    0.   ],
            [ -78.384, -236.341,   -4.949,    0.   ]]], dtype=float32)

    In [11]:





NNVTMCPPMTsMask - (same characteristics as HamamatsuR12860sMask)
-----------------------------------------------------------------

* might be explained by coincident face subtraction

* J=0 ALT_RPN the base is closed but not at a seam around the edge
* J=1 ALT_CBT the base is open


::

    sn::desc pid 1475 idx 1475 typecode   2 num_node   7 num_leaf   4 maxdepth  2 is_positive_form Y lvid 286 xform Y tag in
    sn::render mode 4 TYPETAG
             in

       un          in

    zs    cy    !zs   !cy





when/where does uncoincide kick in ?
-------------------------------------

::

    A[blyth@localhost sysrap]$ grep uncoincide *.*
    sn.h:    void uncoincide() ;
    sn.h:    void uncoincide_( bool enable, std::ostream* out);
    sn.h:    void uncoincide_zminmax( int i, sn* lower, sn* upper, bool enable, std::ostream* out  ) ;
    sn.h:    uncoincide
    sn.h:It is not so easy to use this with the more general sn::uncoincide nudging
    sn.h:Note that uncoincide needs the leaf bbox in tree frame so they can be compared
    sn.h:from the possibly nudged parameters in leaf frame after the uncoincide.
    sn.h:    uncoincide();
    sn.h:inline void sn::uncoincide()
    sn.h:    int uncoincide_dump_lvid = ssys::getenvint("sn__uncoincide_dump_lvid", unreasonably_large_default) ;
    sn.h:    bool dump = lvid == std::abs(uncoincide_dump_lvid) ;
    sn.h:        << "sn::uncoincide"
    sn.h:        << " sn__uncoincide_dump_lvid " << uncoincide_dump_lvid
    sn.h:    uncoincide_( enable, dump ? &ss : nullptr );
    sn.h:sn::uncoincide_
    sn.h:inline void sn::uncoincide_(bool enable, std::ostream* out)
    sn.h:        << "sn::uncoincide_"
    sn.h:        uncoincide_zminmax( i, _lower, _upper, enable, out );
    sn.h:        << "sn::uncoincide_"
    sn.h:sn::uncoincide_zminmax
    sn.h:inline void sn::uncoincide_zminmax( int i, sn* lower, sn* upper, bool enable, std::ostream* out )
    sn.h:        << "sn::uncoincide_zminmax"
    sn.h:        << "sn::uncoincide_zminmax"
    stree.h:Note that sn::uncoincide needs CSG tree frame AABB but whereas this needs leaf
    A[blyth@localhost sysrap]$



::




     376 inline U4Solid::U4Solid(const G4VSolid* solid_, int lvid_, int depth_, int level_ )
     377     :
     378     solid(solid_),
     379     name(Name(solid_)),
     380     hint(Hint(name)),
     381     entityType(EType(solid)),
     382     level(Level(level_,name,entityType,lvid_)),
     383     type(Type(entityType)),
     384     lvid(lvid_),
     385     depth(depth_),
     386     root(nullptr)
     387 {
     388     init() ;
     389 }
     390
     391 inline void U4Solid::init()
     392 {
     393     if(level > 0) std::cerr
     394         <<  ( depth == 0 ? "\n" : "" )
     395         << "[U4Solid::init " << brief()
     396         << " " << ( depth == 0 ? brief_KEY : "" )
     397         << " " << ( depth == 0 ? name : "" )
     398         << std::endl
     399         ;
     400
     401     init_Constituents();
     402     init_Tree() ;
     403
     404     if(level > 0) std::cerr << "]U4Solid::init " << brief() << std::endl ;
     405 }


     445 /**
     446 U4Solid::init_Tree
     447 ------------------
     448
     449 Only invoked from the top solid after init_Constituents so the
     450 entire tree of G4VSolid has been recursively traversed
     451 when the sn::postconvert is called
     452
     453 **/
     454
     455 inline void U4Solid::init_Tree()
     456 {
     457     if( depth != 0 )  return ;
     458
     459     init_Tree_Shrink();
     460
     461     root->postconvert(lvid);
     462 }



::

    /**
    sn::postconvert
    -----------------

    This is called from U4Solid::init_Tree only from the depth zero solid (ie root node of trees)

    Note that uncoincide needs the leaf bbox in tree frame so they can be compared
    to look for coincidences and make some parameter nudges.
    But subsequent code such as stree::get_combined_tran_and_aabb
    expects the bbox to be in leaf frame, hence the bbox are recomputed
    from the possibly nudged parameters in leaf frame after the uncoincide.

    HOW TO HANDLE AABB FOR LISTNODE ?

    * each sub has transform


    **/

    inline void sn::postconvert(int lvid)
    {
        set_lvid(lvid);

        positivize() ;

        setAABB_TreeFrame_All();

        uncoincide();

        setAABB_LeafFrame_All();
    }


















simtrace
-----------


::

    sevent::add_simtrace : fills simtrace[idx] with values from p, prd
    --------------------------------------------------------------------

    NB simtrace "photon" *a* is very different from real sphoton.

    a.q0.f
        prd.q0.f normal, distance, aka "isect"
    a.q1
        intersect position from pos+t*dir, 0.
    a.q2
        initial pos, prd.globalPrimIdx_boundary (formerly boundary, and before that tmin)
    a.q3
        initial dir, prd.identity


    +----+----------------+----------------+----------------+-------------------------+--------------------------+
    | q  |      x         |      y         |     z          |      w                  |  notes                   |
    +====+================+================+================+=========================+==========================+
    |    |  nrm.x         |  nrm.y         |  nrm.z         |  t/distance             | surface normal at isect, |
    | q0 |                |                |                |                         | ray trace distance       |
    |    |                |                |                |                         |                          |
    +----+----------------+----------------+----------------+-------------------------+--------------------------+
    |    |  pos.x         |  pos.y         | pos.z          |  tmin                   | intersect_position, tmin |
    | q1 |                |                |                |                         |                          |
    |    |                |                |                |                         |                          |
    +----+----------------+----------------+----------------+-------------------------+--------------------------+
    |    |  pos0.x        |  pos0.y        |  pos0.z        | (unsigned)              | origin_position,boundary |
    | q2 |                |                |                | globalPrimIdx_boundary  |                          |
    |    |                |                |                | (2,3)                   |                          |
    +----+----------------+----------------+----------------+-------------------------+--------------------------+
    |    | dir0.x         |  dir0.y        |  dir0.z        | (unsigned)              | initial direction, id    |
    | q3 | (3,0)          |                |                | identity                |                          |
    |    |                |                |                | (3,3)                   |                          |
    +----+----------------+----------------+----------------+-------------------------+--------------------------+

    NB : simtrace has almost totally different content and layout compared with photon and record







DEBUG_ALT
-----------

::

    2026-12-08 21:16:33.974 INFO  [67515] [CSGFoundry_CreateFromSim_Intersect_Test::intersect_all@151] iterating over num_lv=472
    //intersect_tree_alt.RPN  nodeIdx 0 CSG::Name    zsphere  
    //intersect_tree_alt.RPN  nodeIdx 1 CSG::Name   cylinder  
    //intersect_tree_alt.RPN  nodeIdx 2 CSG::Name      union  
    //intersect_tree_alt.RPN  nodeIdx 3 CSG::Name    zsphere  
    //intersect_tree_alt.RPN  nodeIdx 4 CSG::Name   cylinder  
    //intersect_tree_alt.RPN  nodeIdx 5 CSG::Name intersection  
    //intersect_tree_alt.RPN  nodeIdx 6 CSG::Name intersection  
    CSGFoundry_CreateFromSim_Intersect_Test: /home/blyth/opticks/CSG/csg_intersect_tree_alt.h:998: void intersect_tree_alt(bool&, float4&, typename Traits::NodePtr, typename Traits::NodePtr, const float4*, const qat4*, const sparm*, float, const float3&, const float3&, bool) [with Traits = srpn_traits; float4 = float4; typename Traits::NodePtr = const srpn*; float3 = float3]: Assertion `topside != underside' failed.

    Thread 1 "CSGFoundry_Crea" received signal SIGABRT, Aborted.
    0x00007ffff608bedc in __pthread_kill_implementation () from /lib64/libc.so.6
    Missing separate debuginfos, use: dnf debuginfo-install glibc-2.34-168.el9_6.23.x86_64 nvidia-driver-cuda-libs-610.43.02-1.el9.x86_64 openssl-libs-3.5.1-7.el9_7.x86_64
    (gdb) bt
    #0  0x00007ffff608bedc in __pthread_kill_implementation () from /lib64/libc.so.6
    #1  0x00007ffff603eb46 in raise () from /lib64/libc.so.6
    #2  0x00007ffff6028833 in abort () from /lib64/libc.so.6
    #3  0x00007ffff602875b in __assert_fail_base.cold () from /lib64/libc.so.6
    #4  0x00007ffff6037886 in __assert_fail () from /lib64/libc.so.6
    #5  0x000000000043b6c3 in intersect_tree_alt<srpn_traits> (valid_isect=@0x7fffffff879b: false, isect=..., first=0x16731ae0, last=0x16731af8, plan0=0x0, itra0=0x168de210, parm=0x1685e200, t_min=0, ray_origin=..., ray_direction=..., 
        dumpxyz=false) at /home/blyth/opticks/CSG/csg_intersect_tree_alt.h:998
    #6  0x00000000004481d1 in intersect_prim_alt<srpn_traits> (valid_isect=@0x7fffffff879b: false, isect=..., first=0x16731ae0, last=0x16731af8, plan=0x0, itra=0x168de210, parm=0x1685e200, t_min=0, ray_origin=..., ray_direction=..., 
        dumpxyz=false) at /home/blyth/opticks/CSG/csg_intersect_tree_alt.h:1179
    #7  0x000000000044040f in CSGFoundry_CreateFromSim_Intersect_Test::intersect_alt_rpn (this=0x7fffffff9e50, j=0) at /home/blyth/opticks/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.cc:403
    #8  0x000000000043f275 in CSGFoundry_CreateFromSim_Intersect_Test::intersect_lv (this=0x7fffffff9e50, lvid=286, lvn=0x14e4af50 "NNVTMCPPMTsMask") at /home/blyth/opticks/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.cc:223
    #9  0x000000000043e9e7 in CSGFoundry_CreateFromSim_Intersect_Test::intersect_all (this=0x7fffffff9e50) at /home/blyth/opticks/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.cc:179
    #10 0x0000000000407f39 in main (argc=1, argv=0x7fffffffa068) at /home/blyth/opticks/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.cc:417
    (gdb) f 5
    #5  0x000000000043b6c3 in intersect_tree_alt<srpn_traits> (valid_isect=@0x7fffffff879b: false, isect=..., first=0x16731ae0, last=0x16731af8, plan0=0x0, itra0=0x168de210, parm=0x1685e200, t_min=0, ray_origin=..., ray_direction=..., 
        dumpxyz=false) at /home/blyth/opticks/CSG/csg_intersect_tree_alt.h:998
    998	                    assert(topside != underside);
    (gdb) 





SEEMS FIXED RPN BUG
---------------------

Need to keep SIDE_UNDEF for non-looping::

    1059                 if(ctrl < CTRL_LOOP_A) // non-looping : CTRL_RETURN_MISS/CTRL_RETURN_A/CTRL_RETURN_B/CTRL_RETURN_FLIP_B "returning" with a push
    1060                 {
    1061                     float4 result = ctrl == CTRL_RETURN_MISS ?  make_float4(0.f, 0.f, 0.f, 0.f ) : csg.data[ctrl == CTRL_RETURN_A ? left : right] ;
    1062                     //int side      = ctrl == CTRL_RETURN_MISS ?  SIDE_UNDEF                       : ( ctrl == CTRL_RETURN_A ? SIDE_LEFT : SIDE_RIGHT ) ;
    1063                     int side = SIDE_UNDEF ;
    1064                     // HMM: maybe side:SIDE_UNDEF here as the left/right at this oper level is not relevant at higher level - unlike with looping case ?
    1065 



::

    2026-12-08 22:04:59.997 INFO  [75815] [CSGFoundry_CreateFromSim_Intersect_Test::intersect_all@150] iterating over num_lv=472
    --- lvid[  0] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     5609     5609     5609] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sTopRock_domeAir] 
    --- lvid[  1] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     5590     5590     5590] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sTopRock_dome_plusUpper] 
    --- lvid[  2] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[    10000    10000    10000] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sDomeRockBox] 
    --- lvid[  3] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7868     7868     7868] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PoolCoversub] 
    --- lvid[  4] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[    10000    10000    10000] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sElecRoom1] 
    --- lvid[  5] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[    10000    10000    10000] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sElecRoom2] 
    --- lvid[  6] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9456     9456     9456] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[Upper_LS_tube] 
    --- lvid[  7] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9456     9456     9456] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[Upper_Steel_tube] 
    --- lvid[  8] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9456     9456     9456] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[Upper_Chimney] 
    --- lvid[  9] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8401     8401     8401] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[pipeA] 
    --- lvid[ 10] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[    10000    10000    10000] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sBar_0] 
    --- lvid[ 11] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[    10000    10000    10000] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sBar_1] 
    --- lvid[ 12] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[    10000    10000    10000] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sPanelTape] 
    --- lvid[ 13] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[    10000    10000    10000] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sPanel] 
    --- lvid[ 14] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9998     9998     9998] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sPlane_0] 
    --- lvid[ 15] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9998     9998     9998] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sWall_0] 
    --- lvid[ 16] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9999     9999     9999] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sWall_1] 
    --- lvid[ 17] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9999     9999     9999] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sPlane_1] 
    --- lvid[ 18] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[    10000    10000    10000] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sWall_2] 
    --- lvid[ 19] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[    10000    10000    10000] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sAirTT] 
    --- lvid[ 20] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7561     7561     7561] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sExpHallPlusER2] 
    --- lvid[ 21] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8886     8886     8886] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sExpRockWithMiddle] 
    --- lvid[ 22] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[    10000    10000    10000] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sTopRock] 
    --- lvid[ 23] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9426     9426     9426] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[AirGapWaterDistributorPipe_0] 
    --- lvid[ 24] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9426     9426     9426] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[AirGapWaterDistributorPipe_1] 
    --- lvid[ 25] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9426     9426     9426] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[AirGapWaterDistributorPipe_2] 
    --- lvid[ 26] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8049     8049     8049] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sAirGap] 
    --- lvid[ 27] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9421     9421     9421] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sTyvek_shell] 
    --- lvid[ 28] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9460     9460     9460] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[WaterDistributorPipePartIII_0] 
    --- lvid[ 29] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9460     9460     9460] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[WaterDistributorPipePartIII_1] 
    --- lvid[ 30] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9460     9460     9460] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[WaterDistributorPipePartIII_2] 
    --- lvid[ 36] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7514     7514     7514] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[LowerWaterDistributorSeg1_First_0] 
    --- lvid[ 37] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9459     9459     9459] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[LowerWaterDistributorSeg1_Second_0] 
    --- lvid[ 38] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7514     7514     7514] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[LowerWaterDistributorSeg1_First_1] 
    --- lvid[ 39] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9459     9459     9459] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[LowerWaterDistributorSeg1_Second_1] 
    --- lvid[ 40] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7514     7514     7514] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[LowerWaterDistributorSeg1_First_2] 
    --- lvid[ 41] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9459     9459     9459] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[LowerWaterDistributorSeg1_Second_2] 
    --- lvid[ 43] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     1715     1715     1715] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring1] 
    --- lvid[ 44] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      970      970      970] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring2] 
    --- lvid[ 45] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      657      657      657] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring3] 
    --- lvid[ 46] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      512      512      512] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring4] 
    --- lvid[ 47] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      403      403      403] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring5] 
    --- lvid[ 48] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      338      338      338] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring6] 
    --- lvid[ 49] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      295      295      295] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring7] 
    --- lvid[ 50] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      268      268      268] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring8] 
    --- lvid[ 51] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      250      250      250] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring9] 
    --- lvid[ 52] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      237      237      237] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring10] 
    --- lvid[ 53] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      228      228      228] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring11] 
    --- lvid[ 54] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      226      226      226] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring12] 
    --- lvid[ 55] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      227      227      227] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring13] 
    --- lvid[ 56] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      236      236      236] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring14] 
    --- lvid[ 57] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      250      250      250] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring15] 
    --- lvid[ 58] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      272      272      272] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring16] 
    --- lvid[ 59] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      293      293      293] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring17] 
    --- lvid[ 60] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      336      336      336] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring18] 
    --- lvid[ 61] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      398      398      398] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring19] 
    --- lvid[ 62] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      499      499      499] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring20] 
    --- lvid[ 63] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      634      634      634] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring21] 
    --- lvid[ 64] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      895      895      895] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring22] 
    --- lvid[ 65] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     1627     1627     1627] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFsupport_ring23] 
    --- lvid[ 66] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7398     7398     7398] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMF_bar_box_810mm] 
    --- lvid[ 67] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     6683     6683     6683] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMF_bar_box_920mm] 
    --- lvid[ 68] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4227     4227     4227] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMF_bar_box_910mm] 
    --- lvid[ 69] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     3110     3110     3110] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMF_bar_box_930mm] 
    --- lvid[ 70] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     2819     2819     2819] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMF_bar_box_900mm] 
    --- lvid[ 71] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     3008     3008     3008] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMF_bar_box_890mm] 
    --- lvid[ 72] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     3549     3549     3549] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMF_bar_box_876mm] 
    --- lvid[ 73] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4834     4834     4834] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMF_bar_box_860mm] 
    --- lvid[ 74] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[    10000    10000    10000] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMF_bar_box_760mm] 
    --- lvid[ 75] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8374     8374     8374] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMF_bar_box_859mm] 
    --- lvid[ 76] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     2941     2941     2941] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMF_bar_box_871mm] 
    --- lvid[ 77] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     3196     3196     3196] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMF_bar_box_879mm] 
    --- lvid[ 78] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     3602     3602     3602] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMF_bar_box_892mm] 
    --- lvid[ 79] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4405     4405     4405] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMF_bar_box_830mm] 
    --- lvid[ 80] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[      169      169      169] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFcoil_holder_ring1_seg1] 
    --- lvid[ 81] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[       84       84       84] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFcoil_holder_ring2_seg1] 
    --- lvid[ 82] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[       60       60       60] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFcoil_holder_ring3_seg1] 
    --- lvid[ 83] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[       46       46       46] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFcoil_holder_ring4_seg1] 
    --- lvid[ 84] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[       34       34       34] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFcoil_holder_ring5_seg1] 
    --- lvid[ 85] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[       31       31       31] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFcoil_holder_ring6_seg1] 
    --- lvid[ 86] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[       29       29       29] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFcoil_holder_ring7_seg1] 
    --- lvid[114] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[       21       21       21] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFcoil_holder_ring15_seg1] 
    --- lvid[119] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[       21       21       21] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFcoil_holder_ring17_seg1] 
    --- lvid[147] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[       34       34       34] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFcoil_holder_ring28_seg1] 
    --- lvid[148] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[       46       46       46] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[s_EMFcoil_holder_ring29_seg1] 
    --- lvid[159] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4348     4348     4348] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GZ1.A01_02_FlangeI_Web_FlangeII] 
    --- lvid[160] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     3733     3733     3733] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GZ1.A02_03_FlangeI_Web_FlangeII] 
    --- lvid[161] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8585     8585     8585] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GZ1.A03_04_FlangeI_Web_FlangeII] 
    --- lvid[162] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8585     8585     8585] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GZ1.A04_05_FlangeI_Web_FlangeII] 
    --- lvid[163] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8585     8585     8585] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GZ1.A05_06_FlangeI_Web_FlangeII] 
    --- lvid[164] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8585     8585     8585] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GZ1.A06_07_FlangeI_Web_FlangeII] 
    --- lvid[165] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9677     9677     9677] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GZ1.B01_02_FlangeI_Web_FlangeII] 
    --- lvid[166] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9669     9669     9669] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GZ1.B02_03_FlangeI_Web_FlangeII] 
    --- lvid[167] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9664     9664     9664] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GZ1.B03_04_FlangeI_Web_FlangeII] 
    --- lvid[168] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9664     9664     9664] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GZ1.B04_05_FlangeI_Web_FlangeII] 
    --- lvid[169] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9664     9664     9664] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GZ1.B05_06_FlangeI_Web_FlangeII] 
    --- lvid[170] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9664     9664     9664] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GZ1.B06_07_FlangeI_Web_FlangeII] 
    --- lvid[171] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8239     8239     8239] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[ZC2.A02_B02_FlangeI_Web_FlangeII] 
    --- lvid[172] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     6652     6652     6652] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[ZC2.A03_B03_FlangeI_Web_FlangeII] 
    --- lvid[173] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     6531     6531     6531] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[ZC2.A04_B04_FlangeI_Web_FlangeII] 
    --- lvid[174] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     6533     6533     6533] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[ZC2.A05_B05_FlangeI_Web_FlangeII] 
    --- lvid[175] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     6310     6310     6310] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[ZC2.A06_B06_FlangeI_Web_FlangeII] 
    --- lvid[176] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     2991     2991     2991] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[ZC2.A02_B03_FlangeI_Web_FlangeII] 
    --- lvid[177] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     1816     1816     1816] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[ZC2.A03_B04_FlangeI_Web_FlangeII] 
    --- lvid[178] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     1766     1766     1766] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[ZC2.A04_B05_FlangeI_Web_FlangeII] 
    --- lvid[179] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     1727     1727     1727] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[ZC2.A05_B06_FlangeI_Web_FlangeII] 
    --- lvid[180] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9925     9925     9925] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[ZC2.B01_B01_FlangeI_Web_FlangeII] 
    --- lvid[181] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9925     9925     9925] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[ZC2.B03_B03_FlangeI_Web_FlangeII] 
    --- lvid[182] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9925     9925     9925] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[ZC2.B05_B05_FlangeI_Web_FlangeII] 
    --- lvid[183] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9918     9918     9918] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[ZC2.A03_A03_FlangeI_Web_FlangeII] 
    --- lvid[184] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9918     9918     9918] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[ZC2.A05_A05_FlangeI_Web_FlangeII] 
    --- lvid[185] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     5695     5695     5695] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PMT_20inch_edge_solid] 
    --- lvid[186] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8356     8356     8356] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PMT_20inch_plate_solid] 
    --- lvid[187] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7658     7658     7658] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PMT_20inch_tube_solid] 
    --- lvid[188] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8615     8615     8615] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PMT_20inch_mcp_solid] 
    --- lvid[189] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8028     8028     8028] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PMT_20inch_inner_solid_head] 
    --- lvid[190] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8027     8027     8027] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PMT_20inch_pmt_solid_head] 
    --- lvid[191] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7461     7461     7461] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sWaterAttLenMesaureEquipinner] 
    --- lvid[192] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7549     7549     7549] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sWaterAttLenMesaureEquip] 
    --- lvid[193] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[    10000    10000    10000] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sWaterAttLenMeasureEquipShield] 
    --- lvid[194] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9448     9448     9448] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[WaterDistributorPipeOuter_0] 
    --- lvid[195] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9448     9448     9448] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[WaterDistributorPipeOuter_1] 
    --- lvid[196] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9448     9448     9448] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[WaterDistributorPipeOuter_2] 
    --- lvid[197] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9451     9451     9451] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[LowerWaterDistributorSeg2_0] 
    --- lvid[198] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9451     9451     9451] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[LowerWaterDistributorSeg2_1] 
    --- lvid[199] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9451     9451     9451] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[LowerWaterDistributorSeg2_2] 
    --- lvid[201] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     5828     5828     5828] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw1.up10_up11_FlangeI_Web_FlangeII] 
    --- lvid[202] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     6414     6414     6414] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw1.up09_up10_FlangeI_Web_FlangeII] 
    --- lvid[203] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     5469     5469     5469] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw1.up08_up09_FlangeI_Web_FlangeII] 
    --- lvid[204] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4865     4865     4865] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw1.up07_up08_FlangeI_Web_FlangeII] 
    --- lvid[205] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4581     4581     4581] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw1.up06_up07_FlangeI_Web_FlangeII] 
    --- lvid[206] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4487     4487     4487] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw1.up05_up06_FlangeI_Web_FlangeII] 
    --- lvid[207] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4538     4538     4538] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw1.up04_up05_FlangeI_Web_FlangeII] 
    --- lvid[208] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4798     4798     4798] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw1.up03_up04_FlangeI_Web_FlangeII] 
    --- lvid[209] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     5421     5421     5421] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw1.up02_up03_FlangeI_Web_FlangeII] 
    --- lvid[210] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     6560     6560     6560] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw1.up01_up02_FlangeI_Web_FlangeII] 
    --- lvid[211] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8499     8499     8499] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw2.equ_up01_FlangeI_Web_FlangeII] 
    --- lvid[212] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8532     8532     8532] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw2.equ_bt01_FlangeI_Web_FlangeII] 
    --- lvid[213] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     6685     6685     6685] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw3.bt01_bt02_FlangeI_Web_FlangeII] 
    --- lvid[214] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     5550     5550     5550] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw3.bt02_bt03_FlangeI_Web_FlangeII] 
    --- lvid[215] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4866     4866     4866] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw2.bt03_bt04_FlangeI_Web_FlangeII] 
    --- lvid[216] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4578     4578     4578] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw2.bt04_bt05_FlangeI_Web_FlangeII] 
    --- lvid[217] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4488     4488     4488] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw1.bt05_bt06_FlangeI_Web_FlangeII] 
    --- lvid[218] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4601     4601     4601] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw1.bt06_bt07_FlangeI_Web_FlangeII] 
    --- lvid[219] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4929     4929     4929] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw1.bt07_bt08_FlangeI_Web_FlangeII] 
    --- lvid[220] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     5533     5533     5533] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw1.bt08_bt09_FlangeI_Web_FlangeII] 
    --- lvid[221] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     6492     6492     6492] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw1.bt09_bt10_FlangeI_Web_FlangeII] 
    --- lvid[222] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     5873     5873     5873] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLw1.bt10_bt11_FlangeI_Web_FlangeII] 
    --- lvid[223] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8160     8160     8160] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb3.up11_FlangeI_Web_FlangeII] 
    --- lvid[224] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8645     8645     8645] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb4.up10_FlangeI_Web_FlangeII] 
    --- lvid[225] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8607     8607     8607] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb3.up09_FlangeI_Web_FlangeII] 
    --- lvid[226] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8567     8567     8567] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb2.up08_FlangeI_Web_FlangeII] 
    --- lvid[227] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8493     8493     8493] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb2.up07_FlangeI_Web_FlangeII] 
    --- lvid[228] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8421     8421     8421] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb2.up06_FlangeI_Web_FlangeII] 
    --- lvid[229] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8429     8429     8429] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb1.up05_FlangeI_Web_FlangeII] 
    --- lvid[230] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8538     8538     8538] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb1.up04_FlangeI_Web_FlangeII] 
    --- lvid[231] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8736     8736     8736] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb1.up03_FlangeI_Web_FlangeII] 
    --- lvid[232] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9061     9061     9061] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb1.up02_FlangeI_Web_FlangeII] 
    --- lvid[233] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9475     9475     9475] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb1.up01_FlangeI_Web_FlangeII] 
    --- lvid[234] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9833     9833     9833] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb2.equ_FlangeI_Web_FlangeII] 
    --- lvid[235] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9471     9471     9471] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb2.bt01_FlangeI_Web_FlangeII] 
    --- lvid[236] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9078     9078     9078] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb1.bt02_FlangeI_Web_FlangeII] 
    --- lvid[237] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8764     8764     8764] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb2.bt03_FlangeI_Web_FlangeII] 
    --- lvid[238] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8558     8558     8558] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb2.bt04_FlangeI_Web_FlangeII] 
    --- lvid[239] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8402     8402     8402] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb1.bt05_FlangeI_Web_FlangeII] 
    --- lvid[240] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8350     8350     8350] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb1.bt06_FlangeI_Web_FlangeII] 
    --- lvid[241] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8369     8369     8369] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb1.bt07_FlangeI_Web_FlangeII] 
    --- lvid[242] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8469     8469     8469] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb1.bt08_FlangeI_Web_FlangeII] 
    --- lvid[243] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8552     8552     8552] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb3.bt09_FlangeI_Web_FlangeII] 
    --- lvid[244] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8596     8596     8596] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb3.bt10_FlangeI_Web_FlangeII] 
    --- lvid[245] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8130     8130     8130] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[GLb3.bt11_FlangeI_Web_FlangeII] 
    --- lvid[248] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9449     9449     9449] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[WaterDistributorPipeInner_0] 
    --- lvid[249] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9449     9449     9449] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[WaterDistributorPipeInner_1] 
    --- lvid[250] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9449     9449     9449] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[WaterDistributorPipeInner_2] 
    --- lvid[251] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9449     9449     9449] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[LowerWaterDistributorSeg3_0] 
    --- lvid[252] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9449     9449     9449] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[LowerWaterDistributorSeg3_1] 
    --- lvid[253] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9449     9449     9449] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[LowerWaterDistributorSeg3_2] 
    --- lvid[259] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7419     7419     7419] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sTarget_T] 
    --- lvid[260] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9401     9401     9401] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sWaterTube] 
    --- lvid[261] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7493     7493     7493] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sChimneySteel] 
    --- lvid[262] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7454     7454     7454] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sAcrylic_T] 
    --- lvid[263] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7283     7283     7283] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sBotChimneySSEnclosureLS_PartI_II_III] 
    --- lvid[264] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     6781     6781     6781] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sBotChimneySSEnclosure_PartI_II_III] 
    --- lvid[265] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8104     8104     8104] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sStrut_0] 
    --- lvid[266] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     1766     1766     1766] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sStrut_1] 
    --- lvid[267] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7985     7985     7985] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sStrutBallhead] 
    --- lvid[268] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     6896     6896     6896] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[base_steel] 
    --- lvid[269] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     5225     5225     5225] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[uni1_0] 
    --- lvid[270] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     5247     5247     5247] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[uni1_1] 
    --- lvid[271] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7444     7444     7444] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[uni_acrylic1] 
    --- lvid[274] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8043     8043     8043] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[HamamatsuR12860sMask] 
    --- lvid[275] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7904     7904     7904] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[HamamatsuR12860Tail] 
    --- lvid[276] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7112     7112     7112] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[HamamatsuR12860_PMT_20inch_plate_solid] 
    --- lvid[277] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     5415     5415     5415] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[HamamatsuR12860_PMT_20inch_outer_edge_solid] 
    --- lvid[278] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7219     7219     7219] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[HamamatsuR12860_PMT_20inch_inner_edge_solid] 
    --- lvid[279] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4070     4070     4070] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[HamamatsuR12860_PMT_20inch_inner_ring_solid] 
    --- lvid[280] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7164     7164     7164] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[HamamatsuR12860_PMT_20inch_dynode_tube_solid] 
    --- lvid[281] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8382     8382     8382] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[HamamatsuR12860_PMT_20inch_grid_solid] 
    --- lvid[282] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4989     4989     4989] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[HamamatsuR12860_PMT_20inch_shield_solid] 
    --- lvid[283] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8127     8127     8127] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[HamamatsuR12860_PMT_20inch_inner_solid_1_4] 
    --- lvid[284] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8127     8127     8127] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[HamamatsuR12860_PMT_20inch_pmt_solid_1_4] 
    --- lvid[285] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8965     8965     8965] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[HamamatsuR12860sMask_virtual] 
    --- lvid[286] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8038     8038     8038] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[NNVTMCPPMTsMask] 
    --- lvid[287] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7700     7700     7700] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[NNVTMCPPMTTail] 
    --- lvid[288] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     5695     5695     5695] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[NNVTMCPPMT_PMT_20inch_edge_solid] 
    --- lvid[289] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8356     8356     8356] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[NNVTMCPPMT_PMT_20inch_plate_solid] 
    --- lvid[290] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7658     7658     7658] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[NNVTMCPPMT_PMT_20inch_tube_solid] 
    --- lvid[291] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8615     8615     8615] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[NNVTMCPPMT_PMT_20inch_mcp_solid] 
    --- lvid[292] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8028     8028     8028] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[NNVTMCPPMT_PMT_20inch_inner_solid_head] 
    --- lvid[293] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8027     8027     8027] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[NNVTMCPPMT_PMT_20inch_pmt_solid_head] 
    --- lvid[294] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8971     8971     8971] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[NNVTMCPPMTsMask_virtual] 
    --- lvid[295] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     6922     6922     6922] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PMT_3inch_inner1_solid_ell_helper] 
    --- lvid[296] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8570     8570     8570] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PMT_3inch_inner2_solid_ell_helper] 
    --- lvid[297] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8146     8146     8146] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PMT_3inch_body_solid_ell_ell_helper] 
    --- lvid[298] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9419     9419     9419] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PMT_3inch_cntr_solid] 
    --- lvid[299] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8176     8176     8176] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PMT_3inch_pmt_solid] 
    --- lvid[456] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7753     7753     7753] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sInnerWater_T] 
    --- lvid[457] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7753     7753     7753] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sInnerReflectorInCD_T] 
    --- lvid[458] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7858     7858     7858] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sOuterWaterInCD_T] 
    --- lvid[459] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7858     7858     7858] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sOuterReflectorInCD_T] 
    --- lvid[460] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7947     7947     7947] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[mask_PMT_20inch_vetosMask] 
    --- lvid[461] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7799     7799     7799] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PMT_20inch_veto_inner_solid_1_2] 
    --- lvid[462] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7836     7836     7836] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PMT_20inch_veto_pmt_solid_1_2] 
    --- lvid[463] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9318     9318     9318] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[mask_PMT_20inch_vetosMask_virtual] 
    --- lvid[464] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     4787     4787     4787] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PMT_8inch_inner1_solid] 
    --- lvid[465] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     6220     6220     6220] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PMT_8inch_inner2_solid] 
    --- lvid[466] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7295     7295     7295] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PMT_8inch_body_solid] 
    --- lvid[467] [F] isect(ALT_RPN,ALT_CBT,STD_CBT)[     7295     7295     7295] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[PMT_8inch_pmt_solid] 
    --- lvid[468] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9422     9422     9422] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sOuterWaterPool] 
    --- lvid[469] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     9422     9422     9422] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sPoolLining] 
    --- lvid[470] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[     8026     8026     8026] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sBottomRock_withLowerRect] 
    --- lvid[471] [R] isect(ALT_RPN,ALT_CBT,STD_CBT)[    10000    10000    10000] diff(ab,bc,ac,abc)[        0        0        0        0] looks_good [YES] LVN[sWorld] 
    [CSGFoundry_CreateFromSim_Intersect_Test
             num_lv[472]
           LVN_SKIP[-]
                LVN[ALL]
                NUM[10000]
     total_diff_lvs[0]
     total_skip_tri[240]
    ]CSGFoundry_CreateFromSim_Intersect_Test






