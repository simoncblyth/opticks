srpn_traits_intersect_shakedown
================================

NEXT : improve three way comparison CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh
-----------------------------------------------------------------------------------------

* get triangulated/analytic info at lvn level - and use that to skip non-used solids



FAIL under ctest
----------------

::

    [lo] A[blyth@localhost CSG]$ CSGTestRunner.sh "gdb CSGFoundry_CreateFromSim_Intersect_Test"
    /home/blyth/tmp/local/opticks_Debug_g411/bin/CSGTestRunner.sh - using external config for GEOM J26_4_1_opticks_Release_g411 J26_4_1_opticks_Release_g411_CFBaseFromGEOM
                    HOME : /home/blyth
                     PWD : /home/blyth/opticks/CSG
                    GEOM : J26_4_1_opticks_Release_g411
             BASH_SOURCE : /home/blyth/tmp/local/opticks_Debug_g411/bin/CSGTestRunner.sh
              EXECUTABLE : gdb CSGFoundry_CreateFromSim_Intersect_Test
                    ARGS :
    For help, type "help".
    Type "apropos word" to search for commands related to "word"...
    Reading symbols from CSGFoundry_CreateFromSim_Intersect_Test...
    (gdb) r
    Starting program: /home/blyth/tmp/local/opticks_Debug_g411/lib/CSGFoundry_CreateFromSim_Intersect_Test
    ...
    2026-12-07 21:22:21.632 INFO  [4085059] [CSGFoundry_CreateFromSim_Intersect_Test::intersect_all@133] iterating over num_lv=472
    CSGFoundry_CreateFromSim_Intersect_Test: /home/blyth/opticks/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.cc:194: void CSGFoundry_CreateFromSim_Intersect_Test::intersect_lv(unsigned int, const char*): Assertion `samebb' failed.

    Thread 1 "CSGFoundry_Crea" received signal SIGABRT, Aborted.
    0x00007ffff608bedc in __pthread_kill_implementation () from /lib64/libc.so.6
    Missing separate debuginfos, use: dnf debuginfo-install glibc-2.34-168.el9_6.23.x86_64 nvidia-driver-cuda-libs-610.43.02-1.el9.x86_64 openssl-libs-3.5.1-7.el9_7.x86_64
    (gdb) bt
    #0  0x00007ffff608bedc in __pthread_kill_implementation () from /lib64/libc.so.6
    #1  0x00007ffff603eb46 in raise () from /lib64/libc.so.6
    #2  0x00007ffff6028833 in abort () from /lib64/libc.so.6
    #3  0x00007ffff602875b in __assert_fail_base.cold () from /lib64/libc.so.6
    #4  0x00007ffff6037886 in __assert_fail () from /lib64/libc.so.6
    #5  0x000000000043d1ad in CSGFoundry_CreateFromSim_Intersect_Test::intersect_lv (this=0x7fffffffadf0, lvid=0, lvn=0x13c16ba0 "sTopRock_domeAir") at /home/blyth/opticks/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.cc:194
    #6  0x000000000043caf2 in CSGFoundry_CreateFromSim_Intersect_Test::intersect_all (this=0x7fffffffadf0) at /home/blyth/opticks/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.cc:157
    #7  0x0000000000406ef9 in main (argc=1, argv=0x7fffffffaff8) at /home/blyth/opticks/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.cc:379
    (gdb) f 5
    #5  0x000000000043d1ad in CSGFoundry_CreateFromSim_Intersect_Test::intersect_lv (this=0x7fffffffadf0, lvid=0, lvn=0x13c16ba0 "sTopRock_domeAir") at /home/blyth/opticks/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.cc:194
    warning: Source file is more recent than executable.
    194	    assert(samebb);
    (gdb)




