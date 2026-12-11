#!/bin/bash
usage(){ cat << EOU
cxr_min.sh : Ray trace geometry rendering script
====================================================


Without CXR_LOAD macro the foundry is now created
from a loaded SSim+stree on the fly. This means can
render using geometry from different CSG modes with::

    OPTICKS_CSG_MODE=OLD cxr_min.sh
    OPTICKS_CSG_MODE=CBT cxr_min.sh
    OPTICKS_CSG_MODE=RPN cxr_min.sh


Bash args
------------

info
   dump vars

open
   write context file, use this to control where screenshots are copied to, accepts 2nd
   argument to backdate the context opening, eg::

        cxr_min.sh open "09:00"
        cxr_min.sh open "Fri Aug 22 09:00"

        EVT # set EVT envvar to identify AFOLD/BFOLD or just to identify some snapshots
        cxr_min.sh open "yesterday 09:00"

        pic   # lists screenshots within the context

run
   run executable

dbg
   run under gdb

close
   delete context file



Notes
------


Formerly described as "minimal script for shakedown"
but has become the first visualization script to use.
This uses one of two executables:

CSGOptiXRenderInteractiveTest
   interactive ray trace executable using OpenGL/CUDA interop

CSGOptiXRMTest
   single image ray trace executable with no OpenGL dependency is
   used when SNAP envvar is defined


Related for debug:

sysrap/tests/SGLM_set_frame_test.sh
   fast standalone SGLM::set_frame cycling using persisted sframe

Example commandlines using installed script::

    EYE=0.2,0.2,0.2 TMIN=0.1 cxr_min.sh
    EYE=0.3,0.3,0.3 TMIN=0.1 cxr_min.sh

    ELV=t:Water_solid,Rock_solid  cxr_min.sh

    ELV=t:sWorld,sBottomRock,sTopRock,sExpHall,sExpRockBox,sDomeRockBox,sAirGap,sDeadWater_shell,sTyvek_shell,sOuterWaterPool,sPoolLining MOI=sTarget EYE=0,-2,0  cxr_min.sh
       ## excluding large volumes can be illustrative, however must not remove the MOI volume


    MOI=PMT_20inch_veto:0:1000 cxr_min.sh

    EMM=2,3,4 EYE=3,3,0 cxr_min.sh


Animation, lowering T1 from default of full range slows down the animation::

    EYE=0,2,0 T1=10 cxr_min.sh



Use ELV to exclude virtual PMT wrapper volumes::

    ELV=t:HamamatsuR12860sMask_virtual,NNVTMCPPMTsMask_virtual,mask_PMT_20inch_vetosMask_virtual cxr_min.sh


EMM EnabledMergedMesh examples selecting compound solids::

    EMM=0, cxr_min.sh   ## only 0, "rem"

    EMM=t0, cxr_min.sh    ## exclude 0 "rem"
    EMM=t:0, cxr_min.sh   ## exclude 0 "rem"

    EMM=10, cxr_min.sh   ## only 10 "tri"

    EMM=10  cxr_min.sh   ## NB: WITHOUT COMMA IS VERY DIFFERENT TO ABOVE : BIT PATTERN FROM DECIMAL 10

    EMM=1,2,3,4 cxr_min.sh

    EMM=1,2,3,4,5,6,7,8,9 cxr_min.sh


NB presence of comma in EMM switches to bit position input, not binary value


EOU
}

cd $(dirname $(realpath $BASH_SOURCE))
export SCRIPT=cxr_min

defarg=run_info
[ -n "$BP" ] && defarg=dbg_info
arg=${1:-$defarg}
arg2=$2


bin=CSGOptiXRenderInteractiveTest
[ -n "$SNAP" ] && bin=CSGOptiXRMTest
which_bin=$(which $bin)

logging(){
   type $FUNCNAME
   #export CSGFoundry__Load_DUMP=1   # report the directory loaded
   #export CSGOptiX__prepareParamRender_DEBUG=1
   #export SGLM__updateProjection_DEBUG=1
   #export CSGFoundry=INFO
   #export CSGOptiX=INFO
   #export PIP=INFO
   #export SOpticksResource=INFO
   export SBT=INFO
}
[ -n "$LOG" ] && logging



#OPTIX_KERNEL_DEBUG=1
optix_kernel_debug()
{
    type $FUNCNAME
    export PIP__CreateModule_optLevel=LEVEL_0
    export PIP__CreateModule_debugLevel=FULL
    export PIP__CreatePipelineOptions_exceptionFlags="TRACE_DEPTH|STACK_OVERFLOW"
    export Ctx=INFO  # set Ctx::LEVEL to see optix kernel callback logging
    export CSGOptiX__launch_DEBUG_PARAMS=1

    export OPTIX_CACHE_MAXSIZE=0   ## DONT USE THE CACHE

}
[ -n "$OPTIX_KERNEL_DEBUG" ] && optix_kernel_debug









anim_debug()
{
   type $FUNCNAME
   export SGLM__init_time_DUMP=1
   export SRecord__level=1  # dump record.desc

}
[ -n "$ANIM" ] && anim_debug




srcd=$HOME/.opticks/GEOM

External_CFBaseFromGEOM=${GEOM}_CFBaseFromGEOM
if [ -z "$NOXGEOM" -a -n "$GEOM" -a -n "${!External_CFBaseFromGEOM}" -a -d "${!External_CFBaseFromGEOM}" -a -f "${!External_CFBaseFromGEOM}/CSGFoundry/prim.npy" ]; then
    GEOM_METHOD="External GEOM setup : use NOXGEOM=1 to disable externally configured GEOM"
else
    source $srcd/GEOM.sh  ## sets GEOM envvar, use GEOM bash function to setup/edit
    GEOM_METHOD="local sourcing of ~/.opticks/GEOM/GEOM.sh"
fi

vv="GEOM_METHOD GEOM NOXGEOM External_CFBaseFromGEOM ${External_CFBaseFromGEOM}"
for v in $vv ; do printf "%40s : %s \n" "$v" "${!v}" ; done


srcs="EVT.sh MOI.sh ELV.sh SDR.sh CUR.sh VUE.sh"
for src in $srcs ; do
   script=$srcd/$src #2>/dev/null
   [ -f "$script" ] && source $script
   [ $? -ne 0 ] && echo $BASH_SOURCE ERROR SOURCING $script && exit 1
   [ -f "$script" ] && printf "%40s : %s\n" "$src" "$script"
done

# EVT.sh : optionally sets EVT name and corresponding AFOLD BFOLD where event arrays are loaded from
# MOI.sh : optionally sets MOI envvar, controlling initial view, use MOI bash function to setup/edit
# ELV.sh : optionally set ELV envvar controlling included/excluded LV by name
# SDR.sh : optionally configure OpenGL shader
# CUR.sh : optionally configure current context file writing
# VUE.sh : optionally sets view param EYE, LOOK, UP etc..

if [ ! -f "$srcd/VUE.sh" ]; then

    printf "$BASH_SOURCE : setting VUE param \n"

    #eye=1000,1000,1000
    #eye=3.7878,3.7878,3.7878
    #eye=-1,-1,0
    #eye=-1,0,0
    #eye=1,0,0
    eye=0,1,0
    #eye=3,0,0
    #eye=3,0,-1.5
    #eye=0,3,-1.5
    #eye=0,-1,0
    #eye=-1,-1,3
    #eye=-1,-1,3

    look=0,0,0

    up=0,0,1
    #up=0,0,-1    ## inverted is useful for PMT


    wh=2560,1440
    fullscreen=0

    zoom=1
    tmin=0.5
    cam=perspective
    #cam=orthographic   # needs work to set param to make view start closer to perspective

    #escale=asis
    escale=extent

    traceyflip=0


    vizmask=t    # 0xff default, no masking
    #vizmask=t0  # 0xfe mask global, only instanced geometry in both OpenGL and OptiX renders



    export WH=${WH:-$wh}
    export FULLSCREEN=${FULLSCREEN:-$fullscreen}

    export ESCALE=${ESCALE:-$escale}
    export EYE=${EYE:-$eye}
    export LOOK=${LOOK:-$look}
    export UP=${UP:-$up}
    export ZOOM=${ZOOM:-$zoom}
    export TMIN=${TMIN:-$tmin}
    export CAM=${CAM:-$cam}
    export TRACEYFLIP=${TRACEYFLIP:-$traceyflip}

    ## VIZMASK may be ssst.sh ONLY ?
    export VIZMASK=${VIZMASK:-$vizmask}


    nameprefix=${SCRIPT}_
    nameprefix=${nameprefix}_eye_${EYE}_
    nameprefix=${nameprefix}_zoom_${ZOOM}_
    nameprefix=${nameprefix}_tmin_${TMIN}_

    # moi appended within CSGOptiX::render_snap ?
    export NAMEPREFIX=$nameprefix
    ## NAMEPREFIX used in CSGOptiX::getRenderStemDefault


    topline="ESCALE=$ESCALE EYE=$EYE TMIN=$TMIN MOI=$MOI ZOOM=$ZOOM CAM=$CAM $SCRIPT.sh "
    botline="$(date)"
    export TOPLINE=${TOPLINE:-$topline}
    export BOTLINE=${BOTLINE:-$botline}

    #export CSGOptiXRenderInteractiveTest__SGLM_DESC=1
    #export SGLFW__DEPTH=1   # dump _depth.jpg together with screenshots


    soptix__handle=-1  # default, full geometry
    #soptix__handle`=0  #  only non-instanced global geometry
    #soptix__handle=1  #  single CSGSolid
    #soptix__handle=2  #
    export SOPTIX__HANDLE=${SOPTIX__HANDLE:-$soptix__handle}

    #export SOPTIX_Options__LEVEL=1

fi





TMP=${TMP:-/tmp/$USER/opticks}

export PBAS=${TMP}/    # note trailing slash
export BASE=$TMP/GEOM/$GEOM/$bin
export LOGDIR=$BASE
mkdir -p $LOGDIR
cd $LOGDIR

LOG=$bin.log

vv="bin which_bin GEOM MOI MOI_NOTE EMM ELV ELV_NAME ELV_NOTE TMIN VUE EYE LOOK UP ZOOM LOGDIR BASE PBAS NAMEPREFIX OPTICKS_HASH TOPLINE BOTLINE CUDA_VISIBLE_DEVICES"
vv="$vv AFOLD AFOLD_RECORD_SLICE BFOLD BFOLD_RECORD_SLICE _CUR"

Resolve_CFBaseFromGEOM()
{
   : LOOK FOR CFBase directory containing CSGFoundry geometry
   : HMM COULD PUT INTO GEOM.sh TO AVOID DUPLICATION ? BUT TOO MUCH HIDDEN ?
   : G4CXOpticks_setGeometry_Test GEOM TAKES PRECEDENCE OVER .opticks/GEOM
   : HMM : FOR SOME TESTS WANT TO LOAD GDML BUT FOR OTHERS CSGFoundry
   : to handle that added gdml resolution to eg g4cx/tests/GXTestRunner.sh

   local External_CFBaseFromGEOM=${GEOM}_CFBaseFromGEOM

   local A_CFBaseFromGEOM=$HOME/.opticks/GEOM/$GEOM
   local B_CFBaseFromGEOM=$TMP/G4CXOpticks_setGeometry_Test/$GEOM
   local C_CFBaseFromGEOM=/cvmfs/opticks.ihep.ac.cn/.opticks/GEOM/$GEOM

   local TestPath=CSGFoundry/prim.npy
   local GDMLPathFromGEOM=$HOME/.opticks/GEOM/$GEOM/origin.gdml


    if [ -d "${!External_CFBaseFromGEOM}" -a -f "${!External_CFBaseFromGEOM}/$TestPath" ]; then
        echo $BASH_SOURCE : USING EXTERNALLY SETUP GEOMETRY ENVIRONMENT : EG FROM OJ DISTRIBUTION
    elif [ -d "$A_CFBaseFromGEOM" -a -f "$A_CFBaseFromGEOM/$TestPath" ]; then
        export ${GEOM}_CFBaseFromGEOM=$A_CFBaseFromGEOM
        echo $BASH_SOURCE : FOUND A_CFBaseFromGEOM $A_CFBaseFromGEOM containing $TestPath
    elif [ -d "$B_CFBaseFromGEOM" -a -f "$B_CFBaseFromGEOM/$TestPath" ]; then
        export ${GEOM}_CFBaseFromGEOM=$B_CFBaseFromGEOM
        echo $BASH_SOURCE : FOUND B_CFBaseFromGEOM $B_CFBaseFromGEOM containing $TestPath
    elif [ -d "$C_CFBaseFromGEOM" -a -f "$C_CFBaseFromGEOM/$TestPath" ]; then
        export ${GEOM}_CFBaseFromGEOM=$C_CFBaseFromGEOM
        echo $BASH_SOURCE : FOUND C_CFBaseFromGEOM $C_CFBaseFromGEOM containing $TestPath
    elif [ -f "$GDMLPathFromGEOM" ]; then
        export ${GEOM}_GDMLPathFromGEOM=$GDMLPathFromGEOM
        echo $BASH_SOURCE : FOUND GDMLPathFromGEOM $GDMLPathFromGEOM
    else
        echo $BASH_SOURCE : NOT-FOUND A_CFBaseFromGEOM $A_CFBaseFromGEOM containing $TestPath
        echo $BASH_SOURCE : NOT-FOUND B_CFBaseFromGEOM $B_CFBaseFromGEOM containing $TestPath
        echo $BASH_SOURCE : NOT-FOUND C_CFBaseFromGEOM $C_CFBaseFromGEOM containing $TestPath
        echo $BASH_SOURCE : NOT-FOUND GDMLPathFromGEOM $GDMLPathFromGEOM
    fi
}
Resolve_CFBaseFromGEOM


# NB EVT is not necessaryily used to pick between SEvt AFOLD/BFOLD it can just be a name to identify context of some snapshots
_CUR=GEOM/$GEOM/$SCRIPT/$EVT

if [ "${arg/info}" != "$arg" ]; then
   for v in $vv ; do printf "%20s : %s \n" "$v" "${!v}" ; done
fi

ff="${GEOM}_CFBaseFromGEOM AFOLD BFOLD"
if [[ "$arg" =~ ls ]]; then
    for f in $ff ; do printf "ls -alst %s\n" "$f" && ls -alst ${!f} ; done
fi


if [ "${arg/open}" != "$arg" ]; then
    # open to define current context string which controls where screenshots are copied to by ~/j/bin/pic.sh
    ## HMM : maybe should not overwrite when prefixing ?
    echo $BASH_SOURCE CUR_open ${_CUR}
    CUR_open ${_CUR}

    # second time argument like 11:00 to back date the context to include earlier snaps
    if [ -n "$arg2" ]; then
        echo $BASH_SOURCE CUR_touch "$arg2" \# use pic to see which snaps are included in the contect
        CUR_touch "$arg2"
    else
        echo $BASH_SOURCE arg2 needs to be a datetime accepted by CUR_touch eg "cxr_min.sh open 11:00" OR "cxr_min.sh open \"Fri Aug 22 11:00\" "
    fi
fi

if [ "${arg/run}" != "$arg" ]; then
   if [ -f "$LOG" ]; then
       echo $BASH_SOURCE : run : delete prior LOG $LOG
       rm "$LOG"
   fi
   $bin
   [ $? -ne 0 ] && echo $BASH_SOURCE run error && exit 1
fi

if [ "${arg/dbg}" != "$arg" ]; then
   if [ -f "$LOG" ]; then
       echo $BASH_SOURCE : dbg : delete prior LOG $LOG
       rm "$LOG"
   fi
   ## use installed script, not the source one so works from distribution
   source dbg__.sh
   dbg__ $bin
   [ $? -ne 0 ] && echo $BASH_SOURCE dbg error && exit 1
fi

if [ "${arg/gdb}" != "$arg" ]; then
   if [ -f "$LOG" ]; then
       echo $BASH_SOURCE : gdb : delete prior LOG $LOG
       rm "$LOG"
   fi
   gdb -ex "watch SGLM::UP.w" -ex r  $bin
   [ $? -ne 0 ] && echo $BASH_SOURCE gdb error && exit 1
fi


if [ "${arg/close}" != "$arg" ]; then
    # close to invalidate the context
    CUR_close
fi


