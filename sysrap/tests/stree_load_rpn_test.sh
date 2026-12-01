#!/bin/bash
usage(){ cat << EOU
stree_load_rpn_test.sh
=======================

~/o/sysrap/tests/stree_load_rpn_test.sh
~/o/sysrap/tests/stree_load_rpn_test.sh pdb

Note similarities between::

   sysrap/tests/stree_load_rpn_test.sh
   CSG/tests/csg_intersect_rpn_test.sh


EOU
}


cd $(dirname $(realpath $BASH_SOURCE))

#defarg="info_build_run_ana"
defarg="info_build_run"
[ -n "$LVID" ] && defarg="build_run"

arg=${1:-$defarg}

name=stree_load_rpn_test

tmp=/tmp/$USER/opticks
TMP=${TMP:-$tmp}

FOLD=$TMP/$name
mkdir -p $FOLD

bin=$FOLD/$name

script=$name.py

source $HOME/.opticks/GEOM/GEOM.sh
CFB=${GEOM}_CFBaseFromGEOM
export TREEFOLD=${!CFB}/CSGFoundry/SSim/stree

if [ ! -f "$TREEFOLD/nds.npy" ]; then
    echo $BASH_SOURCE : GEOM $GEOM
    echo $BASH_SOURCE : \${GEOM}_CFBaseFromGEOM ${GEOM}_CFBaseFromGEOM
    echo $BASH_SOURCE : CFB : $CFB
    echo $BASH_SOURCE : \${!CFB} : ${!CFB}
    echo $BASH_SOURCE : TREEFOLD $TREEFOLD
    echo $BASH_SOURCE : CFBaseFromGEOM directory MUST contain CSGFoundry/SSim/stree/nds.npy : THIS DOES NOT
    exit 1
fi



cuda_prefix=/usr/local/cuda
CUDA_PREFIX=${CUDA_PREFIX:-$cuda_prefix}

test=lvid
export TEST=${TEST:-$test}



vars="BASH_SOURCE tmp TMP GEOM CFB TREEFOLD MOI TEST TMPFOLD"


logging(){
    type $FUNCNAME
    export NPFold__load_DUMP=1
}
[ -n "$LOG" ] && logging



if [ "${arg/info}" != "$arg" ]; then
    for var in $vars ; do printf "%30s : %s \n" "$var" "${!var}" ; done
fi

if [ "${arg/build}" != "$arg" ]; then
    mkdir -p $(dirname $bin)

    gcc \
      $name.cc \
      ../s_tv.cc \
      ../s_bb.cc \
      ../s_pa.cc \
      ../sn.cc \
      ../s_csg.cc  \
      -g -std=c++17 -lstdc++ -lm -lssl -lcrypto \
      -DWITH_CHILD \
      -I.. \
      -I$CUDA_PREFIX/include \
      -I$OPTICKS_PREFIX/externals/glm/glm \
      -o $bin

    [ $? -ne 0 ] && echo $BASH_SOURCE build error with opt $opt && exit 1
fi



if [ "${arg/run}" != "$arg" ]; then
    $bin
    [ $? -ne 0 ] && echo $BASH_SOURCE run error && exit 2
fi

if [ "${arg/dbg}" != "$arg" ]; then
    source dbg__.sh
    dbg__ $bin
    [ $? -ne 0 ] && echo $BASH_SOURCE dbg error && exit 3
fi

if [ "${arg/pdb}" != "$arg" ]; then
    ${IPYTHON:-ipython} --pdb -i $script
    [ $? -ne 0 ] && echo $BASH_SOURCE ana error && exit 4
fi

if [ "${arg/ana}" != "$arg" ]; then
    ${PYTHON:-python} $script
    [ $? -ne 0 ] && echo $BASH_SOURCE ana error && exit 4
fi


exit 0

