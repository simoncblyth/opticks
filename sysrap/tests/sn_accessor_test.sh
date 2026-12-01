#!/bin/bash
usage(){ cat << EOU
sn_accessor_test.sh
=====================

~/o/sysrap/tests/sn_accessor_test.sh


EOU
}

cd $(dirname $(realpath $BASH_SOURCE))

name=sn_accessor_test

tmp=/tmp/$USER/opticks
export TMP=${TMP:-$tmp}
export FOLD=$TMP/$name
mkdir -p $FOLD

bin=$FOLD/$name
script=$name.py

#defarg="info_build_run_ana"
defarg="info_build_run"
arg=${1:-$defarg}



source $HOME/.opticks/GEOM/GEOM.sh

CFB=${GEOM}_CFBaseFromGEOM
export FOLD=${!CFB}/CSGFoundry/SSim/stree

base=$FOLD/_csg
#base=/tmp/blyth/opticks/U4TreeCreateTest/stree/_csg
#base=/tmp/U4Polycone_test/_csg

export BASE=${BASE:-$base}
export s_csg_level=0
export s_pool_level=0


vars="BASH_SOURCE tmp TMP bin script CFB FOLD BASE"

if [ "${arg/info}" != "$arg" ]; then
    for var in $vars ; do printf "%20s : %s \n" "$var" "${!var}" ; done
fi

if [ "${arg/build}" != "$arg" ]; then
    gcc $name.cc \
        ../sn.cc \
        ../s_tv.cc \
        ../s_pa.cc \
        ../s_bb.cc \
        ../s_csg.cc \
        -I.. \
        -I$OPTICKS_PREFIX/externals/glm/glm \
        -DWITH_CHILD \
        -g -std=c++17 -lstdc++ -o $bin
    [ $? -ne 0 ] && echo $BASH_SOURCE build error && exit 1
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
    [ $? -ne 0 ] && echo $BASH_SOURCE pdb error && exit 4
fi

if [ "${arg/ana}" != "$arg" ]; then
    ${PYTHON:-python} $script
    [ $? -ne 0 ] && echo $BASH_SOURCE ana error && exit 5
fi

exit 0

