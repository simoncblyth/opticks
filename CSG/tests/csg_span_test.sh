#!/bin/bash
usage(){ cat << EOU
csg_span_test.sh
=========================

~/o/CSG/tests/csg_span_test.sh


EOU
}


cd $(dirname $(realpath $BASH_SOURCE))

name=csg_span_test

test=ALL
export TEST=${TEST:-$test}

TMP=${TMP:-/tmp/$USER/opticks}
export FOLD=$TMP/$name
mkdir -p $FOLD
bin=$FOLD/$name

cuda_prefix=/usr/local/cuda
CUDA_PREFIX=${CUDA_PREFIX:-$cuda_prefix}

defarg="info_build_run"
arg=${1:-$defarg}

vars="BASH_SOURCE PWD TEST name TMP FOLD bin CUDA_PREFIX arg"

if [ "${arg/info}" != "$arg" ]; then
   for var in $vars ; do printf "%20s : %s \n" "$var" "${!var}" ; done
fi

if [ "${arg/build}" != "$arg" ]; then
    gcc \
       $name.cc \
       -std=c++17 -lstdc++ -lm \
       -I..  \
       -I${OPTICKS_PREFIX}/include/SysRap \
       -o $bin

    [ $? -ne 0 ] && echo $BASH_SOURCE : build error && exit 1
fi

if [ "${arg/run}" != "$arg" ]; then
    $bin
    [ $? -ne 0 ] && echo $BASH_SOURCE : run error && exit 2
fi

exit 0


