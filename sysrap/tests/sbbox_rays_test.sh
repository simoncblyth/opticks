#!/bin/bash
usage(){ cat << EOU
sbbox_rays_test.sh
====================

~/o/sysrap/tests/sbbox_rays_test.sh

EOU
}

cd $(dirname $(realpath $BASH_SOURCE))

name=sbbox_rays_test

tmp=/tmp/$USER/opticks
TMP=${TMP:-$tmp}
export FOLD=$TMP/$name
mkdir -p $FOLD

bin=$FOLD/$name

cuda_prefix=/usr/local/cuda
CUDA_PREFIX=${CUDA_PREFIX:-$cuda_prefix}

gcc $name.cc \
     -I.. \
     -I${CUDA_PREFIX}/include \
     -std=c++17 \
     -lstdc++ -lm \
     -o $bin
[ $? -ne 0 ] && echo $BASH_SOURCE : build error && exit 1

$bin
[ $? -ne 0 ] && echo $BASH_SOURCE : run error && exit 2

exit 0

