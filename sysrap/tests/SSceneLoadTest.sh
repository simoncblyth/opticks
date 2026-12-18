#!/bin/bash
usage(){ cat << EOU
SSceneLoadTest.sh
===================

Loads persisted SScene and dumps the desc::

   ~/o/sysrap/tests/SSceneLoadTest.sh

pdb
   independent of SSceneLoadTest.cc
   loads (GPI) SMesh and CSGPrim bbox and 3D presents them using pyvista

   GPI=3102 ~/o/sysrap/tests/SSceneLoadTest.sh pdb


EOU
}

cd $(dirname $(realpath $BASH_SOURCE))

#test=desc
#test=descDetail
test=findSubMesh

export TEST=${TEST:-$test}

name=SSceneLoadTest
bin=$name
script=$name.py

source $HOME/.opticks/GEOM/GEOM.sh
source $HOME/.opticks/GEOM/ELV.sh
#unset ELV


_CFB=${GEOM}_CFBaseFromGEOM
export CFB=${!_CFB}



#sidx=0 # solid index
#pidx=2 # prim index within the solid
#export SIDX=${SIDX:-$sidx}
#export PIDX=${PIDX:-$pidx}
#unset SIDX
#unset PIDX

gpi=3102
export GPI=${GPI:-$gpi}



export FOLD=$CFB/CSGFoundry/SSim/scene/meshgroup/$SIDX/$PIDX
vars="BASH_SOURCE PWD GEOM ELV name bin TEST _CFB CFB SIDX PIDX GPI"

defarg=info_run
[ -n "$BP" ] && defarg="dbg"
arg=${1:-$defarg}

if [ "${arg/info}" != "$arg" ]; then
    for var in $vars ; do printf "%20s : %s \n" "$var" "${!var}" ; done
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
