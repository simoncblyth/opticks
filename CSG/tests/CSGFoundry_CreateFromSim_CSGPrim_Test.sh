#!/bin/bash
usage(){ cat << EOU
CSGFoundry_CreateFromSim_CSGPrim_Test.sh
==============================================

::

    ~/o/CSG/tests/CSGFoundry_CreateFromSim_CSGPrim_Test.sh


EOU
}

cd $(dirname $(realpath $BASH_SOURCE))


name=CSGFoundry_CreateFromSim_CSGPrim_Test
bin=$name
script=$name.py

mode=OLD
#mode=CBT
#mode=RPN
export OPTICKS_CSG_MODE=$mode
unset OPTICKS_CSG_MODE  # check default

# controls OLD/CBT/RPN flavor of the CSGFoundry::CreateFromSim geometry

source $HOME/.opticks/GEOM/GEOM.sh  ## sets GEOM envvar, use GEOM bash function to setup/edit
CFB=${GEOM}_CFBaseFromGEOM

export FOLD=/tmp/$USER/opticks/$name
mkdir -p $FOLD

vv="$vv BASH_SOURCE name bin script GEOM BASE FOLD check script LVID NDID scsg_level"

loglevel(){
   export CSGFoundry=INFO
   #export CSGImport=INFO
}
loglevel


defarg=info_run_pdb
arg=${1:-$defarg}



if [ "${arg/info}" != "$arg" ]; then
    for v in $vv ; do printf "%20s : %s \n" "$v" "${!v}" ; done
fi

if [ "${arg/run}" != "$arg" ]; then
    $bin
    [ $? -ne 0 ] && echo $BASH_SOURCE run error && exit 1
fi

if [ "${arg/dbg}" != "$arg" ]; then
    source dbg__.sh
    dbg__ $bin
    [ $? -ne 0 ] && echo $BASH_SOURCE dbg error && exit 2
fi

if [ "${arg/pdb}" != "$arg" ]; then
   ${IPYTHON:-ipython} --pdb -i $script
   [ $? -ne 0 ] && echo $BASH_SOURCE : pdb error && exit 1
fi

if [ "${arg/ana}" != "$arg" ]; then
   ${PYTHON:-python} $script
   [ $? -ne 0 ] && echo $BASH_SOURCE : ana error && exit 1
fi

exit 0

