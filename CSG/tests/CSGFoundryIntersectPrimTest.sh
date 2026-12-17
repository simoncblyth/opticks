#!/usr/bin/env bash
usage(){ cat << EOU


GPI=3249 ~/o/CSG/tests/CSGFoundryIntersectPrimTest.sh
GPI=3249 ~/o/CSG/tests/CSGFoundryIntersectPrimTest.sh pdb

GPI=4 ~/o/CSG/tests/CSGFoundryIntersectPrimTest.sh
GPI=4 NUM=1000000 ~/o/CSG/tests/CSGFoundryIntersectPrimTest.sh



EOU
}


cd $(dirname $(realpath $BASH_SOURCE))

name=CSGFoundryIntersectPrimTest
bin=$name
script=$name.py

source $HOME/.opticks/GEOM/GEOM.sh

export FOLD=/tmp/$USER/opticks/$name
mkdir -p $FOLD

defarg="info_run_pdb"
arg=${1:-$defarg}

vv="BASH_SOURCE name bin script FOLD defarg arg GPI"

if [[ "$arg" =~ info ]]; then
   for v in $vv ; do printf "%30s : %s\n" "$v" "${!v}" ; done
fi

if [[ "$arg" =~ run ]]; then
   $bin
   [ $? -ne 0 ] && echo $BASH_SOURCE - run error && exit 1
fi

if [[ "$arg" =~ pdb ]]; then
   ${IPYTHON:-ipython} --pdb -i $script
   [ $? -ne 0 ] && echo $BASH_SOURCE - pdb error && exit 2
fi



