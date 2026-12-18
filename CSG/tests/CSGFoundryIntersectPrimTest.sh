#!/usr/bin/env bash
usage(){ cat << EOU
CSGFoundryIntersectPrimTest.sh : Compare three types of bbox
==============================================================

::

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


tri=0   #  0 : disable slow tri intersect
gpi=-1  # -1 : scan all        ,   >-1 check one - with higher stats
num=0   #  0 : default num_rays,   >0 set num_rays

export CSGFoundryIntersectPrim__TRI=${TRI:-$tri}
export CSGFoundryIntersectPrim__GPI=${GPI:-$gpi}
export CSGFoundryIntersectPrim__NUM=${NUM:-$num}

#unset CSGFoundryIntersectPrim__TRI
#unset CSGFoundryIntersectPrim__GPI
unset CSGFoundryIntersectPrim__NUM


source $HOME/.opticks/GEOM/GEOM.sh

export FOLD=/tmp/$USER/opticks/$name
mkdir -p $FOLD

defarg="info_run_pdb"
arg=${1:-$defarg}

vv="BASH_SOURCE name bin script FOLD defarg arg GPI CSGFoundryIntersectPrim__TRI CSGFoundryIntersectPrim__GPI CSGFoundryIntersectPrim__NUM"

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


