#!/usr/bin/env python
"""
CSGFoundry_CreateFromSim_CSGPrim_Test.py
=========================================

Compare bbox


"""
import numpy as np
from opticks.ana.fold import Fold

if __name__ == '__main__':
    f = Fold.Load(symbol="f")
    print(repr(f))

    bbd = f.bbs[:,0] - f.bbs[:,1]
    print("bbd\n", bbd)


