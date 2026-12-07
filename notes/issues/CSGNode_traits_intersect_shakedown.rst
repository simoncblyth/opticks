FIXED CSGNode_traits_intersect_shakedown
===========================================


alt_cbt intersects are discrepant - CSG fail, but alt_rpn and std_cbt are matching
----------------------------------------------------------------------------------

::

    inline void CSGFoundry_CreateFromSim_Intersect_Test::intersect()
    {
        LOG_IF(fatal, !bbrays) << " LVN envvar is required to pick a CSGPrim " ;
        if(!bbrays) return ;

        intersect_alt_rpn(0);
        intersect_alt_cbt(1);
        intersect_std_cbt(2);

        std::cout << bbrays->desc() << "\n" ;
        for(size_t j=0 ; j < isect_count.size() ; j++) std::cout << " isect_count[" << j << "] :"  << isect_count[j] << "\n" ;

        bbrays->save("$FOLD", LVN);
    }



FIXED alt_cbt intersects by realization that must always use the CBT flavor CSGFoundry with the CBT impl
----------------------------------------------------------------------------------------------------------


Added annotation to avoid this confusion::


    /**
    CSGFoundry::CreateFromSim
    ---------------------------

    Canonical invokation from on high : G4CXOpticks::setGeometry

    +---------------------------------+---------------------------------------------------------------+
    | CSG serialization order         |   Notes                                                       |
    +=================================+===============================================================+
    | CBT (Complete Binary Tree)      | longtime used, sparse for deep trees, many CSG_ZERO nodes,    |
    |                                 | root first, listnode prim tacked on the end after CBT nodes   |
    +---------------------------------+---------------------------------------------------------------+
    | RPN (Reverse Polish Notation)   | new contender, no CSG_ZERO padding nodes, root last,          |
    |                                 | listnode prim included inline amongst RPN nodes               |
    +---------------------------------+---------------------------------------------------------------+

    RPN is a distinct CSG serialization order separate from CBT,
    which requires separate intersection algorithms.

    While not technically required to divide on node type have avoided
    combinatoric explosion of intersection impl via simplifying assumptions:

    1. CBT intersection uses CSGNode, and corresponding CSGPrim from CBT flavor CSGFoundry
    2. RPN intersection uses srpn.h nodes collected within s_RPN.h instance within an RPN flavor CSGFoundry
       and also uses CSGPrim from the RPN flavor CSGFoundry

    * note that CSGPrim are used in both cases - which is a bit confusing

    Creation of the alt RPN CSGFoundry currently requires the below envvar with value "RPN"::

       export OPTICKS_CSG_ALT=RPN

    That causes CSGFoundry::CreateFromSim to create an additional alternative
    CSGFoundry instance with CSGNode serialization ordering changed to RPN instead
    of the normal CBT. Note that this does not only effect the CSGNode
    but also the CSGPrim, which are RPN specific as they must refer to different
    CSGNode.  Thus the entire alternative CSGFoundry must be used together
    with RPN intersection algorithms and srpn.h nodes.

    **/


    CSGFoundry* CSGFoundry::CreateFromSim() // static
    {
        const char* csg_alt = SGeoConfig::CSGAlt();
        LOG(LEVEL) << "[ csg_alt " << ( csg_alt ? csg_alt : "-" ) ;

        CSGFoundry* fd     = CreateFromSim_(nullptr);
        CSGFoundry* fd_alt = csg_alt ? CreateFromSim_(csg_alt) : nullptr ;
        fd->setAlt(fd_alt);

        LOG(LEVEL) << "]" ;
        return fd ;
    }

    /**
    CSGFoundry::CreateFromSim_
    ----------------------------

    Instanciation grabs the (SSim)sim instance

    **/


    CSGFoundry* CSGFoundry::CreateFromSim_(const char* csg_alt) // static
    {
        assert(SSim::Get() != nullptr);
        CSGFoundry* fd = new CSGFoundry ;
        if(csg_alt) fd->setMode(csg_alt);
        CSGImport*  im = new CSGImport(fd);
        im->import_();
        return fd ;
    }












sTopRock_domeAir - simple CSG tree without listnode - alt_cbt is discrepant
------------------------------------------------------------------------------


::

    LVN=sTopRock_domeAir ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh



    [sbbox_rays rays.size 3000000 ni 1000000 nj 3 ni*nj 3000000]
     isect_count[0] :551682
     isect_count[1] :939309
     isect_count[2] :551682
    [CSGFoundry_CreateFromSim_Intersect_Test
         LVN[sTopRock_domeAir]
        prim[CSGPrim numNode/node/tran/plan   3   10    6    0 sbtOffset/meshIdx/repeatIdx/primIdx    4    0    0    4 mn (-25000.000,-26760.000,-4270.000)  mx (31250.000,26760.000,49250.000) ]
    alt_prim[CSGPrim numNode/node/tran/plan   3    8    6    0 sbtOffset/meshIdx/repeatIdx/primIdx    4    0    0    4 mn (-25000.000,-26760.000,-4270.000)  mx (31250.000,26760.000,49250.000) ]
      samebb[Y]




::

     J=1 ~/o/CSG/tests/CSGFoundry_CreateFromSim_Intersect_Test.sh pdb



