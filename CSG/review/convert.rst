convert
==========

CSGFoundry is split into non-RPN (CBT) and RPN flavors
based on the mode::

    /**
    CSGFoundry::setMode
    ---------------------

    This is invoked on fd_alt from CSGFoundry::CreateFromSim

    **/


    void CSGFoundry::setMode(const char* mode_ )
    {
        mode = mode_ ? strdup(mode_) : nullptr ;
    }
    const char* CSGFoundry::getMode() const
    {
        return mode ;
    }

    bool CSGFoundry::isRPN() const
    {
        return mode && 0 == strcmp(mode, "RPN") ;
    }



The different foundry flavors are populated separately::


    CSGSolid* CSGImport::importSolidGlobal(int ridx, char ridx_type )
    {
        assert( ridx_type == 'R' || ridx_type == 'T' );  // remainder or triangulate

        std::string _rlabel = CSGSolid::MakeLabel(ridx_type,ridx) ;
        const char* rlabel = _rlabel.c_str();


        const std::vector<snode>* src = st->get_node_vector(ridx_type) ;
        assert( src );

        int num_src = src->size() ;

        LOG(LEVEL)
            << " ridx " << ridx
            << " ridx_type " << ridx_type
            << " rlabel " << rlabel
            << " num_src " << num_src
            ;

        std::array<float,6> bb = {} ;
        CSGSolid* so = fd->addSolid(num_src, rlabel);
        so->setIntent(ridx_type);

        for(int i=0 ; i < num_src ; i++)
        {
            int primIdx = i ;  // primIdx within the CSGSolid
            const snode& node = (*src)[primIdx] ;
            CSGPrim* pr = fd->isRPN() ? importPrim_RPN(primIdx, node) : importPrim( primIdx, node ) ;
            assert( pr );
            s_bb::IncludeAABB( bb.data(), pr->AABB() );
        }
        s_bb::CenterExtent( &(so->center_extent.x), bb.data() );
        return so ;
    }



