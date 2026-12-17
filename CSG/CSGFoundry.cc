/**
CSGFoundry.cc
==============

CSGFoundry handles:

1. mechanics of creating CSGSolid/CSGPrim/CSGNode geometry model from stree/snode/sn
2. support API for CSGOptiX to convert CSGSolid/CSGPrim/CSGNode model into optix geometry
3. load/save of CSGSolid/CSGPrim/CSGNode geometry model + SSim
4. access to frame info - that should be elsewhere (stree) - and now mostly is

SSim
   On one level the sim member looks a bit like a passenger,
   but because it is serialized and saved together with the
   geom info it is expedient to be a member - so one folder
   can contain geom and physics info.

   Also note the relationshio between CSGFoundry and SSim is a bit mixed up
   because of the two possibilities:

   1. "Import" : create CSGFoundry from SSim/stree using CSGImport - always the initial way
   2. "Load"   : load previously created and persisted CSGFoundry + SSim from file system



Ideas for improved flexibility

When considering how to handle an alternate node model (like srpn.h) first
idea was to pare down CSGOptiX use of CSGFoundry to the SFoundry.h base API.
Such that could then create a CSGFoundryLite that fulfils SFoundry.h.

But considering how much CSGFoundry does that approach would duplicate
too much. Plus want the same persisted geometry directory to contain
both geometry models.

This makes me think the better approach is to partition off just
the "CSGGeometryModel" heart of CSGFoundry. With different model flavors
being alternative hearts - in separate folders (load/save managed with NPFold.h).

Perhaps SFoundry.h => SGeometryModel.h so CSGOptiX can consume either model.

To allow experiments with alternate models without infrastructure duplication,
CreateFromSim now creates an alternative foundry when the below envvar is defined::

    export OPTICKS_CSG_ALT=RPN

* also added alt pointer and mode member - to access the alt from the standard
* this is kinda awkward - but realistically if RPN succeeds will adopt it,
  so the awkwardness is temporary

**/


#include <iostream>
#include <iomanip>
#include <array>
#include <vector>
#include <set>
#include <map>
#include <algorithm>
#include <cstring>
#include <csignal>
#include <cstdlib>

#include <glm/glm.hpp>
#include <glm/gtx/string_cast.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "sstr.h"
#include "ssys.h"
#include "sproc.h"
#include "SProf.hh"
#include "SGLM.h"

#include "smeta.h"
#include "SSim.hh"

#include "spath.h"
#include "sdirectory.h"

#include "s_time.h"
#include "SBitSet.h"

#include "SEventConfig.hh"
#include "SGeoConfig.hh"
#include "NP.hh"
#include "NPFold.h"

#include "SEvt.hh"
#include "SSim.hh"
#include "SLOG.hh"

#include "scuda.h"
#include "sqat4.h"
#include "sframe.h"
#include "SLabel.h"
#include "SScene.h"

#include "OpticksCSG.h"
#include "SCSGMode.h"
#include "CSGSolid.h"

#include "CU.h"

#include "CSGFoundry.h"
#include "SName.h"

#include "CSGImport.h"
#include "CSGCopy.h"

#include "SDeviceGeometry.h"


#include "srpn.h"
#include "s_RPN.h"


const unsigned CSGFoundry::IMAX = 50000 ;

const plog::Severity CSGFoundry::LEVEL = SLOG::EnvLevel("CSGFoundry", "DEBUG" );
const int CSGFoundry::VERBOSE = ssys::getenvint("VERBOSE", 0);
const char* CSGFoundry::DUMP_LVN = ssys::getenvvar(CSGFoundry__DUMP_LVN);


std::string CSGFoundry::descComp() const
{
    std::stringstream ss ;
    ss << "CSGFoundry::descComp"
       << " sim " << ( sim ? sim->desc() : "" )
       ;
    std::string s = ss.str();
    return s ;
}



CSGFoundry* CSGFoundry::LAST_CREATED_INSTANCE = nullptr ;
CSGFoundry* CSGFoundry::Get(){ return LAST_CREATED_INSTANCE ; }


/**
CSGFoundry::CSGFoundry
------------------------

HMM: the dependency between CSGFoundry and SSim is a bit mixed up
because of the two possibilities:

1. "Import" : create CSGFoundry from SSim/stree using CSGImport
2. "Load"   : load previously created and persisted CSGFoundry + SSim from file system

sim(SSim) used to be a passive passenger of CSGFoundry but now that CSGFoundry
can be CSGImported from SSim it is no longer so passive.

**/


CSGFoundry::CSGFoundry()
    :
    meta(),
    rpn(new s_RPN),      // populated CSGImport::importNode when CSGFoundry::isRPN()
    sim(SSim::Get()),
    id(new SName(meshname)),   // SName takes a reference of the meshname vector of strings
    deepcopy_everynode_transform(true),
    last_added_solid(nullptr),
    last_added_prim(nullptr),
    last_added_node(nullptr),
    mtime(s_time::EpochSeconds()),
    fold(nullptr),
    cfbase(nullptr),
    geom(nullptr),
    loaddir(nullptr),
    origin(nullptr),
    elv(nullptr),
    save_opt(ssys::getenvvar(SAVE_OPT)),
    sibling(nullptr)
{
    LOG_IF(fatal, sim == nullptr) << "must SSim::Create before CSGFoundry::CSGFoundry " ;
    assert(sim);

    init();
    LAST_CREATED_INSTANCE = this ;
}

/**
CSGFoundry::init
-----------------

Without sufficient reserved the vectors may reallocate on any push_back invalidating prior pointers.
Yes, but generally indices are used rather than pointers to avoid this kinda issue.

**/
void CSGFoundry::init()
{
    solid.reserve(IMAX);
    prim.reserve(IMAX);
    node.reserve(IMAX);
    plan.reserve(IMAX);
    tran.reserve(IMAX);
    itra.reserve(IMAX);
    inst.reserve(IMAX);

    smeta::Collect(meta, "CSGFoundry::init");

    if(DUMP_LVN) sstr::Split(DUMP_LVN,',', dump_lvn);
}


bool CSGFoundry::is_dump_lvn(const char* lvn) const
{
    return dump_lvn.size() > 0 && sstr::MatchesElem(lvn, dump_lvn ) ;
}


std::string CSGFoundry::brief() const
{
    std::stringstream ss ;
    ss << "CSGFoundry::brief " << ( loaddir ? loaddir : "-" ) ;
    return ss.str();
}
std::string CSGFoundry::desc() const
{
    const char* CSGModeLabel = getCSGModeLabel();
    std::stringstream ss ;
    ss << "CSGFoundry "
       << " CSGMode " << getCSGMode()
       << " CSGModeLabel " << ( CSGModeLabel ? CSGModeLabel : "-" )
       << " num_total " << getNumSolidTotal()
       << " num_solid " << solid.size()
       << " num_prim " << prim.size()
       << " num_node " << node.size()
       << " num_plan " << plan.size()
       << " num_tran " << tran.size()
       << " num_itra " << itra.size()
       << " num_inst " << inst.size()
       << " gas " << gas.size()
       << " meshname " << meshname.size()
       << " mmlabel " << mmlabel.size()
       << " mtime " << mtime
       << " mtimestamp " << s_time::Format(mtime)
       << " sim " << ( sim ? "Y" : "N" )
       ;
    return ss.str();
}





std::string CSGFoundry::descSolid() const
{
    unsigned num_total = getNumSolidTotal();
    unsigned num_standard = getNumSolid(STANDARD_SOLID);
    unsigned num_oneprim  = getNumSolid(ONE_PRIM_SOLID);
    unsigned num_onenode  = getNumSolid(ONE_NODE_SOLID);
    unsigned num_deepcopy = getNumSolid(DEEP_COPY_SOLID);
    unsigned num_kludgebbox = getNumSolid(KLUDGE_BBOX_SOLID);

    std::stringstream ss ;
    ss << "CSGFoundry "
       << " total solids " << num_total
       << " STANDARD " << num_standard
       << " ONE_PRIM " << num_oneprim
       << " ONE_NODE " << num_onenode
       << " DEEP_COPY " << num_deepcopy
       << " KLUDGE_BBOX " << num_kludgebbox
       ;
    return ss.str();
}


std::string CSGFoundry::descMeshName() const
{
    std::stringstream ss ;

    ss << "CSGFoundry::descMeshName"
       << " meshname.size " << meshname.size()
       << std::endl ;
    for(unsigned i=0 ; i < meshname.size() ; i++)
        ss << std::setw(5) << i << " : " << meshname[i] << std::endl ;

    std::string s = ss.str();
    return s ;
}


unsigned CSGFoundry::getNumMeshes() const
{
    return meshname.size() ;
}
unsigned CSGFoundry::getNumMeshName() const
{
    return meshname.size() ;
}
unsigned CSGFoundry::getNumLV() const
{
    return meshname.size() ;
}




unsigned CSGFoundry::getNumSolidLabel() const
{
    return mmlabel.size() ;
}


int CSGFoundry::findSolidWithLabel(const char* q_mml) const
{
    return SLabel::FindIdxWithLabel(mmlabel, q_mml) ;
}


/**
CSGFoundry::isSolidTrimesh_posthoc_kludge
------------------------------------------

NB this was used for post-hoc triangulation of a compound solid
prior to implementation of more flexible forced triangulation at stree.h
level, see :doc:`/notes/issues/flexible_forced_triangulation`

This is used from CSGOptiX/SBT.cc::

    SBT::createGAS
    SBT::_getOffset
    SBT::getTotalRec
    SBT::descGAS
    SBT::createHitgroup


The effect is to configure the build of the OptiX geometry
to use triangulated geometry for some compound solids (1:1 with OptiX GAS).


Normally returns false indicating to use analytic solid setup,
can arrange to return true for some CSGSolid using envvar
with comma delimited mmlabel indicating to use approximate
triangulated geometry for those solids::

   export OPTICKS_SOLID_TRIMESH=1:sStrutBallhead,1:base_steel

**/
bool CSGFoundry::isSolidTrimesh_posthoc_kludge(int gas_idx) const
{
    const char* ls = SGeoConfig::SolidTrimesh() ;
    if(ls == nullptr) return false ;
    return SLabel::IsIdxLabelListed( mmlabel, gas_idx, ls, ',' );
}

/**
CSGFoundry::isSolidTrimesh
---------------------------

Returns true when getSolidIntent yields 'T'

**/


bool CSGFoundry::isSolidTrimesh(int gas_idx) const
{
    char intent = getSolidIntent(gas_idx);
    bool trimesh = intent == 'T' ;
    assert( intent == 'R' || intent == 'F' || intent == 'T' || intent == '\0'  );
    return trimesh ;
}



/**
CSGFoundry::CopyMeta
-----------------------

Note that there is no accounting for selections to changing the used
meshnames as the LV are regarded as fixed external things no matter
what selection is applied.

**/

void CSGFoundry::CopyMeta( CSGFoundry* dst, const CSGFoundry* src ) // static
{
    CopyCSGMode(  dst, src );
    CopyMeshName( dst, src );
    dst->mtime = src->mtime ;
}

void CSGFoundry::CopyMeshName( CSGFoundry* dst, const CSGFoundry* src ) // static
{
    assert( dst->meshname.size() == 0);
    src->getMeshName(dst->meshname);
    assert( src->meshname.size() == dst->meshname.size() );
}

void CSGFoundry::getMeshName( std::vector<std::string>& mname ) const
{
    for(unsigned i=0 ; i < meshname.size() ; i++)
    {
        const std::string& mn = meshname[i];
        mname.push_back(mn);
    }
}


/**
CSGFoundry::getPrimName
------------------------

For each prim use meshIdx to lookup the MeshName, which is the "LV" solid name.

After CSGFoundry.py:make_primIdx_meshname_dict
see notes/issues/cxs_2d_plotting_labels_suggest_meshname_order_inconsistency.rst

**/

void CSGFoundry::getPrimName( std::vector<std::string>& pname ) const
{
    unsigned num_prim = prim.size();
    for(unsigned i=0 ; i < num_prim ; i++)
    {
        const CSGPrim& pr = prim[i] ;
        unsigned midx = num_prim == 1 ? 0 : pr.meshIdx();  // kludge avoid out-of-range for single prim CSGFoundry

        if(midx == UNDEFINED)
        {
            pname.push_back("err-midx-undefined");   // avoid FAIL  with CSGMakerTest
        }
        else
        {
            const char* mname = getMeshName(midx);
            LOG(debug) << " primIdx " << std::setw(4) << i << " midx " << midx << " mname " << mname  ;
            pname.push_back(mname);
        }
    }
}

const char* CSGFoundry::getMeshName(unsigned midx) const
{
    bool in_range = midx < meshname.size() ;

    LOG_IF(fatal, !in_range) << " not in range midx " << midx << " meshname.size()  " << meshname.size()  ;
    assert(in_range);

    return meshname[midx].c_str() ;
}

const char* CSGFoundry::getLVName(unsigned lvid) const
{
    bool in_range = lvid < meshname.size() ;

    LOG_IF(fatal, !in_range) << " not in range lvid " << lvid << " meshname.size()  " << meshname.size()  ;
    assert(in_range);

    return meshname[lvid].c_str() ;
}






/**
CSGFoundry::findMeshIndex
--------------------------

SName::findIndex uses "name starts with query string" matching
so names like HamamatsuR12860sMask_virtual0x5f50520
can be matched without the pointer suffix.

HMM: but there are duplicate prefixes, so this aint a good approach.
It causes -1 for midx::

    CSGFoundry::descELV elv.num_bits 139 num_include 139 num_exclude 0
    INCLUDE:139

    p:  0:midx:  0:mn:sTopRock_domeAir
    p:  1:midx: -1:mn:sTopRock_dome
    p:  2:midx:  2:mn:sDomeRockBox
    p:  3:midx:  3:mn:PoolCoversub
    p:  4:midx:  4:mn:Upper_LS_tube
    p:  5:midx:  5:mn:Upper_Steel_tube

TODO: instead match against names with 0x suffix removed

**/

int CSGFoundry::findMeshIndex(const char* qname) const
{
    unsigned count = 0 ;
    int max_count = 1 ;
    int midx = id->findIndex(qname, count, max_count);
    return midx ;
}

/**
CSGFoundry::getMeshIndexWithName
----------------------------------


**/

int CSGFoundry::getMeshIndexWithName(const char* qname, bool startswith) const
{
    return id->findIndexWithName(qname, startswith) ;
}


int CSGFoundry::lookup_mtline(int mtindex) const
{
    assert(sim);
    return sim->lookup_mtline(mtindex) ;
}
std::string CSGFoundry::desc_mt() const
{
    assert(sim);
    return sim->desc_mt() ;
}




/**
CSGFoundry::getTree : Full analytic CSG geometry info
-------------------------------------------------------
**/
stree* CSGFoundry::getTree() const
{
    return sim ? sim->tree : nullptr ;
}


/**
CSGFoundry::getScene : Full triangulated geometry info
--------------------------------------------------------
**/
SScene* CSGFoundry::getScene() const
{
    return sim ? sim->get_scene() : nullptr ;
}

void CSGFoundry::setOverrideScene(SScene* _scene)
{
    assert( sim);
    const_cast<SSim*>(sim)->set_override_scene(_scene);
}


const std::string CSGFoundry::descELV2(const SBitSet* elv) const
{
    unsigned num_bits = elv->num_bits ;
    unsigned num_name = id->getNumName() ;
    assert( num_bits == num_name );

    std::stringstream ss ;
    ss << "CSGFoundry::descELV2"
       << " elv.num_bits " << num_bits
       << " id.getNumName " << num_name
       << std::endl
       ;

    for(int p=0 ; p < 2 ; p++)
    {
        for(unsigned i=0 ; i < num_bits ; i++)
        {
            bool is_set = elv->is_set(i);
            const char* n = id->getName(i);
            if( is_set == bool(p) )
            {
                ss << std::setw(3) << i << " "
                   << ( is_set ? "Y" : "N" )
                   << " [" << ( n ? n : "-" ) << "] "
                   << std::endl
                   ;
            }
        }
    }
    std::string str = ss.str();
    return str ;
}



/**
CSGFoundry::descELV
----------------------

TODO: move elsewhwre, as it all can be done with SBitSet and SName instances

**/

const std::string CSGFoundry::descELV(const SBitSet* elv) const
{
    std::vector<unsigned> include_pos ;
    std::vector<unsigned> exclude_pos ;
    elv->get_pos(include_pos, true );   // bit indices set
    elv->get_pos(exclude_pos, false);   // bit indices notset

    unsigned num_include = include_pos.size()  ;
    unsigned num_exclude = exclude_pos.size()  ;
    unsigned num_bits = elv->num_bits ;
    assert( num_bits == num_include + num_exclude );
    bool is_all_set = elv->is_all_set();

    std::stringstream ss ;
    ss << "CSGFoundry::descELV"
       << " elv.num_bits " << num_bits
       << " num_include " << num_include
       << " num_exclude " << num_exclude
       << " is_all_set " << is_all_set
       << std::endl
       ;

    ss << "INCLUDE:" << num_include << std::endl << std::endl ;
    for(unsigned i=0 ; i < num_include ; i++)
    {
        const unsigned& p = include_pos[i] ;
        const char* mn = getMeshName(p) ;
        int midx = findMeshIndex(mn);
        //assert( int(p) == midx );

        ss
            << "p:" << std::setw(3) << p << ":"
            << "midx:" << std::setw(3) << midx << ":"
            << "mn:" << mn << std::endl
            ;
    }

    ss << "EXCLUDE:" << exclude_pos.size() << std::endl << std::endl ;
    for(unsigned i=0 ; i < exclude_pos.size() ; i++)
    {
        const unsigned& p = exclude_pos[i] ;
        const char* mn = getMeshName(p) ;
        int midx = findMeshIndex(mn);
        //assert( int(p) == midx );

        ss
           << "p:" << std::setw(3) << p << ":"
           << "midx:" << std::setw(3) << midx << ":"
           << "mn:" << mn << std::endl
           ;
    }

    std::string str = ss.str();
    return str ;
}



void CSGFoundry::addMeshName(const char* name)
{
    meshname.push_back(name);
}

void CSGFoundry::addSolidMMLabel(const char* label)
{
    mmlabel.push_back(label);
}


const std::string& CSGFoundry::getSolidMMLabel(unsigned gas_idx) const
{
    assert( gas_idx < mmlabel.size() );
    return mmlabel[gas_idx] ;
}



void CSGFoundry::summary(const char* msg ) const
{
    LOG(info) << msg << std::endl << descSolids() ;
}

std::string CSGFoundry::descSolids() const
{
    unsigned num_solids = getNumSolid();
    std::stringstream ss ;
    ss
        << "CSGFoundry::descSolids"
        << " num_solids " << num_solids
        << std::endl
        ;

    for(unsigned i=0 ; i < num_solids ; i++)
    {
        const CSGSolid* so = getSolid(i);
        ss << " " << so->desc() << std::endl ;
    }
    std::string s = ss.str();
    return s ;
}

std::string CSGFoundry::descInstance() const
{
    std::vector<int>* idxs = ssys::getenv_vec<int>("IDX", nullptr, ',');

    std::stringstream ss ;
    if(idxs == nullptr)
    {
        ss << " no IDX " << std::endl ;
    }
    else
    {
        for(unsigned i=0 ; i < idxs->size() ; i++)
        {
            int idx = (*idxs)[i] ;
            ss << descInstance(idx) ;
        }
    }
    std::string s = ss.str();
    return s ;
}

/**
CSGFoundry::descInstance
---------------------------

::

    c ; IDX=0,10,100 METH=descInstance ./CSGTargetTest.sh remote


**/

std::string CSGFoundry::descInstance(unsigned idx) const
{
    std::stringstream ss ;
    ss << "CSGFoundry::descInstance"
       << " idx " << std::setw(7) << idx
       << " inst.size " << std::setw(7) << inst.size()
        ;

    if(idx >= inst.size() )
    {
        ss << " idx OUT OF RANGE " ;
    }
    else
    {
        const qat4& q = inst[idx] ;
        int ins_idx,  gas_idx, sensor_identifier, sensor_index ;
        q.getIdentity(ins_idx,  gas_idx, sensor_identifier, sensor_index );


        const CSGSolid* so = getSolid(gas_idx);

        ss << " idx " << std::setw(7) << idx
           << " ins " << std::setw(5) << ins_idx
           << " gas " << std::setw(2) << gas_idx
           << " s_ident " << std::setw(7) << sensor_identifier
           << " s_index " << std::setw(5) << sensor_index
           << " so " << so->desc()
           ;
    }
    ss << std::endl ;
    std::string s = ss.str();
    return s ;
}


std::string CSGFoundry::descInst(unsigned ias_idx_, unsigned long long emm ) const
{
    std::stringstream ss ;
    for(unsigned i=0 ; i < inst.size() ; i++)
    {
        const qat4& q = inst[i] ;
        int ins_idx,  gas_idx, sensor_identifier, sensor_index ;
        q.getIdentity(ins_idx,  gas_idx, sensor_identifier, sensor_index );

        bool gas_enabled = emm == 0ull ? true : ( emm & (0x1ull << gas_idx)) ;
        if( gas_enabled )
        {
            const CSGSolid* so = getSolid(gas_idx);
            ss
                << " i " << std::setw(5) << i
                << " ins " << std::setw(5) << ins_idx
                << " gas " << std::setw(2) << gas_idx
                << " s_identifier " << std::setw(7) << sensor_identifier
                << " s_index " << std::setw(5) << sensor_index
                << " so " << so->desc()
                << std::endl
                ;
        }
    }
    std::string s = ss.str();
    return s ;
}







/**
CSGFoundry::iasBB
--------------------

bbox of the IAS obtained by transforming the center_extent cubes of all instances
hmm: could get a smaller bbox by using the bbox and not the ce of the instances
need to add bb to solid...

**/

AABB CSGFoundry::iasBB(unsigned ias_idx_, unsigned long long emm ) const
{
    AABB bb = {} ;
    std::vector<float3> corners ;
    for(unsigned i=0 ; i < inst.size() ; i++)
    {
        const qat4& q = inst[i] ;

        int ins_idx,  gas_idx, sensor_identifier, sensor_index ;
        q.getIdentity(ins_idx,  gas_idx, sensor_identifier, sensor_index );


        bool gas_enabled = emm == 0ull ? true : ( emm & (0x1ull << gas_idx)) ;
        if( gas_enabled )
        {
            const CSGSolid* so = getSolid(gas_idx);
            corners.clear();
            AABB::cube_corners(corners, so->center_extent);
            q.right_multiply_inplace( corners, 1.f );
            for(int i=0 ; i < int(corners.size()) ; i++) bb.include_point(corners[i]) ;
        }
    }
    return bb ;
}



/**
CSGFoundry::getMaxExtent
---------------------------

Kinda assumes the solids are all close to origin. This tends to
work for a selection of one prim solids all from the same instance.

**/

float CSGFoundry::getMaxExtent(const std::vector<unsigned>& solid_selection) const
{
    float mxe = 0.f ;
    for(unsigned i=0 ; i < solid_selection.size() ; i++)
    {
        unsigned gas_idx = solid_selection[i] ;
        const CSGSolid* so = getSolid(gas_idx);
        float4 ce = so->center_extent ;
        if(ce.w > mxe) mxe = ce.w ;
        LOG(info) << " gas_idx " << std::setw(3) << gas_idx << " ce " << ce << " mxe " << mxe ;
    }
    return mxe ;
}

std::string CSGFoundry::descSolids(const std::vector<unsigned>& solid_selection) const
{
    std::stringstream ss ;
    ss << "CSGFoundry::descSolids solid_selection " << solid_selection.size() << std::endl ;
    for(unsigned i=0 ; i < solid_selection.size() ; i++)
    {
        unsigned gas_idx = solid_selection[i] ;
        const CSGSolid* so = getSolid(gas_idx);
        //float4 ce = so->center_extent ;
        //ss << " gas_idx " << std::setw(3) << gas_idx << " ce " << ce << std::endl ;
        ss << so->desc() << std::endl ;
    }
    std::string s = ss.str();
    return s ;
}

void CSGFoundry::gasCE(float4& ce, unsigned gas_idx ) const
{
    const CSGSolid* so = getSolid(gas_idx);
    ce.x = so->center_extent.x ;
    ce.y = so->center_extent.y ;
    ce.z = so->center_extent.z ;
    ce.w = so->center_extent.w ;
}

void CSGFoundry::gasCE(float4& ce, const std::vector<unsigned>& gas_idxs ) const
{
    unsigned middle = gas_idxs.size()/2 ;  // target the middle selected solid : what about even ?
    unsigned gas_idx = gas_idxs[middle];

    const CSGSolid* so = getSolid(gas_idx);
    ce.x = so->center_extent.x ;
    ce.y = so->center_extent.y ;
    ce.z = so->center_extent.z ;
    ce.w = so->center_extent.w ;
}




/**
CSGFoundry::iasCE
------------------

Finds BB of the IAS and uses that to fill in ce (CenterExtent).

**/


void CSGFoundry::iasCE(float4& ce, unsigned ias_idx_, unsigned long long emm ) const
{
    AABB bb = iasBB(ias_idx_, emm);
    bb.center_extent(ce) ;
}

float4 CSGFoundry::iasCE(unsigned ias_idx_, unsigned long long emm ) const
{
    float4 ce = make_float4( 0.f, 0.f, 0.f, 0.f );
    iasCE(ce, ias_idx_, emm );
    return ce ;
}


void CSGFoundry::dump() const
{
    LOG(info) << "[" ;
    dumpPrim();
    dumpNode();

    LOG(info) << "]" ;
}

void CSGFoundry::dumpSolid() const
{
    unsigned num_solid = getNumSolid();
    for(unsigned solidIdx=0 ; solidIdx < num_solid ; solidIdx++)
    {
        dumpSolid(solidIdx);
    }
}

void CSGFoundry::dumpSolid(unsigned solidIdx) const
{
    const CSGSolid* so = solid.data() + solidIdx ;
    int primOffset = so->primOffset ;
    int numPrim = so->numPrim  ;

    std::cout
        << " solidIdx " << std::setw(3) << solidIdx
        << so->desc()
        << " primOffset " << std::setw(5) << primOffset
        << " numPrim " << std::setw(5) << numPrim
        << std::endl
        ;

    for(int primIdx=so->primOffset ; primIdx < primOffset + numPrim ; primIdx++)
    {
        const CSGPrim* pr = prim.data() + primIdx ;
        int nodeOffset = pr->nodeOffset() ;
        int numNode = pr->numNode() ;

        std::cout
            << " primIdx " << std::setw(3) << primIdx << " "
            << pr->desc()
            << " nodeOffset " << std::setw(4) << nodeOffset
            << " numNode " << std::setw(4) << numNode
            << std::endl
            ;

        for(int nodeIdx=nodeOffset ; nodeIdx < nodeOffset + numNode ; nodeIdx++)
        {
            const CSGNode* nd = node.data() + nodeIdx ;
            std::cout << nd->desc() << std::endl ;
        }
    }
}

/**
CSGFoundry::gather_prim_bbox_float
------------------------------------

Analogous to SCSGPrimSpec::gather

**/

void CSGFoundry::gather_prim_bbox_float(std::vector<float>& out, unsigned solidIdx )
{
    const CSGSolid* so = getSolid(solidIdx);
    int primOffset = so->primOffset ;
    int numPrim = so->numPrim  ;

    unsigned size_in_floats = 6 ;
    out.resize( numPrim*size_in_floats );

    for(int i=0 ; i < numPrim ; i++)
    {
        int primIdx = primOffset + i ;  //  absolute primIdx
        const CSGPrim* pr = getPrim(primIdx) ;
        const float* aabb = pr->AABB();
        const float* src = aabb  ;

        float* dst = out.data() + size_in_floats*i ;
        memcpy(dst, src,  sizeof(float)*size_in_floats );
    }
}



int CSGFoundry::findSolidIdx(const char* label) const
{
    int idx = -1 ;
    if( label == nullptr ) return idx ;
    for(unsigned i=0 ; i < solid.size() ; i++)
    {
        const CSGSolid& so = solid[i];
        if(strcmp(so.label, label) == 0) idx = i ;
    }
    return idx ;
}


/**
CSGFoundry::findSolidIdx
--------------------------

Find multiple idx with labels starting with the provided string, eg "r1", "r2", "r1p" or "r2p"

This uses sstr:SimpleMatch which implements simple pattern matching with '$'
indicating the terminator forcing exact entire match of what is prior to the '$'

Q: why the awkward external solid_selection vector ?

**/

void CSGFoundry::findSolidIdx(std::vector<unsigned>& solid_idx, const char* label) const
{
    if( label == nullptr ) return ;

    std::vector<unsigned>& ss = solid_idx ;

    std::vector<std::string> elem ;
    sstr::Split(label, ',', elem );

    for(unsigned i=0 ; i < elem.size() ; i++)
    {
        const std::string& ele = elem[i] ;
        for(unsigned j=0 ; j < solid.size() ; j++)
        {
            const CSGSolid& so = solid[j];

            bool match = sstr::MatchToTerminator(so.label, ele.c_str()) ;
            unsigned count = std::count(ss.begin(), ss.end(), j );  // count if j is already collected
            if(match && count == 0) ss.push_back(j) ;
        }
    }

}

std::string CSGFoundry::descSolidIdx( const std::vector<unsigned>& solid_idx )
{
    std::stringstream ss ;
    ss << "(" ;
    for(int i=0 ; i < int(solid_idx.size()) ; i++) ss << solid_idx[i] << " " ;
    ss << ")" ;
    std::string s = ss.str() ;
    return s ;
}







void CSGFoundry::dumpPrim() const
{
    std::string s = descPrim();
    LOG(info) << s ;
}

std::string CSGFoundry::descPrim() const
{
    std::stringstream ss ;
    for(unsigned idx=0 ; idx < solid.size() ; idx++) ss << descPrim(idx);
    std::string s = ss.str();
    return s ;
}

std::string CSGFoundry::descPrim(unsigned solidIdx) const
{
    const CSGSolid* so = getSolid(solidIdx);
    assert(so);

    std::stringstream ss ;
    ss << std::endl << so->desc() << std::endl ;

    for(int primIdx=so->primOffset ; primIdx < so->primOffset+so->numPrim ; primIdx++)
    {
        const CSGPrim* pr = getPrim(primIdx) ;  // note absolute primIdx
        assert(pr) ;
        ss << "    primIdx " << std::setw(5) << primIdx << " : " << pr->desc() << std::endl ;
    }

    std::string s = ss.str();
    return s ;
}

/**
CSGFoundry::detailPrim
------------------------

Used from CSGPrimTest

**/

std::string CSGFoundry::detailPrim() const
{
    std::stringstream ss ;
    int numPrim = getNumPrim() ;
    assert( int(prim.size()) == numPrim );
    for(int primIdx=0 ; primIdx < std::min(10000, numPrim) ; primIdx++) ss << detailPrim(primIdx) << std::endl ;
    std::string s = ss.str();
    return s ;
}

/**
CSGFoundry::getPrimBoundary
----------------------------

Gets the boundary index of a prim.
Currently this gets the boundary from all CSGNode of the
prim and asserts that they are all the same.

TODO: a faster version that just gets from the first node

**/
int CSGFoundry::getPrimBoundary(unsigned primIdx) const
{
    const CSGPrim* pr = getPrim(primIdx);
    return getPrimBoundary_(pr) ;
}

int CSGFoundry::getPrimBoundary_( const CSGPrim* pr ) const
{
    int nodeOffset = pr->nodeOffset() ;
    int numNode = pr->numNode() ;
    std::set<unsigned> bnd ;
    for(int nodeIdx=nodeOffset ; nodeIdx < nodeOffset + numNode ; nodeIdx++)
    {
        const CSGNode* nd = getNode(nodeIdx);
        bnd.insert(nd->boundary());
    }
    assert( bnd.size() == 1 );
    int boundary = bnd.begin() == bnd.end() ? -1 : *bnd.begin() ;
    return boundary ;
}








void CSGFoundry::setPrimBoundary(unsigned primIdx, const char* bname )
{
    assert( sim );
    int bidx = sim->getBndIndex(bname);
    assert( bidx > -1 );
    setPrimBoundary(primIdx, bidx);
}

/**
CSGFoundry::setPrimBoundary
---------------------------------------

Sets the boundary index for all CSGNode from the *primIdx* CSGPrim.
This is intended for in memory changing of boundaries **within simple test geometries only**.

It would be unwise to apply this to full geometries and then persist the changed CSGFoundry
as that would be difficult to manage.

With full geometries the boundaries are set during geometry
translation in for example CSG_GGeo.

NB intersect identity is a combination of primIdx and instanceIdx so does not need to be set

**/


void CSGFoundry::setPrimBoundary(unsigned primIdx, unsigned boundary )
{
    const CSGPrim* pr = getPrim(primIdx);
    assert( pr );
    for(int nodeIdx=pr->nodeOffset() ; nodeIdx < pr->nodeOffset() + pr->numNode() ; nodeIdx++)
    {
        CSGNode* nd = getNode_(nodeIdx);
        nd->setBoundary(boundary);
    }
}





std::string CSGFoundry::detailPrim(unsigned primIdx) const
{
    const CSGPrim* pr = getPrim(primIdx);
    unsigned gasIdx = pr->repeatIdx();
    unsigned meshIdx = pr->meshIdx();
    unsigned pr_primIdx = pr->primIdx();
    const char* meshName = id->getName(meshIdx);

    int numNode = pr->numNode() ;
    int nodeOffset = pr->nodeOffset() ;
    int boundary = getPrimBoundary(primIdx);
    const char* bndName = sim ? sim->getBndName(boundary) : "-bd" ;

    float4 ce = pr->ce();


#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-truncation"
#endif

    std::stringstream ss ;
    ss
        << std::setw(10) << sstr::Format(" pri:%d", primIdx )
        << std::setw(10) << sstr::Format(" lpr:%d", pr_primIdx )
        << std::setw(8)  << sstr::Format(" gas:%d", gasIdx )
        << std::setw(8)  << sstr::Format(" msh:%d", meshIdx)
        << std::setw(8)  << sstr::Format(" bnd:%d", boundary)
        << std::setw(8)  << sstr::Format(" nno:%d", numNode )
        << std::setw(10)  << sstr::Format(" nod:%d", nodeOffset )
        << " ce "
        << "(" << std::setw(10) << std::fixed << std::setprecision(2) << ce.x
        << "," << std::setw(10) << std::fixed << std::setprecision(2) << ce.y
        << "," << std::setw(10) << std::fixed << std::setprecision(2) << ce.z
        << "," << std::setw(10) << std::fixed << std::setprecision(2) << ce.w
        << ")"
        << " meshName " << std::setw(15) << ( meshName ? meshName : "-" )
        << " bndName "  << std::setw(15) << ( bndName  ? bndName  : "-" )
        ;


#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

    std::string str = ss.str();
    return str ;
}




std::string CSGFoundry::descPrimSpec() const
{
    unsigned num_solids = getNumSolid();
    std::stringstream ss ;
    ss
        << "CSGFoundry::descPrimSpec"
        << " num_solids " << num_solids
        << std::endl
        ;

    for(unsigned i=0 ; i < num_solids ; i++) ss << descPrimSpec(i) << std::endl ;

    std::string s = ss.str();
    return s ;
}

std::string CSGFoundry::descPrimSpec(unsigned solidIdx) const
{
    unsigned gas_idx = solidIdx ;
    SCSGPrimSpec ps = getPrimSpec(gas_idx);
    return ps.desc() ;
}






void CSGFoundry::dumpPrim(unsigned solidIdx) const
{
    std::string s = descPrim(solidIdx);
    LOG(info) << std::endl << s ;
}


void CSGFoundry::getNodePlanes(std::vector<float4>& planes, const CSGNode* nd) const
{
    unsigned tc = nd->typecode();
    bool has_planes = CSG::HasPlanes(tc) ;
    if(has_planes)
    {
        for(unsigned planIdx=nd->planeIdx() ; planIdx < nd->planeIdx() + nd->planeNum() ; planIdx++)
        {
            const float4* pl = getPlan(planIdx);
            planes.push_back(*pl);
        }
    }
}


/**
CSGFoundry::getSolidPrim
----------------------------

Use *solidIdx* to get CSGSolid pointer *so* and then use
the *so->primOffset* together with *primIdxRel* to get the CSGPrim pointer.

**/

const CSGPrim*  CSGFoundry::getSolidPrim(unsigned solidIdx, unsigned primIdxRel) const
{
    const CSGSolid* so = getSolid(solidIdx);
    LOG_IF(fatal, so == nullptr) << "Failed to getSolid solidIdx " << solidIdx ;
    assert(so);

    unsigned primIdx = so->primOffset + primIdxRel ;
    const CSGPrim* pr = getPrim(primIdx);
    LOG_IF(fatal, pr == nullptr) << "Failed to getPrim primIdxRel " << primIdxRel ;
    assert(pr);

    return pr ;
}








void CSGFoundry::dumpNode() const
{
    LOG(info) << std::endl << descNode();
}

void CSGFoundry::dumpNode(unsigned solidIdx) const
{
    LOG(info) << std::endl << descNode(solidIdx);
}

std::string CSGFoundry::descNode() const
{
    std::stringstream ss ;
    for(unsigned idx=0 ; idx < solid.size() ; idx++) ss << descNode(idx) << std::endl ;
    std::string s = ss.str();
    return s ;
}

std::string CSGFoundry::descNode(unsigned solidIdx) const
{
    const CSGSolid* so = solid.data() + solidIdx ;
    //const CSGPrim* pr0 = prim.data() + so->primOffset ;
    //const CSGNode* nd0 = node.data() + pr0->nodeOffset() ;

    std::stringstream ss ;
    ss << std::endl << so->desc() << std::endl  ;

    for(int primIdx=so->primOffset ; primIdx < so->primOffset+so->numPrim ; primIdx++)
    {
        const CSGPrim* pr = prim.data() + primIdx ;
        int numNode = pr->numNode() ;
        for(int nodeIdx=pr->nodeOffset() ; nodeIdx < pr->nodeOffset()+numNode ; nodeIdx++)
        {
            const CSGNode* nd = node.data() + nodeIdx ;
            ss << "    nodeIdx " << std::setw(5) << nodeIdx << " : " << nd->desc() << std::endl ;
        }
    }

    std::string s = ss.str();
    return s ;
}

std::string CSGFoundry::descTran(unsigned solidIdx) const
{
    const CSGSolid* so = solid.data() + solidIdx ;
    //const CSGPrim* pr0 = prim.data() + so->primOffset ;
    //const CSGNode* nd0 = node.data() + pr0->nodeOffset() ;

    std::stringstream ss ;
    ss << std::endl << so->desc() << std::endl  ;

    for(int primIdx=so->primOffset ; primIdx < so->primOffset+so->numPrim ; primIdx++)
    {
        const CSGPrim* pr = prim.data() + primIdx ;
        int numNode = pr->numNode() ;
        for(int nodeIdx=pr->nodeOffset() ; nodeIdx < pr->nodeOffset()+numNode ; nodeIdx++)
        {
            const CSGNode* nd = node.data() + nodeIdx ;
            unsigned tranIdx = nd->gtransformIdx();

            const qat4* tr = tranIdx > 0 ? getTran(tranIdx-1) : nullptr ;
            const qat4* it = tranIdx > 0 ? getItra(tranIdx-1) : nullptr ;
            ss << "    tranIdx " << std::setw(5) << tranIdx << " : " << ( tr ? tr->desc('t') : "" ) << std::endl ;
            ss << "    tranIdx " << std::setw(5) << tranIdx << " : " << ( it ? it->desc('i') : "" ) << std::endl ;
        }
    }
    std::string s = ss.str();
    return s ;
}



const CSGNode* CSGFoundry::getSolidPrimNode(unsigned solidIdx, unsigned primIdxRel, unsigned nodeIdxRel) const
{
    const CSGPrim* pr = getSolidPrim(solidIdx, primIdxRel);
    assert(pr);
    unsigned nodeIdx = pr->nodeOffset() + nodeIdxRel ;
    const CSGNode* nd = getNode(nodeIdx);
    assert(nd);
    return nd ;
}



/**
CSGFoundry::getPrimSpec
----------------------

Provides the specification to access the AABB and sbtIndexOffset of all CSGPrim
of a CSGSolid.  The specification includes pointers, counts and stride.

NB PrimAABB is distinct from NodeAABB. Cannot directly use NodeAABB
because the number of nodes for each prim (node tree) varies meaning
that the strides are irregular.

Prim Selection
~~~~~~~~~~~~~~~~

HMM: Prim selection will also require new primOffset for all solids,
so best to implement it by spawning a new CSGFoundry with the selection applied.
Then the CSGFoundry code can stay the same just with different solid and prim
and applying the selection can be focussed into one static method.

HMM: but its not all of CSGFoundry that needs to have selection
applied its just the solid and prim. Could prune nodes and transforms
too, but probably not worthwhile.

How to implement ? Kinda like CSG_GGeo translation but starting
from another instance of CSGFoundry.

Also probably better to do enabledmergedmesh solid selection this
way too rather than smearing ok->isEnabledMergedMesh all over CSGOptiX/SBT
Better for SBT creation not to be mixed up with geometry selection.

**/

SCSGPrimSpec CSGFoundry::getPrimSpec(unsigned solidIdx) const
{
    SCSGPrimSpec ps = dgeom.prim ? getPrimSpecDevice(solidIdx) : getPrimSpecHost(solidIdx) ;
    LOG_IF(info, ps.device == false) << "WARNING using host PrimSpec, upload first " ;
    return ps ;
}
SCSGPrimSpec CSGFoundry::getPrimSpecHost(unsigned solidIdx) const
{
    const CSGSolid* so = solid.data() + solidIdx ;
    SCSGPrimSpec ps = CSGPrim::MakeSpec( prim.data(),  so->primOffset, so->numPrim ); ;
    ps.device = false ;
    return ps ;
}
SCSGPrimSpec CSGFoundry::getPrimSpecDevice(unsigned solidIdx) const
{
    assert( dgeom.prim );
    const CSGSolid* so = solid.data() + solidIdx ;  // get the primOffset from CPU side solid
    SCSGPrimSpec ps = CSGPrim::MakeSpec( dgeom.prim,  so->primOffset, so->numPrim ); ;
    ps.device = true ;
    return ps ;
}

void CSGFoundry::checkPrimSpec(unsigned solidIdx) const
{
    SCSGPrimSpec ps = getPrimSpec(solidIdx);
    LOG(info) << "[ solidIdx  " << solidIdx ;
    ps.downloadDump();
    LOG(info) << "] solidIdx " << solidIdx ;
}

void CSGFoundry::checkPrimSpec() const
{
    for(unsigned solidIdx = 0 ; solidIdx < getNumSolid() ; solidIdx++)
    {
        checkPrimSpec(solidIdx);
    }
}

const char* CSGFoundry::getSolidLabel_(int ridx) const
{
    const CSGSolid* so = getSolid(ridx);
    assert(so);
    return so ? so->label : nullptr ;
}


/**
CSGFoundry::getSolidIntent
---------------------------

**/


char CSGFoundry::getSolidIntent(int ridx) const
{
    const CSGSolid* so = getSolid(ridx);
    assert(so);
    return so ? so->getIntent() : '\0' ;
}


std::string CSGFoundry::descSolidIntent() const
{
    unsigned num_solid = getNumSolid() ;
    std::stringstream ss ;
    ss << "CSGFoundry::descSolidIntent num_solid " << num_solid << "\n" ;
    for(unsigned i=0 ; i < num_solid ; i++)
    {
        char slpx = getSolidIntent(i);
        const char* sl = getSolidLabel_(i);
        const std::string& smml = getSolidMMLabel(i) ;
        ss
           << " i " << std::setw(4) << i
           << " getSolidIntent " << std::setw(2) << slpx
           << " getSolidLabel_ " << std::setw(10) << ( sl ? sl : "-" )
           << " getSolidMMLabel " <<  smml
           << "\n"
           ;
    }
    std::string str = ss.str();
    return str ;
}



unsigned CSGFoundry::getNumSolid(int type_) const
{
    unsigned count = 0 ;
    for(unsigned i=0 ; i < solid.size() ; i++)
    {
        const CSGSolid* so = getSolid(i);
        if(so && so->type == type_ ) count += 1 ;
    }
    return count ;
}



unsigned CSGFoundry::getNumSolid() const {  return getNumSolid(STANDARD_SOLID); }
unsigned CSGFoundry::getNumSolidTotal() const { return solid.size(); }


unsigned CSGFoundry::getNumPrim_sumOverSolids() const
{
    int numPrimSum = 0 ;
    for(unsigned i=0 ; i < getNumSolid() ; i++)
    {
        const CSGSolid* so = getSolid(i);
        numPrimSum += so->numPrim ;
    }
    assert( numPrimSum == int(prim.size()) );
    return numPrimSum ;
}

unsigned CSGFoundry::getNumPrim() const  { return prim.size();  }
unsigned CSGFoundry::getNumNode() const  { return node.size(); }
unsigned CSGFoundry::getNumPlan() const  { return plan.size(); }
unsigned CSGFoundry::getNumTran() const  { return tran.size(); }
unsigned CSGFoundry::getNumItra() const  { return itra.size(); }
unsigned CSGFoundry::getNumInst() const  { return inst.size(); }

const CSGSolid*  CSGFoundry::getSolid(unsigned solidIdx) const { return solidIdx < solid.size() ? solid.data() + solidIdx  : nullptr ; }
const CSGPrim*   CSGFoundry::getPrim(unsigned primIdx)   const { return primIdx  < prim.size()  ? prim.data()  + primIdx  : nullptr ; }
const CSGNode*   CSGFoundry::getNode(unsigned nodeIdx)   const { return nodeIdx  < node.size()  ? node.data()  + nodeIdx  : nullptr ; }
CSGNode*         CSGFoundry::getNode_(unsigned nodeIdx)        { return nodeIdx  < node.size()  ? node.data()  + nodeIdx  : nullptr ; }

const float4*    CSGFoundry::getPlan(unsigned planIdx)   const { return planIdx  < plan.size()  ? plan.data()  + planIdx  : nullptr ; }
const qat4*      CSGFoundry::getTran(unsigned tranIdx)   const { return tranIdx  < tran.size()  ? tran.data()  + tranIdx  : nullptr ; }
const qat4*      CSGFoundry::getItra(unsigned itraIdx)   const { return itraIdx  < itra.size()  ? itra.data()  + itraIdx  : nullptr ; }
const qat4*      CSGFoundry::getInst(unsigned instIdx)   const { return instIdx  < inst.size()  ? inst.data()  + instIdx  : nullptr ; }






const CSGSolid*  CSGFoundry::getSolid_(int solidIdx_) const {
    unsigned solidIdx = solidIdx_ < 0 ? unsigned(solid.size() + solidIdx_) : unsigned(solidIdx_)  ;   // -ve counts from end
    return getSolid(solidIdx);
}

const CSGSolid* CSGFoundry::getSolidByName(const char* name) const  // caution stored labels truncated to 4 char
{
    unsigned missing = ~0u ;
    unsigned idx = missing ;
    for(unsigned i=0 ; i < solid.size() ; i++) if(strcmp(solid[i].label, name) == 0) idx = i ;
    assert( idx != missing );
    return getSolid(idx) ;
}

/**
CSGFoundry::getSolidIdx
----------------------

Without sufficient reserve allocation this is unreliable as pointers go stale on reallocations.

**/

unsigned CSGFoundry::getSolidIdx(const CSGSolid* so) const
{
    unsigned idx = ~0u ;
    for(unsigned i=0 ; i < solid.size() ; i++)
    {
       const CSGSolid* s = solid.data() + i ;
       LOG(info) << " i " << i << " s " << s << " so " << so ;
       if(s == so) idx = i ;
    }
    assert( idx != ~0u );
    return idx ;
}








/**
CSGFoundry::addNode_solidLocalNodeIdx
--------------------------------------

Provides a node index local to the currently "open" last_added_solid
which would be assigned to the next added node. Note how this index
counts right across potentially multiple prim.

I guess the contortions done here are historical to match across
the geometry transition from GGeo based wityhj GParts concatenation
through to CSGFoundry.

Q: What is the purpose of this within-the-solid-and-across-the-prim nodeIdx ?

**/

int CSGFoundry::addNode_solidLocalNodeIdx() const
{
    LOG_IF(fatal, !last_added_solid) << "must addSolid prior to addPrim and addNode " ;
    assert( last_added_solid );

    unsigned primOffset = last_added_solid->primOffset ;  // offset from when the solid was instanciated
    const CSGPrim* first_prim_of_last_added_solid = prim.data() + primOffset ;
    assert( first_prim_of_last_added_solid ) ;
    int nodeOffset = first_prim_of_last_added_solid->nodeOffset() ;

    int globalNodeIdx = node.size();
    int solidLocalNodeIdx = globalNodeIdx - nodeOffset ;

    return solidLocalNodeIdx ;
}


CSGNode* CSGFoundry::addNode(CSGNode nd)
{
    LOG_IF(fatal, !last_added_prim) << "must addPrim prior to addNode" ;
    assert( last_added_prim );

    unsigned globalNodeIdx = node.size() ;

    unsigned nodeOffset = last_added_prim->nodeOffset();
    unsigned numNode = last_added_prim->numNode();
    unsigned localNodeIdx = globalNodeIdx - nodeOffset ;

    bool ok_localNodeIdx = localNodeIdx < numNode ;
    LOG_IF(fatal, !ok_localNodeIdx)
        << " TOO MANY addNode FOR Prim "
        << " localNodeIdx " << localNodeIdx
        << " numNode " << numNode
        << " globalNodeIdx " << globalNodeIdx
        << " (must addNode only up to the declared numNode from the addPrim call) "
        ;
    assert( ok_localNodeIdx  );

    bool ok_globalNodeIdx = globalNodeIdx < IMAX  ;
    LOG_IF(fatal, !ok_globalNodeIdx)
        << " FATAL : OUT OF RANGE "
        << " globalNodeIdx " << globalNodeIdx
        << " IMAX " << IMAX
        ;
    assert( ok_globalNodeIdx );


    int solidLocalNodeIdx = addNode_solidLocalNodeIdx() ;  // depends on node.size so must call before below push_back

    node.push_back(nd);


    last_added_node = node.data() + globalNodeIdx ;

    last_added_node->setIndex( solidLocalNodeIdx );  // TRY AUTOMATIC CSGNode::index a.nix

    return last_added_node ;
}

/**
CSGFoundry::addNode
--------------------

Adds a zero node and returns pointer ready for population

**/

CSGNode* CSGFoundry::addNode()
{
    CSGNode nd = CSGNode::Zero() ;
    return addNode(nd);
}



/**
CSGFoundry::addNode
--------------------

Note that the planeIdx and planeNum of the CSGNode are
rewritten based on the number of planes for this nd
and the number of planes collected already into
the global plan vector.

Note that when pl and tr are nullptr this does very
little : essentially just occupying the slot in the foundry.

**/

CSGNode* CSGFoundry::addNode(CSGNode nd, const std::vector<float4>* pl, const Tran<double>* tr  )
{
    CSGNode* n = addNode(nd) ;
    unsigned num_planes = pl ? pl->size() : 0 ;
    if(num_planes > 0)
    {
        n->setTypecode(CSG_CONVEXPOLYHEDRON) ;
        n->setPlaneIdx(plan.size());
        n->setPlaneNum(num_planes);
        for(unsigned i=0 ; i < num_planes ; i++) addPlan((*pl)[i]);
    }
    if(tr)
    {
        unsigned trIdx = 1u + addTran(tr);  // 1-based idx, 0 meaning None
        n->setTransform(trIdx);
    }
    return n ;
}









/**
CSGFoundry::addNodes
----------------------

Pointer to the last added node is returned

**/

CSGNode* CSGFoundry::addNodes(const std::vector<CSGNode>& nds )
{
    unsigned idx = node.size() ;
    for(unsigned i=0 ; i < nds.size() ; i++)
    {
        const CSGNode& nd = nds[i];
        idx = node.size() ;     // number of nodes prior to adding this one
        assert( idx < IMAX );
        node.push_back(nd);
    }
    return node.data() + idx ;
}

CSGNode* CSGFoundry::addNode(AABB& bb, CSGNode nd )
{
    CSGNode* n = addNode(nd);
    bb.include_aabb( n->AABB() );
    return n ;
}

CSGNode* CSGFoundry::addNodes(AABB& bb, std::vector<CSGNode>& nds, const std::vector<const Tran<double>*>* trs  )
{
    if( trs == nullptr ) return addNodes(nds); // HUH: bb not updated

    unsigned num_nd = nds.size() ;
    unsigned num_tr = trs ? trs->size() : 0  ;
    if( num_tr > 0 ) assert( num_nd == num_tr );

    CSGNode* n = nullptr ;
    for(unsigned i=0 ; i < num_nd ; i++)
    {
        CSGNode& nd = nds[i];
        const Tran<double>* tr = trs ? (*trs)[i] : nullptr ;
        n = addNode(nd);
        if(tr)
        {
            bool transform_node_aabb = true ;
            addNodeTran(n, tr, transform_node_aabb );
        }
        bb.include_aabb( n->AABB() );
    }
    return n ;
}



/**
CSGFoundry::addPrimNodes
-------------------------

Trying to make adding prim nodes more self contained
and less fussy.  HMM: its rather difficult to do this
as addition of CSGSolid/CSGPrim/CSGNode have lots
of checks the additions happen in the prescribed order
and with the prescribed counts.

**/

CSGPrim* CSGFoundry::addPrimNodes(AABB& bb, const std::vector<CSGNode>& nds, const std::vector<const Tran<double>*>* trs )
{
    unsigned num_nd = nds.size();
    unsigned num_tr = trs ? trs->size() : 0 ;
    if( num_tr > 0 ) assert( num_nd == num_tr );

    int nodeOffset = -1 ;
    CSGPrim* pr = addPrim(num_nd, nodeOffset )  ;

    for(unsigned i=0 ; i < num_nd ; i++)
    {
        const CSGNode& nd = nds[i] ;
        const Tran<double>* tr = trs ? (*trs)[i] : nullptr ;
        CSGNode* n = addNode(nd);
        if(tr)
        {
            bool transform_node_aabb = true ;
            addNodeTran(n, tr, transform_node_aabb );
        }
        bb.include_aabb( n->AABB() );  // does this feel the transform ?
    }
    return pr ;
}



/**
CSGFoundry::addPlan
---------------------

Adds a float4 plane and returns pointer to it

**/

float4* CSGFoundry::addPlan(const float4& pl )
{
    unsigned idx = plan.size();
    assert( idx < IMAX );
    plan.push_back(pl);
    return plan.data() + idx ;
}



/**
CSGFoundry::addTran
---------------------

When tr argument is nullptr an identity transform is added.

**/

template<typename T>
unsigned CSGFoundry::addTran( const Tran<T>* tr  )
{
   return tr == nullptr ? addTran() : addTran_(tr);
}
template unsigned CSGFoundry::addTran<float>(const Tran<float>* ) ;
template unsigned CSGFoundry::addTran<double>(const Tran<double>* ) ;

template<typename T>
unsigned CSGFoundry::addTran_( const Tran<T>* tr  )
{
    qat4 t(glm::value_ptr(tr->t));  // narrowing when T=double
    qat4 v(glm::value_ptr(tr->v));
    unsigned idx = addTran(&t, &v);
    return idx ;
}

template unsigned CSGFoundry::addTran_<float>(const Tran<float>* ) ;
template unsigned CSGFoundry::addTran_<double>(const Tran<double>* ) ;

/**
CSGFoundry::addTran
--------------------

Adds transform and inverse to tran and itra and returns
their shared index.

**/

unsigned CSGFoundry::addTran( const qat4* tr, const qat4* it )
{
    unsigned idx = tran.size();   // size before push_back
    assert( tran.size() == itra.size()) ;
    tran.push_back(*tr);
    itra.push_back(*it);
    return idx ;
}

/**
CSGFoundry::addTran
----------------------

Add identity transform to tran and itra arrays and return index.

**/
unsigned CSGFoundry::addTran()
{
    qat4 t ;
    t.init();
    qat4 v ;
    v.init();
    unsigned idx = addTran(&t, &v);
    return idx ;
}

/**
CSGFoundry::addTranPlaceholder
-------------------------------

Adds transforms tran and itra if none have yet been added

**/
void CSGFoundry::addTranPlaceholder()
{
    unsigned idx = tran.size();   // size before push_back
    assert( tran.size() == itra.size()) ;
    if( idx == 0 )
    {
        addTran();
    }
}



/**
CSGFoundry::addNodeTran
------------------------

Adds transform and associates it to the CSGNode

IS THE BELOW TRUE ?::

    NB CSGNode::setTransform on freestanding CSGNode would
    almost certainly be a bug. For the transform association
    to be effective have to addTran first.

**/

template<typename T>
const qat4* CSGFoundry::addNodeTran( CSGNode* nd, const Tran<T>* tr, bool transform_node_aabb  )
{
    unsigned transform_idx = 1 + addTran(tr);      // 1-based idx, 0 meaning None
    nd->setTransform(transform_idx);
    const qat4* q = getTran(transform_idx-1u) ;   // storage uses 0-based

    if( transform_node_aabb )
    {
        q->transform_aabb_inplace( nd->AABB() );
    }
    return q ;
}


template const qat4* CSGFoundry::addNodeTran<float>(  CSGNode* nd, const Tran<float>* , bool ) ;
template const qat4* CSGFoundry::addNodeTran<double>( CSGNode* nd, const Tran<double>*, bool ) ;


void CSGFoundry::addNodeTran(CSGNode* nd )
{
    unsigned transform_idx = 1 + addTran();      // 1-based idx, 0 meaning None
    nd->setTransform(transform_idx);
}








/**
CSGFoundry::addInstance
------------------------

Used from CSGCopy::copy/CSGCopy::copySolidInstances
when copying a loaded CSGFoundry to apply a selection

stree.h/snode.h uses sensor_identifier -1 to indicate not-a-sensor, but
that is not convenient on GPU due to OptixInstance.instanceId limits.
Hence here make transition by adding 1 and treating 0 as not-a-sensor.

**/

void CSGFoundry::addInstance(const float* tr16, int gas_idx, int sensor_identifier, int sensor_index, bool firstcall )
{
    int sensor_identifier_u = 0 ;

    if( firstcall )
    {
        assert( sensor_identifier >= -1 );
        sensor_identifier_u = sensor_identifier + 1 ;
    }
    else
    {
        assert( sensor_identifier >= 0 );
        sensor_identifier_u = sensor_identifier  ;
    }
    assert( sensor_identifier_u >= 0 );


    qat4 instance(tr16) ;  // identity matrix if tr16 is nullptr
    int ins_idx = int(inst.size()) ;

    instance.setIdentity( ins_idx, gas_idx, sensor_identifier_u, sensor_index );

    LOG(debug)
        << " firstcall " << ( firstcall ? "YES" : "NO " )
        << " ins_idx " << ins_idx
        << " gas_idx " << gas_idx
        << " sensor_identifier " << sensor_identifier
        << " sensor_identifier_u " << sensor_identifier_u
        << " sensor_index " << sensor_index
        ;

    inst.push_back( instance );
}

/**
CSGFoundry::addInstanceVector
------------------------------

Canonical stack::

    G4CXOpticks::setGeometry
    CSGFoundry::CreateFromSim  (after U4Tree::Create within G4CXOpticks::setGeometry)
    CSGFoundry::importSim
    CSGImport::import
    CSGImport::importInst     (with argument stree::inst_f4 populated by stree::add_inst from snode::sensor_id)
    CSGFoundry::addInstanceVector

stree.h/snode.h uses sensor_identifier -1 to indicate not-a-sensor, but
that is not convenient on GPU due to OptixInstance.instanceId limits.
Hence here make transition by adding 1 and treating 0 as not-a-sensor,
with the sqat4::incrementSensorIdentifier method

The stree::inst_f4 is formed from the stree globals and factors by stree::add_inst

**/

void CSGFoundry::addInstanceVector( const std::vector<glm::tmat4x4<float>>& v_inst_f4 )
{
    assert( inst.size() == 0 );
    int num_inst = v_inst_f4.size() ;

    for(int i=0 ; i < num_inst ; i++)
    {
        const glm::tmat4x4<float>& inst_f4 = v_inst_f4[i] ;
        const float* tr16 = glm::value_ptr(inst_f4) ;
        qat4 instance(tr16) ;
        instance.incrementSensorIdentifier() ; // GPU side needs 0 to mean "not-a-sensor"
        inst.push_back( instance );
    }
}



void CSGFoundry::addInstancePlaceholder()
{
    const float* tr16 = nullptr ;
    int gas_idx = 0 ;    // from -1 : for single solid tests
    int sensor_identifier = -1 ;
    int sensor_index = -1 ;
    bool firstcall = true ;
    // CAUSES : sensor_identifier to be incremented
    // as on GPU need to use 0 for not-a-sensor NOT -1
    // (OptiX has bitlimits and -1 uses all bits)

    addInstance(tr16, gas_idx, sensor_identifier, sensor_index, firstcall );
}

/**
CSGFoundry::addPrim_solidLocalPrimIdx
--------------------------------------

Index that would be assigned to the next added prim
within the currently "open" last_added_solid

**/

int CSGFoundry::addPrim_solidLocalPrimIdx() const
{
    LOG_IF(fatal, !last_added_solid) << "must addSolid prior to addPrim" ;
    assert( last_added_solid );

    unsigned primOffset = last_added_solid->primOffset ;
    unsigned globalPrimIdx = prim.size();
    unsigned localPrimIdx = globalPrimIdx - primOffset ;
    return localPrimIdx ;
}


/**
CSGFoundry::addPrim
---------------------

Canonically invoked by CSGImport::importPrim_CBT and CSGImport::importPrim_RPN

Offsets counts for  node, tran and plan are
persisted into the CSGPrim.
Thus must addPrim prior to adding any node,
tran or plan needed for that prim.

The nodeOffset_ argument default of -1 signifies
to set the nodeOffset of the Prim to the count of
preexisting node size. This is appropriate when are
adding new nodes.

When reusing preexisting nodes, provide a nodeOffset_ argument > -1

**/

CSGPrim* CSGFoundry::addPrim(int num_node, int nodeOffset_ )
{
    LOG_IF(fatal, !last_added_solid) << "must addSolid prior to addPrim" ;
    assert( last_added_solid );

    unsigned primOffset = last_added_solid->primOffset ;
    unsigned numPrim    = last_added_solid->numPrim ;

    unsigned globalPrimIdx = prim.size();   // index of added prim within this CSGFoundry
    unsigned localPrimIdx = globalPrimIdx - primOffset ;   // index of added prim within the currently "open" solid
    int nodeOffset = nodeOffset_ < 0 ? int(node.size()) : nodeOffset_ ;

    bool in_global_range = globalPrimIdx < IMAX ;
    bool in_local_range = localPrimIdx < numPrim ;

    LOG_IF(fatal, !in_global_range )
        << " TOO MANY addPrim CALLS "
        << " globalPrimIdx " << globalPrimIdx
        << " IMAX " << IMAX
        << " in_global_range " << in_global_range
        ;
    assert( in_global_range );

    LOG_IF(fatal, !in_local_range)
        << " TOO MANY addPrim FOR SOLID "
        << " localPrimIdx " << localPrimIdx
        << " numPrim " << numPrim
        << " globalPrimIdx " << globalPrimIdx
        << " in_local_range " << in_local_range
        << " (must addPrim only up to to the declared numPrim from the prior addSolid call) "
        ;
    assert( in_local_range );


    CSGPrim pr = {} ;

    pr.setNumNode(num_node) ;
    pr.setNodeOffset(nodeOffset);
    pr.setSbtIndexOffset(localPrimIdx) ;  // NB must be localPrimIdx, globalPrimIdx was a bug
    pr.setMeshIdx(-1) ;                // metadata, that may be set by caller

    pr.setTranOffset(tran.size());     // HMM are tranOffset and planOffset used now that use global referencing  ?
    pr.setPlanOffset(plan.size());     // but still handy to keep them for debugging

    pr.setGlobalPrimIdx(globalPrimIdx);
    pr.setBoundary(-1);  // set later by caller CSGImport::importPrim

    // setPrimIdx invoked from caller CSGImport::importPrim


    prim.push_back(pr);

    last_added_prim = prim.data() + globalPrimIdx ;
    last_added_node = nullptr ;

    return last_added_prim  ;
}



const CSGSolid* CSGFoundry::findSolidWithPrim( const CSGPrim* pr ) const
{
    unsigned globalPrimIdx = pr->globalPrimIdx();
    return findSolidWithPrim_( globalPrimIdx );
}

const CSGSolid* CSGFoundry::findSolidWithPrim_( unsigned globalPrimIdx ) const
{
    unsigned num_solids = getNumSolid();
    const CSGSolid* match = nullptr ;
    unsigned match_count = 0 ;
    for(unsigned i=0 ; i < num_solids ; i++)
    {
        const CSGSolid* solid = getSolid(i);
        if(solid->containsPrim(globalPrimIdx))
        {
             match = solid ;
             match_count += 1 ;
        }
    }

    LOG_IF(fatal, match_count != 1 )
        << " globalPrimIdx " << globalPrimIdx
        << " match_count " << match_count
        << " match " << ( match ? match->desc() : "-" )
        ;

    return match_count == 1 ? match : nullptr ;
}

std::string CSGFoundry::desc_findSolidWithPrim() const
{
    int numPrim = getNumPrim() ;
    std::stringstream ss ;
    ss << "[CSGFoundry::desc_findSolidWithPrim numPrim " << numPrim << " CSGMode " << getCSGMode() << "\n"  ;
    const CSGSolid* so_transition = nullptr ;

    std::map<char, int> intent_count = {} ;

    for(int i=0 ; i < numPrim ; i++)
    {
        int primIdx = i ;
        const CSGPrim* pr = getPrim(primIdx);
        const CSGSolid* so = findSolidWithPrim(pr);
        assert(so);
        char intent = so->getIntent();
        assert( intent == 'R' || intent == 'F' || intent == 'T' );
        intent_count[intent] += 1 ;

        if( so != so_transition ) // only dump at transitions between solids
        {
            ss << " primIdx " << std::setw(6) << primIdx << " so " << so->desc() << "\n" ;
            so_transition = so ;
        }
    }
    ss << "]CSGFoundry::desc_findSolidWithPrim"
       << " numPrim " << numPrim
       << " R " << intent_count['R']
       << " F " << intent_count['F']
       << " T " << intent_count['T']
       << " R+F+T " << ( intent_count['R'] + intent_count['F'] + intent_count['T'] )
       << "\n"
       ;
    std::string str = ss.str() ;
    return str ;
}




/**
CSGFoundry::getMeshPrimCopies
------------------------------

Collect Prims with the supplied mesh_idx

**/
void CSGFoundry::getMeshPrimCopies(std::vector<CSGPrim>& select_prim, unsigned mesh_idx ) const
{
    CSGPrim::select_prim_mesh(prim, select_prim, mesh_idx);
}

void CSGFoundry::getMeshPrimPointers(std::vector<const CSGPrim*>& select_prim, unsigned mesh_idx ) const
{
    CSGPrim::select_prim_pointers_mesh(prim, select_prim, mesh_idx);
}

/**
CSGFoundry::getMeshPrim
------------------------

Selects prim pointers that match the *midx* mesh index
and then return the ordinal-th one of them.

midx
    mesh index
mord
    mesh ordinal

**/

const CSGPrim* CSGFoundry::getMeshPrim( unsigned midx, unsigned mord ) const
{
    std::vector<const CSGPrim*> select_prim ;
    getMeshPrimPointers(select_prim, midx );

    bool mord_in_range = mord < select_prim.size() ;
    if(!mord_in_range)
    {
        LOG(error)  << " midx " << midx << " mord " << mord << " select_prim.size " << select_prim.size() << " mord_in_range " << mord_in_range ;
        return nullptr ;
    }

    const CSGPrim* pr = select_prim[mord] ;
    return pr ;
}


/**
CSGFoundry::findPrimWithLVN
-----------------------------

**/


const CSGPrim* CSGFoundry::findPrimWithLVN( const char* lvn, unsigned mord ) const
{
    if(!lvn) return nullptr ;
    bool startswith = false ;
    int lvid = getMeshIndexWithName(lvn,startswith);
    LOG_IF(fatal, lvid < 0 ) << "failed to find lvid for name[" << ( lvn ? lvn : "-" ) << "]" ;
    if(lvid < 0) return nullptr ;

    unsigned midx = lvid ;
    const CSGPrim* prim = getMeshPrim(midx, mord );
    LOG(LEVEL)
        << "lvn[" << ( lvn ? lvn : "-" ) << "] "
        << "lvid:" << lvid << " "
        << "prim:[" << ( prim ? prim->desc() : "-" ) << "]"
        << "\n"
        ;

    return prim ;
}








/**
CSGFoundry::getNumMeshPrim
-----------------------------

Returns the number of prim with the *mesh_idx* in entire geometry.
Using CSGPrim::count_prim_mesh

The MOI mesh-ordinal values must always be less than the number of mesh prim.

**/
unsigned CSGFoundry::getNumMeshPrim(unsigned mesh_idx ) const
{
    return CSGPrim::count_prim_mesh(prim, mesh_idx);
}









/**
CSGFoundry::getNumSelectedPrimInSolid
--------------------------------------

Used by CSGCopy::copy

Iterates over the CSGPrim within the CSGSolid counting the
number selected based on whether the CSGPrim::meshIdx
is within the elv SBitSet.


**/

unsigned CSGFoundry::getNumSelectedPrimInSolid(const CSGSolid* solid, const SBitSet* elv ) const
{
    unsigned num_selected_prim = 0 ;
    for(int primIdx=solid->primOffset ; primIdx < solid->primOffset+solid->numPrim ; primIdx++)
    {
        const CSGPrim* pr = getPrim(primIdx);
        unsigned meshIdx = pr->meshIdx() ;
        bool selected = elv == nullptr ? true : elv->is_set(meshIdx) ;
        num_selected_prim += int(selected) ;
    }
    return num_selected_prim ;
}


/**
CSGFoundry::descMeshPrim
--------------------------

Presents table:

+----------+------------------+---------------+
| midx     |   numMeshPrim    |   meshName    |
+----------+------------------+---------------+


midx
   mesh index corresponding to lvIdx

numMeshPrim
   number of prim in entire geometry with this midx

meshName
   name coming from the source geometry


Notice that the meshName might not be unique, it is
merely obtained from the source geometry solid name.
In this case meshName addressing is not very useful
and it is necessary to address using the midx.

**/

std::string CSGFoundry::descMeshPrim() const
{
    std::stringstream ss ;
    unsigned numName = id->getNumName();
    ss
        << "CSGFoundry::descMeshPrim  id.numName " << numName << std::endl
        << std::setw(4) << "midx"
        << " "
        << std::setw(12) << "numMeshPrim"
        << " "
        << "meshName"
        << std::endl
        ;

    for(unsigned midx=0 ; midx < numName ; midx++)
    {
        const char* meshName = id->getName(midx);
        unsigned numMeshPrim = getNumMeshPrim(midx);
        ss
            << std::setw(4) << midx
            << " "
            << std::setw(12) << numMeshPrim
            << " "
            << meshName
            << std::endl
            ;
    }
    return ss.str();
}

std::string CSGFoundry::descPrimRange() const
{
    int num_solid = solid.size();
    std::stringstream ss ;
    ss << "[CSGFoundry::descPrimRange" << " num_solid " << std::setw(2) << num_solid << "\n" ;
    for(int i=0 ; i < num_solid ; i++ ) ss << descPrimRange(i) ;
    ss << "[CSGFoundry::descPrimRange" << " num_solid " << std::setw(2) << num_solid << "\n" ;
    std::string str = ss.str() ;
    return str ;
}




std::string CSGFoundry::descPrimRange(int solidIdx) const
{
    const CSGSolid& so = solid[solidIdx];
    std::string dr = CSGPrim::DescRange(prim.data(), so.primOffset, so.numPrim, &meshname) ;
    if(strlen(dr.c_str()) == 0) return "" ;

    std::stringstream ss ;
    ss
       << "[CSGFoundry::descPrimRange" << " solidIdx " << std::setw(2) << solidIdx
       << " so.primOffset " << std::setw(5) << so.primOffset
       << " so.numPrim " << std::setw(5) << so.numPrim
       << "\n"
       << dr
       << "\n"
       << "]CSGFoundry::descPrimRange" << " solidIdx " << std::setw(2) << solidIdx
       << "\n"
       ;

    std::string str = ss.str() ;
    return str ;
}


std::string CSGFoundry::comparePrimRange(int solidIdx, const SMeshGroup* mg) const
{
    const CSGSolid& so = solid[solidIdx];
    std::stringstream ss ;
    ss
       << "[CSGFoundry::comparePrimRange" << " solidIdx " << std::setw(2) << solidIdx
       << " so.primOffset " << std::setw(5) << so.primOffset
       << " so.numPrim " << std::setw(5) << so.numPrim
       << " mg " << ( mg ? "YES" : "NO " )
       << "\n"
       ;

    ss << CSGPrim::DescRange(prim.data(), so.primOffset, so.numPrim, &meshname, mg );

    ss << "]CSGFoundry::comparePrimRange" << " solidIdx " << std::setw(2) << solidIdx
       << "\n"
       ;

    std::string str = ss.str() ;
    return str ;
}



















/**
CSGFoundry::addSolid
----------------------

The Prim offset is persisted into the CSGSolid
thus must addSolid prior to adding any prim
for the solid.

The default primOffset_ argument of -1 signifies are about to
add fresh Prim and need to obtain the primOffset for the added solid
from the number of prim that have been collected previously.

Using a primOffset_ > -1 indicates that the added solid is reusing
already existing Prim (eg for debugging) and the primOffset should be
set from this argument.

**/

CSGSolid* CSGFoundry::addSolid(unsigned numPrim, const char* label, int primOffset_ )
{
    unsigned idx = solid.size();

    assert( idx < IMAX );

    int primOffset = primOffset_ < 0 ? prim.size() : primOffset_ ;

    CSGSolid so = CSGSolid::Make( label, numPrim , primOffset );

    solid.push_back(so);

    last_added_solid = solid.data() + idx  ;  // retain last_added_solid for getting the solid local primIdx
    last_added_prim = nullptr ;
    last_added_node = nullptr ;

    return last_added_solid ;
}



/**
CSGFoundry::addDeepCopySolid
-------------------------------

Used only from CSG_GGeo_Convert::addDeepCopySolid


TODO: will probably want to always add transforms as the point of making
deep copies is to allow making experimental changes to the copies
eg for applying progressive shrink scaling to check whether problems are caused
by bbox being too close to each other



**/
CSGSolid* CSGFoundry::addDeepCopySolid(unsigned solidIdx, const char* label )
{
    std::string cso_label = label ? label : CSGSolid::MakeLabel('d', solidIdx) ;

    LOG(info) << " cso_label " << cso_label ;
    std::cout << " cso_label " << cso_label << std::endl ;

    const CSGSolid* oso = getSolid(solidIdx);
    unsigned numPrim = oso->numPrim ;

    AABB solid_bb = {} ;
    CSGSolid* cso = addSolid(numPrim, cso_label.c_str());
    cso->type = DEEP_COPY_SOLID ;

    for(int primIdx=oso->primOffset ; primIdx < oso->primOffset+oso->numPrim ; primIdx++)
    {
        const CSGPrim* opr = prim.data() + primIdx ;

        unsigned numNode = opr->numNode()  ;
        int nodeOffset_ = -1 ; // as deep copying, -1 declares that will immediately add numNode new nodes

        AABB prim_bb = {} ;
        CSGPrim* cpr = addPrim(numNode, nodeOffset_ );

        cpr->setMeshIdx(opr->meshIdx());    // copy the metadata that makes sense to be copied
        cpr->setRepeatIdx(opr->repeatIdx());
        cpr->setPrimIdx(opr->primIdx());
        cpr->setGlobalPrimIdx(opr->globalPrimIdx());
        cpr->setBoundary(opr->boundary());

        for(int nodeIdx=opr->nodeOffset() ; nodeIdx < opr->nodeOffset()+opr->numNode() ; nodeIdx++)
        {
            const CSGNode* ond = node.data() + nodeIdx ;
            unsigned o_tranIdx = ond->gtransformIdx();

            CSGNode cnd = {} ;
            CSGNode::Copy(cnd, *ond );   // straight copy reusing the transform reference

            const qat4* tra = nullptr ;
            const qat4* itr = nullptr ;
            unsigned c_tranIdx = 0u ;

            if( o_tranIdx > 0 )
            {
                tra = getTran(o_tranIdx-1u) ;
                itr = getItra(o_tranIdx-1u) ;
            }
            else if( deepcopy_everynode_transform )
            {
                tra = new qat4 ;
                itr = new qat4 ;
            }

            if( tra && itr )
            {
                c_tranIdx = 1 + addTran(tra, itr);  // add fresh transforms, as this is deep copy
                std::cout
                    << " o_tranIdx " << o_tranIdx
                    << " c_tranIdx " << c_tranIdx
                    << " deepcopy_everynode_transform " << deepcopy_everynode_transform
                    << std::endl
                    ;
                std::cout << " tra  " << tra->desc('t') << std::endl ;
                std::cout << " itr  " << itr->desc('i') << std::endl ;
            }


            // TODO: fix this in CSGNode
            bool c0 = cnd.is_complement();
            //cnd.zeroTransformComplement();
            //cnd.setComplement(c0) ;
            //cnd.setTransform( c_tranIdx );
            cnd.setTransformComplement(c_tranIdx, c0);

            unsigned c_tranIdx2 = cnd.gtransformIdx() ;

            bool match = c_tranIdx2 == c_tranIdx ;
            if(!match) std::cout << "set/get transform fail c_tranIdx " << c_tranIdx << " c_tranIdx2 " << c_tranIdx2 << std::endl ;
            assert(match);


            cnd.setAABBLocal() ;  // reset to local with no transform applied
            if(tra)
            {
                tra->transform_aabb_inplace( cnd.AABB() );
            }
            prim_bb.include_aabb( cnd.AABB() );
            addNode(cnd);
        }                  // over nodes of the Prim

        cpr->setAABB(prim_bb.data());
        solid_bb.include_aabb(prim_bb.data()) ;
    }    // over Prim of the Solid

    cso->center_extent = solid_bb.center_extent() ;
    return cso ;
}


void CSGFoundry::DumpAABB(const char* msg, const float* aabb) // static
{
    int w = 4 ;
    LOG(info) << msg << " " ;
    LOG(info) << " | " ;
    for(int l=0 ; l < 3 ; l++) LOG(info) << std::setw(w) << *(aabb+l) << " " ;
    LOG(info) << " | " ;
    for(int l=0 ; l < 3 ; l++) LOG(info) << std::setw(w) << *(aabb+l+3) << " " ;
    LOG(info) << " | " ;
    for(int l=0 ; l < 3 ; l++) LOG(info) << std::setw(w) << *(aabb+l+3) - *(aabb+l)  << " " ;
    LOG(info) ;
}


const char* CSGFoundry::BASE = "$DefaultGeometryDir" ; // incorporates GEOM if defined
const char* CSGFoundry::RELDIR = "CSGFoundry"  ;
const char* CSGFoundry::RELDIR_RPN = "CSGFoundry_RPN"  ;
const char* CSGFoundry::getRELDIR() const
{
    //return isRPN() ? RELDIR_RPN : RELDIR ;
    return RELDIR ;
    // changing RELDIR is too extreme - instead carry CSGMode in metadata, not directory name
}


/**
CSGFoundry::getBaseDir
-------------------------

Returns value of CFBASE envvar if defined, otherwise resolves '$DefaultOutputDir' which
is for example /tmp/$USER/opticks/$GEOM/SProc::ExecutableName

**/

const char* CSGFoundry::getBaseDir(bool create) const
{
    const char* cfbase_default = spath::Resolve(BASE);
    const char* cfbase = ssys::getenvvar("CFBASE", cfbase_default );
    if(create && cfbase) sdirectory::MakeDirs(cfbase);
    return cfbase ? strdup(cfbase) : nullptr ;
}

void CSGFoundry::save() const
{
    const char* cfbase = getBaseDir(true) ;
    if( cfbase == nullptr )
    {
        LOG(fatal) << "cannot save unless CFBASE envvar defined or geom has been set " ;
        return ;
    }
    LOG(LEVEL) << " cfbase " << cfbase ;
    save(cfbase, getRELDIR() );
}




void CSGFoundry::save(const char* base, const char* rel) const
{
    if(rel == nullptr) rel = getRELDIR() ;
    std::stringstream ss ;
    ss << base << "/" << rel ;
    std::string dir = ss.str();
    save_(dir.c_str());
}

/**
CSGFoundry::saveAlt
-----------------------

Write geometry to $CFBaseAlt/CSGFoundry currently used as workaround so
that the python view of dynamic prim selection geometry can match
the actual uploaded geometry.

See notes/issues/primIdx-and-skips.rst
**/

void CSGFoundry::saveAlt() const
{
    const char* _path = "$CFBASE_ALT" ;
    const char* path = spath::Resolve(_path);
    bool unresolved = spath::LooksUnresolved( path, _path );

    LOG(LEVEL)
        << " _path[" << ( _path ? _path : "-" )
        << " path["  << (  path ?  path : "-" )
        << " unresolved " << ( unresolved ? "YES" : "NO " )
        ;

    LOG_IF(fatal, unresolved) << "cannot saveAlt as CFBASE_ALT unresolved" ;
    if(unresolved) return ;

    const char* cfbase_alt = path ;
    LOG(info)
        << " cfbase "     << ( cfbase     ? cfbase : "-" )
        << " cfbase_alt " << ( cfbase_alt ? cfbase_alt : "-" )
        ;

    save(cfbase_alt, getRELDIR());
}


/**
CSGFoundry::save_
------------------

* TODO : adopt NPFold for doing this

Have observed that whilst changing geometry this can lead to "mixed" exports
with the contents of CSGFoundry directory containing arrays from multiple exports.
The inconsistency causes crashes.

TODO: find way to avoid this, by deleting the folder ahead : or asserting on consistent time stamps
on loading

**/
void CSGFoundry::save_(const char* dir_) const
{
    const char* dir = spath::Resolve(dir_);
    LOG(LEVEL) << dir ;

    if(meshname.size() > 0 && save__("meshname")) NP::WriteNames( dir, "meshname.txt", meshname );

    std::vector<std::string> primname ;
    getPrimName(primname);
    if(primname.size() > 0 && save__("primname")) NP::WriteNames( dir, "primname.txt", primname );

    if(mmlabel.size() > 0 && save__("mmlabel"))  NP::WriteNames( dir, "mmlabel.txt", mmlabel );
    if(hasMeta() && save__("meta"))  U::WriteString( dir, "meta.txt", meta.c_str() );

    if(solid.size() > 0 && save__("solid")) NP::Write(dir, "solid.npy",  (int*)solid.data(),  solid.size(), 3, 4 );
    if(prim.size() > 0 && save__("prim"))  NP::Write(dir, "prim.npy",   (float*)prim.data(), prim.size(),   4, 4 );
    if(node.size() > 0 && save__("node"))  NP::Write(dir, "node.npy",   (float*)node.data(), node.size(),   4, 4 );
    if(plan.size() > 0 && save__("plan")) NP::Write(dir, "plan.npy",   (float*)plan.data(), plan.size(),   1, 4 );
    if(tran.size() > 0 && save__("tran")) NP::Write(dir, "tran.npy",   (float*)tran.data(), tran.size(),   4, 4 );
    if(itra.size() > 0 && save__("itra")) NP::Write(dir, "itra.npy",   (float*)itra.data(), itra.size(),   4, 4 );
    if(inst.size() > 0 && save__("inst")) NP::Write(dir, "inst.npy",   (float*)inst.data(), inst.size(),   4, 4 );

    if(rpn && !rpn->is_empty()) rpn->save(dir, "rpn");


    if(sim && save__("SSim"))
    {
        LOG(LEVEL) << " SSim::save " << dir ;
        const_cast<SSim*>(sim)->save(dir, SSim::RELDIR );
    }
    else
    {
        LOG(LEVEL) << " CANNOT SSim::save AS sim null " ;
    }
}



/**
CSGFoundry::serialize
----------------------


In principal the primname need not be saved - as the info
is duplicated within the lvid indices within the prim
which reference meshname : however it is expedient to
export for debugging and for easy python access to the names

**/

NPFold* CSGFoundry::serialize() const
{
    std::vector<std::string> primname ;
    getPrimName(primname);

    NPFold* fold = new NPFold ;
    fold->meta = meta ;

    NP* _solid = NPX::ArrayFromVec<int,   CSGSolid>( solid, 3, 4 ) ; _solid->names = mmlabel ;
    NP* _prim  = NPX::ArrayFromVec<float, CSGPrim>(  prim,  4, 4 ) ; _prim->names = primname ;
    NP* _node  = NPX::ArrayFromVec<float, CSGNode>(  node,  4, 4 ) ;
    NP* _plan  = NPX::ArrayFromVec<float, float4>(   plan,  1, 4 ) ;
    NP* _tran  = NPX::ArrayFromVec<float, qat4>(     tran,  4, 4 ) ;
    NP* _itra  = NPX::ArrayFromVec<float, qat4>(     itra,  4, 4 ) ;
    NP* _inst  = NPX::ArrayFromVec<float, qat4>(     inst,  4, 4 ) ;

    fold->add("meshname", NPX::Holder(meshname) );
    fold->add("solid", _solid );
    fold->add("prim" , _prim );
    fold->add("node" , _node );
    fold->add("plan" , _plan );
    fold->add("tran" , _tran );
    fold->add("itra" , _itra );
    fold->add("inst" , _inst );

    if(rpn && !rpn->is_empty()) fold->add_subfold("rpn", rpn->serialize() );

    NPFold* sim_top = sim->getTop();
    if(sim_top) fold->add_subfold(SSim::RELDIR, sim_top );

    return fold ;
}

void CSGFoundry::import_(const NPFold* fold)
{
    meta = fold->meta ;
    const NP* _meshname = fold->get("meshname");
    _meshname->get_names(meshname);
    NPX::VecFromArray<CSGSolid>(solid, fold->get("solid") );
    NPX::VecFromArray<CSGPrim>( prim,  fold->get("prim")  );
    NPX::VecFromArray<CSGNode>( node , fold->get("node")  );
    NPX::VecFromArray<float4>(  plan , fold->get("plan")  );
    NPX::VecFromArray<qat4>(    tran , fold->get("tran")  );
    NPX::VecFromArray<qat4>(    itra , fold->get("itra")  );
    NPX::VecFromArray<qat4>(    inst , fold->get("inst")  );

    NPFold* rpn_fold = fold->get_subfold("rpn");
    if(rpn_fold) rpn->import_(rpn_fold);

}

void CSGFoundry::save2(const char* dir_) const
{
    NPFold* fold = serialize();
    const char* dir = spath::Resolve(dir_);
    fold->save(dir);
}
void CSGFoundry::load2(const char* dir_)
{
    const char* dir = spath::Resolve(dir_);
    NPFold* fold = NPFold::Load(dir);
    import_(fold);
}




/**
CSGFoundry::save__
--------------------

If save_opt is not defined this always returns true.

When save_opt is defined, eg via the below envvar, it configures
which parts of CSGFoundry to save::

    CSGFoundry__SAVE_OPT

**/


bool CSGFoundry::save__(const char* elem) const
{
    return save_opt == nullptr ? true : ( strstr(save_opt, elem) != nullptr ) ;
}
void CSGFoundry::setSaveOpt(const char* save_opt_)
{
    save_opt = save_opt_ ? strdup(save_opt_) : nullptr ;
}
const char* CSGFoundry::getSaveOpt() const
{
    return save_opt ;
}



template <typename T> void CSGFoundry::setMeta( const char* key, T value ){ NP::SetMeta(meta, key, value ); }

template void CSGFoundry::setMeta<int>(const char*, int );
template void CSGFoundry::setMeta<unsigned>(const char*, unsigned );
template void CSGFoundry::setMeta<float>(const char*, float );
template void CSGFoundry::setMeta<double>(const char*, double );
template void CSGFoundry::setMeta<std::string>(const char*, std::string );

template <typename T> T CSGFoundry::getMeta( const char* key, T fallback) const { return NP::GetMeta(meta, key, fallback );  }

template int         CSGFoundry::getMeta<int>(const char*, int ) const ;
template unsigned    CSGFoundry::getMeta<unsigned>(const char*, unsigned ) const ;
template float       CSGFoundry::getMeta<float>(const char*, float ) const ;
template double      CSGFoundry::getMeta<double>(const char*, double ) const ;
template std::string CSGFoundry::getMeta<std::string>(const char*, std::string ) const ;

bool CSGFoundry::hasMeta() const {  return meta.empty() == false ; }
const std::string& CSGFoundry::getMeta() const { return meta ; }



void CSGFoundry::load()
{
    const char* cfbase = getBaseDir(false) ;
    if( cfbase == nullptr )
    {
        LOG(fatal) << "cannot load unless CFBASE envvar defined or geom has been set " ;
        return ;
    }
    load(cfbase, getRELDIR() );
}




const char* CSGFoundry::load_FAIL_base_null_NOTES = R"(
CSGFoundry::load_FAIL_base_null_NOTES
======================================

You appear to be attempting to load a geometry folder that does not exist.
Perhaps this is due to incorrect envvars or the folder really does not exist.
Scripts that can create geometry folders include:

* CSG/CSGMakerTest.sh

CSGMaker saves a CSGFoundry geometry that was authored directly in CSG.

Attempting to run an executable directly rather than the script
that sets up the environment can cause such errors.

This error can also happen when attempting to load event+geometry
that was previously written to directories below /tmp
but has subsequently been "cleaned" leaving the directory structure
but with all the directories emptied.

Relevant envvars : CFBASE and GEOM

)" ;
const char* CSGFoundry::LoadFailNotes(){ return load_FAIL_base_null_NOTES ; } // static

/**
CSGFoundry::load
------------------

1. requires non-null base_ directory
2. asserts that conventional rel directory of CSGFoundry is used
3. records the resolved cfbase
4. invokes load of "<cfbase>/CSGFoundry" directory

**/


void CSGFoundry::load(const char* base_, const char* rel)
{
    LOG_IF(error, base_ == nullptr) << load_FAIL_base_null_NOTES ;
    assert(base_);
    const char* reldir = getRELDIR();
    bool conventional = strcmp( rel, reldir) == 0  ;
    LOG_IF(fatal, !conventional) << "Convention is for rel to be named [" << reldir << "] not: [" << rel << "]"  ;
    assert(conventional);

    const char* base = spath::Resolve(base_);
    setCFBase(base);

    std::stringstream ss ;
    ss << base << "/" << rel ;
    std::string dir = ss.str();

    load(dir.c_str());
}

void CSGFoundry::setCFBase( const char* cfbase_ )
{
    cfbase = strdup(cfbase_);
}
const char* CSGFoundry::getCFBase() const
{
    return cfbase ;
}
const char* CSGFoundry::getOriginCFBase() const
{
    // HMM: maybe just pass the pointer, as keep forgetting about this
    // NOPE: that would be wrong need to save into a new cfbase
    // for consistency between results and geometry

    LOG(LEVEL) << " CAUTION HOW YOU USE THIS : MISUSE CAN EASILY LEAD TO INCONSISTENCY BETWEEN RESULTS AND GEOMETRY " ;
    return origin ? origin->cfbase : cfbase ;
}



std::string CSGFoundry::descBase() const
{
    const char* cfb = getCFBase();
    const char* ocfb = getOriginCFBase();
    std::stringstream ss ;
    ss << "[CSGFoundry.descBase \n"
       << " CFBase       " << ( cfb ? cfb : "-" ) << "\n"
       << " OriginCFBase " << ( ocfb ? ocfb : "-" ) << "\n"
       << "]CSGFoundry.descBase \n"
       ;
    return ss.str();
}



/**
CSGFoundry::load
------------------

**/


const char* CSGFoundry::LOAD_FAIL_NOTES = R"LITERAL(
CSGFoundry::LOAD_FAIL_NOTES
==============================

The CSGFoundry directory does not exist. To create it you probably need to
run one of several CSGFoundry creating scripts. Which one to use depends on
what the geometry is that you want to create. Some of the scripts require
export the GEOM envvar within $HOME/.opticks/GEOM/GEOM.sh to pick between
different geometries.

CSG/CSGMakerTest.sh
    CSG level creation of simple test CSGFoundry

G4CX/G4CXTest.sh
    Creates Geant4 geometry translates and saves into CSGFoundry


)LITERAL" ;


/**
CSGFoundry::load
-----------------

TODO: adopt NPFold

**/

void CSGFoundry::load( const char* dir_ )
{
    const char* dir = spath::Resolve(dir_);
    bool readable = spath::is_readable(dir);

    LOG_IF(fatal, !readable )
       << " dir-not-readable "
       << " dir_ [" << ( dir_ ? dir_ : "-" ) << "]"
       << " dir [" << ( dir ? dir : "-" ) << "]"
       << "\n"
       << LOAD_FAIL_NOTES
       ;

    assert(readable) ;
    if( !readable ) return ;

    loaddir = strdup(dir) ;
    LOG(LEVEL) << "[ loaddir " << loaddir ;

    NP::ReadNames( dir, "meshname.txt", meshname );
    NP::ReadNames( dir, "mmlabel.txt", mmlabel );

    const char* meta_str = U::ReadString( dir, "meta.txt" ) ;
    if(meta_str)
    {
       meta = meta_str ;
    }
    else
    {
       LOG(warning) << " no meta.txt at " << dir ;
    }

    loadArray( solid , dir, "solid.npy" );
    loadArray( prim  , dir, "prim.npy" );
    loadArray( node  , dir, "node.npy" );
    loadArray( tran  , dir, "tran.npy" );
    loadArray( itra  , dir, "itra.npy" );
    loadArray( inst  , dir, "inst.npy" );
    loadArray( plan  , dir, "plan.npy" , true );
    // plan.npy loading optional, as only geometries with convexpolyhedrons such as trapezoids, tetrahedrons etc.. have them


    mtime = MTime(dir, "solid.npy");

    LOG(LEVEL) << "] loaddir " << loaddir ;
}


/**
CSGFoundry::loadAux
----------------------

Load array from a cfbase relative path

**/

NP* CSGFoundry::loadAux(const char* auxrel ) const
{
    const char* auxpath = cfbase ? spath::Resolve(cfbase, auxrel ) : nullptr ;
    NP* aux = auxpath && NP::Exists(auxpath) ? NP::Load(auxpath) : nullptr ;
    return aux ;
}


/**
CSGFoundry::MTime
-------------------

Use STime::Format(mtime) to convert the int into a timestamp string

**/
int CSGFoundry::MTime(const char* dir, const char* fname_) // static
{
    const char* fname = fname_ ? fname_ : "solid.npy" ;
    const char* path = spath::Resolve(dir, fname);
    return spath::mtime(path);
}





void CSGFoundry::setGeom(const char* geom_)  // setGeomName would be clearer
{
    geom = geom_ ? strdup(geom_) : nullptr ;
}
void CSGFoundry::setOrigin(const CSGFoundry* origin_)
{
    origin = origin_ ;
}
void CSGFoundry::setElv(const SBitSet* elv_)
{
    elv = elv_ ;
}



/**
CSGFoundry::descELV
---------------------

TODO: short description of the partial geometry, midx and names of the included when an only
or the excluded midx and name when an exclusion geometry. To be included into CSGFoundry
metadata and copied into render metadata for table presentation.

**/

const char* CSGFoundry::descELV() const
{
    std::string str = SBitSet::Brief(elv, id );
    return strdup(str.c_str()) ;
}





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

CSGFoundry::CreateFromSim now creates different flavored CSGFoundry
depending on OPTICKS_CSG_MODE envvar at creation time.

The serialization order not only effects the CSGNode but also the CSGPrim,
as the CSGPrim has different (numNode,nodeOffset) referring to the CSGNode/srpn.
Thus entirely separate CSGFoundry must be used together with the appropriate CBT
or RPN intersection algorithms.

OPTICKS_CSG_MODE envvar controls the flavor of CSGFoundry created which in turn
controls the CSG serialization order and the CSG intersection implementation used.

+-----------------------+-------------+---------------------+-----------------------------------------------+
|  OPTICKS_CSG_MODE     |   CSGMode   |  intersect source   |  impl notes                                   |
+=======================+=============+=====================+===============================================+
| unset or "OLD"        |   "OLD"     | CSGOptiX7.cu        |  legacy non-templated                         |
+-----------------------+-------------+---------------------+-----------------------------------------------+
| "CBT"                 |   "CBT"     | CSGOptiX7_alt.cu    |  CSGNode_traits with CSGNode                  |
+-----------------------+-------------+---------------------+-----------------------------------------------+
| "RPN"                 |   "RPN"     | CSGOptiX7_alt.cu    |  srpn_traits with srpn                        |
+-----------------------+-------------+---------------------------------------------------------------------+

**/


CSGFoundry* CSGFoundry::CreateFromSim() // static
{
    int CSGMode = SGeoConfig::CSGMode();
    const char* CSGModeLabel = SGeoConfig::CSGModeLabel();

    LOG(info) << " OPTICKS_CSG_MODE[" << CSGModeLabel << "]" ;
    CSGFoundry* fd = CreateFromSim_(CSGMode);
    LOG(LEVEL) << "]" ;
    return fd ;
}

/**
CSGFoundry::CreateFromSim_
----------------------------

Instanciation grabs the (SSim)sim instance

**/


CSGFoundry* CSGFoundry::CreateFromSim_(int CSGMode) // static
{
    bool have_sim = SSim::Get() != nullptr ;
    LOG_IF(fatal, !have_sim) << " ABORT - CreateFromSim_ requires SSim instance " ;
    if(!have_sim) return nullptr ;

    CSGFoundry* fd = new CSGFoundry ;
    fd->setCSGMode(CSGMode);
    CSGImport*  im = new CSGImport(fd);
    im->import_();

    return fd ;
}


void CSGFoundry::CopyCSGMode( CSGFoundry* dst, const CSGFoundry* src ) // static
{
    dst->setCSGMode( src->getCSGMode() );
}

void CSGFoundry::setCSGMode(int CSGMode)
{
    setMeta<int>("CSGMode", CSGMode );
}

/**
CSGFoundry::getCSGMode
-----------------------

When there is no CSGMode metadata - for example when loading
from an old geometry folder, the CSGMode defaults to OLD.

**/

int  CSGFoundry::getCSGMode() const
{
    int mode = getMeta<int>("CSGMode", CSGMode_OLD );
    assert( mode > -1 );
    return mode ;
}

const char*  CSGFoundry::getCSGModeLabel() const {  return SCSGMode::Name(getCSGMode()) ;   }

bool CSGFoundry::isOLD() const { return SCSGMode::IsOLD(getCSGMode()); }
bool CSGFoundry::isCBT() const { return SCSGMode::IsCBT(getCSGMode()); }
bool CSGFoundry::isRPN() const { return SCSGMode::IsRPN(getCSGMode()); }



/**
CSGFoundry::Load
-------------------

This argumentless Load method is special, unlike other methods
it provides dynamic prim selection based on the ELV envvar which uses
CSGFoundry::CopySelect to dynamically create a CSGFoundry based
on the elv SBitSet

Dynamic prim selection (using ELV) without saving the CSGFoundry of the modified geometry
can be useful for render performance scanning to find geometry bottlenecks
but it is just not appropriate when wishing to run multiple executables over the same geometry
and do detailed analysis of the results. In this situation it is vital to have a more constant
CSGFoundry geometry folder that is read by multiple executables including rendering and
python analysis machinery.

This is taking 0.48s for full JUNO, thats 27% of single event gxt.sh runtime


Q: Where is the SSim handover ? How to apply selection to the SScene ?


**/

bool CSGFoundry::Load_saveAlt = ssys::getenvbool("CSGFoundry_Load_saveAlt") ;

CSGFoundry* CSGFoundry::Load() // static
{
    SProf::Add("CSGFoundry__Load_HEAD");

    LOG(LEVEL) << "[ argumentless " ;
    CSGFoundry* src = CSGFoundry::Load_() ;
    if(src == nullptr) return nullptr ;


    SGeoConfig::GeometrySpecificSetup(src->id);

    // convert ELV envvar with include/exclude names into bitset indicating selected lvid using the list of names
    const SBitSet* elv = SGeoConfig::ELV(src->id);

    // use the bitset to partially copy geometry
    CSGFoundry* dst = elv ? CSGFoundry::CopySelect(src, elv) : src  ;


    if(elv)
    {
        LOG(LEVEL) << " apply ELV selection to triangulated SScene " ;
        SScene* src_sc = dst->sim->scene ;
        SScene* dst_sc = src_sc->copy(elv);
        const_cast<SSim*>(dst->sim)->set_override_scene(dst_sc);
    }


    if( elv != nullptr && Load_saveAlt)
    {
        LOG(error) << " non-standard dynamic selection CSGFoundry_Load_saveAlt " ;
        dst->saveAlt() ;
    }


    //AfterLoadOrCreate();  // TRY TO REPLACE WITH SSim::afterLoadOrCreate

    LOG(LEVEL) << "] argumentless " ;
    SProf::Add("CSGFoundry__Load_TAIL");
    return dst ;
}



/**
CSGFoundry::CopySelect
-------------------------

This is used from the argumentless CSGFoundry::Load

Using CSGCopy::Select creates a partial geometry with some solids
included/excluded according to the elv SBitSet specification, that
is normally configured by ELV envvar.

The SSim pointer from the loaded src instance,
overriding the empty dst SSim instance.

Notice that the stree that the SSim contains is not changed by
this CSGFoundry level dynamic geometry selection, so
the stree::get_tree_digest will not change as a result of the
ELV geometry selection. Due to this issue, added stree::make_tree_digest
that is used from SSim::AnnotateFrame which includes the elv
SBitSet info into the dynamically formed digest.

**/

CSGFoundry* CSGFoundry::CopySelect(const CSGFoundry* src, const SBitSet* elv )
{
    LOG(LEVEL) << "[" ;
    assert(elv);
    LOG(LEVEL) << elv->desc() << std::endl ;
    LOG(LEVEL) << src->descELV(elv) ;
    LOG(LEVEL) << src->descELV2(elv) ;

    CSGFoundry* dst = CSGCopy::Select(src, elv );
    dst->setOrigin(src);
    dst->setElv(elv);
    dst->setOverrideSim(src->sim);

    LOG(LEVEL) << "]" ;
    return dst ;
}






/**
CSGFoundry::ResolveCFBase
---------------------------

When GEOM and "GEOM"_CFBaseFromGEOM are defined that directory is used
The former use of CFBASE envvar with SOpticksResource::CFBase is removed.

**/

const char* CSGFoundry::ResolveCFBase()
{
    const char* cfbase = spath::CFBaseFromGEOM();
    bool readable = spath::is_readable(cfbase, "CSGFoundry" );

    const char* GEOM_NOTE = ssys::getenvvar("GEOM_NOTE", "no-GEOM_NOTE");

    LOG_IF(fatal, !readable)
        << " ERROR - cfbase directory IS NOT READABLE " << "\n"
        << " cfbase [" << ( cfbase ? cfbase : "-" ) << "]\n"
        << " CHECK GEOM RELATED ENVVARS " << "\n"
        << " GEOM_NOTE [" << ( GEOM_NOTE ? GEOM_NOTE : "-" ) << "]"
        << "\n"
        << spath::desc_CFBaseFromGEOM()
        ;
    return readable ? cfbase : nullptr ;
}




/**
CSGFoundry::Load_
-------------------

HMM: this is expecting to load preexisting SSim + CSGFoundry
from filesystem. Its also possible to create CSGFoundry from SSim
using CSGImport functionality using CSGFoundry::CreateFromSim and CSGFoundry::importSim

HMM: this means do not really need to persist CSGFoundry : however
its very useful for debugging and access to geometry info, so
will continue to do so for now.


* PREVIOUSLY SSim WAS GETTING LOADED TWICE ?
  with the second SSim::Load at tail of CSGFoundry::load
  Try removing that.


**/

CSGFoundry* CSGFoundry::Load_() // static
{
    const char* cfbase = ResolveCFBase() ;
    if(ssys::getenvbool(_Load_DUMP)) std::cout << "CSGFoundry::Load_[" << cfbase << "]\n" ;

    LOG_IF(fatal, cfbase==nullptr ) << "ResolveCFBase FAILED - ABORT " ;
    assert(cfbase);

    LOG(LEVEL) << "[ SSim::Load cfbase " << ( cfbase ? cfbase : "-" )  ;
    SSim* sim = SSim::Load(cfbase, "CSGFoundry/SSim");
    LOG(LEVEL) << "] SSim::Load " ;

    LOG_IF(fatal, sim==nullptr ) << " sim(SSim) required before CSGFoundry::Load " ;
    assert(sim);

    CSGFoundry* fd = Load(cfbase, "CSGFoundry");
    return fd ;
}



CSGFoundry*  CSGFoundry::Load(const char* base, const char* rel) // static
{
    if(base == nullptr) return nullptr ;
    CSGFoundry* fd = new CSGFoundry();
    fd->load(base, rel);
    return fd ;
}


void CSGFoundry::setOverrideSim( const SSim* override_sim )
{
    sim = override_sim ;
}
const SSim* CSGFoundry::getSim() const
{
    return sim ;
}


/**
CSGFoundry::setFold
---------------------

Last directory element is required to be "CSGFoundry"

**/

void CSGFoundry::setFold(const char* fold_)
{
    const char* rel = spath::Basename(fold_);

    bool rel_expect = strcmp( rel, "CSGFoundry" ) == 0 ;
    assert( rel_expect );
    if(!rel_expect) std::raise(SIGINT);

    fold = strdup(fold_);
    cfbase = spath::Dirname(fold_) ;
}

const char* CSGFoundry::getFold() const
{
    return fold ;
}




template<typename T>
void CSGFoundry::loadArray( std::vector<T>& vec, const char* dir, const char* name, bool optional )
{
    bool exists = NP::Exists(dir, name);
    if(optional && !exists ) return ;

    NP* a = NP::Load(dir, name);
    if(a == nullptr)
    {
        LOG(fatal) << "FAIL to load non-optional array  " << dir <<  "/" << name ;
        LOG(fatal) << "convert geocache into CSGFoundry model using CSG_GGeo/run.sh " ;
        // TODO: the CSGFoundry model should live inside the geocache rather than in tmp to avoid having to redo this frequently
        assert(0);
    }
    else
    {
        assert( a->shape.size()  == 3 );
        unsigned ni = a->shape[0] ;
        unsigned nj = a->shape[1] ;
        unsigned nk = a->shape[2] ;

        LOG(LEVEL) << " ni " << std::setw(5) << ni << " nj " << std::setw(1) << nj << " nk " << std::setw(1) << nk << " " << name ;

        vec.clear();
        vec.resize(ni);
        memcpy( vec.data(),  a->bytes(), sizeof(T)*ni );
    }
}

template void CSGFoundry::loadArray( std::vector<CSGSolid>& , const char* , const char*, bool );
template void CSGFoundry::loadArray( std::vector<CSGPrim>& , const char* , const char* , bool );
template void CSGFoundry::loadArray( std::vector<CSGNode>& , const char* , const char* , bool );
template void CSGFoundry::loadArray( std::vector<float4>& , const char* , const char*  , bool );
template void CSGFoundry::loadArray( std::vector<qat4>& , const char* , const char* , bool );


/**
CSGFoundry::upload
--------------------

Canonical invokation from CSGOptiX::Create/CSGOptiX::InitGeo which is done by G4CXOpticks::setGeometry

Notice that the solid, inst and tran are not uploaded, as they are not needed on GPU.
The reason is that the solid feeds into the GAS, the inst into the IAS and the tran
are not needed because the inverse transforms are all that is needed.

This currently taking 20s for full JUNO, where total runtime for one event is 24s.
TODO: recall this was optimized down to under 1s, check this.

As this often needs to be called early from the main, and logging from main is
problematically uncontollable have pragmatically removed most of the logging.

**/

void CSGFoundry::upload()
{
    inst_find_unique();

    //LOG(LEVEL) << desc() ;

    assert( tran.size() == itra.size() );


    bool is_uploaded_0 = dgeom.is_uploaded();
    LOG_IF(fatal, is_uploaded_0) << "HAVE ALREADY UPLOADED : THIS CANNOT BE DONE MORE THAN ONCE " ;
    assert(is_uploaded_0 == false);

    dgeom.init();  // sets all pointers to nullptr

    // allocates on device and copies there
    dgeom.prim = prim.size() > 0 ? CU::UploadArray<CSGPrim>(prim.data(), prim.size() ) : nullptr ;
    // hmm - maybe doing this with spri.h for RPN would be clearer - after asserting the numNode/nodeOffset/bbox are the same ?

    if(isCBT() || isOLD())
    {
        dgeom.plan = plan.size() > 0 ? CU::UploadArray<float4>(plan.data(), plan.size() ) : nullptr ;
        dgeom.itra = itra.size() > 0 ? CU::UploadArray<qat4>(itra.data(), itra.size() ) : nullptr ;
        dgeom.node = node.size() > 0 ? CU::UploadArray<CSGNode>(node.data(), node.size() ) : nullptr ;
        dgeom.node_rpn = nullptr ;
        dgeom.parm_rpn = nullptr ;
    }
    else if(isRPN())
    {
        assert(rpn);
        dgeom.node = nullptr ;
        dgeom.plan     = rpn->plan.size() > 0 ? CU::UploadArray<float4>( rpn->plan.data(), rpn->plan.size() ) : nullptr ;
        dgeom.itra     = rpn->itra.size() > 0 ? CU::UploadArray<qat4>(   rpn->itra.data(), rpn->itra.size() ) : nullptr ;
        dgeom.node_rpn = rpn->node.size() > 0 ? CU::UploadArray<srpn>(   rpn->node.data(), rpn->node.size() ) : nullptr ;
        dgeom.parm_rpn = rpn->parm.size() > 0 ? CU::UploadArray<sparm>(  rpn->parm.data(), rpn->parm.size() ) : nullptr ;
    }
    else
    {
        LOG(fatal) << " ABORT - CSGFoundry must be CBT or RPN " ;
        assert(0);
    }


    bool is_uploaded_1 = dgeom.is_uploaded();
    LOG_IF(fatal, !is_uploaded_1) << "FAILED TO UPLOAD" ;
    assert(is_uploaded_1 == true);

}




/**
CSGFoundry::getDeviceGeometry()
---------------------------------

This is used from CSGOptiX::initGeometry

Note that only the inverse transforms "itra" are used on device
as that is applied to the ray (not the geometry).

**/

const SDeviceGeometry* CSGFoundry::getDeviceGeometry() const
{
    return &dgeom ;
}















/**
CSGFoundry::inst_find_unique
-----------------------------

Invoked at head of CSGFoundry::upload

**/


void CSGFoundry::inst_find_unique()
{
    qat4::find_unique_gas( inst, gas );
}

unsigned CSGFoundry::getNumUniqueGAS() const
{
    return gas.size();
}
unsigned CSGFoundry::getNumUniqueIAS() const
{
    return 1 ;
}


unsigned CSGFoundry::getNumInstancesIAS(int ias_idx, unsigned long long emm) const
{
    return qat4::count_ias(inst, ias_idx, emm );
}

/**
CSGFoundry::getInstanceTransformsIAS
--------------------------------------

Canonical usage from SBT::createIAS with all instances being selected.
The index of the *select_inst* corresponds to the iindex.

The input *inst* vector is populated by CSGFoundry::addInstanceVector
directly from the glm::tmat4x4 transforms from stree

**/


void CSGFoundry::getInstanceTransformsIAS(std::vector<qat4>& select_inst, int ias_idx, unsigned long long emm ) const
{
    qat4::select_instances_ias(inst, select_inst, ias_idx, emm ) ;
}


unsigned CSGFoundry::getNumInstancesGAS(int gas_idx) const
{
    return qat4::count_gas(inst, gas_idx );
}

void CSGFoundry::getInstanceTransformsGAS(std::vector<qat4>& select_qv, int gas_idx ) const
{
    qat4::select_instances_gas(inst, select_qv, gas_idx ) ;
}

void CSGFoundry::getInstancePointersGAS(std::vector<const qat4*>& select_qi, int gas_idx ) const
{
    qat4::select_instance_pointers_gas(inst, select_qi, gas_idx ) ;
}

/**
CSGFoundry::getInstanceIndex
------------------------------

Via searching the inst vector this returns teh absolute instance index of the ordinal-th
instance with the provided gas_idx or -1 if not found.

Note that this does not help with globals as they are all clumped into instance zero.

Note that the gas ordinal is confusingly referred to as the iidx in many places.
BUT that iidx is not the global instance index it is the index
within occurences of the gas_idx_ GAS/compositeSolid

**/
int CSGFoundry::getInstanceIndex(int gas_idx_ , unsigned ordinal) const
{
    return qat4::find_instance_gas(inst, gas_idx_, ordinal);
}

/**
CSGFoundry::getInstance_with_GAS_ordinal  (formerly getInstanceGAS)
--------------------------------------------------------------------

Instance transform using gas local ordinal (not the global instance index).

NB the method *CSGFoundry::getInst* provides the instance transform
from the global instance index argument.

**/

const qat4* CSGFoundry::getInstance_with_GAS_ordinal(int gas_idx_ , unsigned ordinal) const
{
    int index = getInstanceIndex(gas_idx_, ordinal);
    return index > -1 ? &inst[index] : nullptr ;
}

std::string CSGFoundry::descGAS() const
{
    std::stringstream ss ;
    ss << desc() << std::endl ;
    for(unsigned i=0 ; i < gas.size() ; i++)
    {
        int gas_idx = gas[i];
        unsigned num_inst_gas = getNumInstancesGAS(gas_idx);
        ss << std::setw(5) << gas_idx << ":" << std::setw(8) << num_inst_gas << std::endl ;
    }
    std::string s = ss.str();
    return s ;
}



/**
CSGFoundry::kludgeScalePrimBBox
---------------------------------

**/

void CSGFoundry::kludgeScalePrimBBox( const char* label, float dscale )
{
    std::vector<unsigned> solidIdx ;
    findSolidIdx(solidIdx, label);

    for(int i=0 ; i < int(solidIdx.size()) ; i++)
    {
        unsigned soIdx = solidIdx[i];
        kludgeScalePrimBBox( soIdx, dscale );
    }
}

/**
CSGFoundry::kludgeScalePrimBBox
--------------------------------

Scaling the AABB of all *CSGPrim* of the *solidIdx*

**/

void CSGFoundry::kludgeScalePrimBBox( unsigned solidIdx, float dscale )
{
    CSGSolid* so = solid.data() + solidIdx ;
    so->type = KLUDGE_BBOX_SOLID ;

    unsigned primOffset = so->primOffset ;
    unsigned numPrim = so->numPrim ;

    for(unsigned primIdx=0 ; primIdx < numPrim ; primIdx++)
    {
        // primIdx                :   0,1,2,3,...,numPrim-1
        // numPrim-1 - primIdx    :  numPrim-1, numPrim-1-1, numPrim-1-2, ... , 0
        // scale                  :  1+(numPrim-1)*dscale,

        float scale = 1.f + dscale*float(numPrim - 1u - primIdx) ;
        LOG(info) << " primIdx " << std::setw(2) << primIdx << " scale " << scale ;
        std::cout
            << "CSGFoundry::kludgeScalePrimBBox"
            << " primIdx " << std::setw(2) << primIdx
            << " numPrim " << std::setw(2) << numPrim
            << " scale " << scale
            << std::endl
            ;
        CSGPrim* pr = prim.data() + primOffset + primIdx ;  // about to modify, so low level access
        pr->scaleAABB_(scale);
    }
}

/**
CSGFoundry::exportTreeSceneFrame
---------------------------------

* invoked by CSGOptiX::initGLM
* tree and scene both come from SSim
* outcome is to update the view math for the geometry (?)

**/


void CSGFoundry::exportTreeSceneFrame( SGLM* gm ) const
{
    stree* tree = getTree();
    assert(tree);
    SScene* scene = getScene() ;
    assert(scene);
    gm->setTreeScene(tree, scene);
    gm->set_frame();   // MOI frame initially
}





void CSGFoundry::setSibling( CSGFoundry* fd_sib )
{
    sibling = fd_sib ;
}
CSGFoundry* CSGFoundry::getSibling() const
{
    return sibling ;
}
bool CSGFoundry::hasSibling() const
{
    return sibling != nullptr ;
}







