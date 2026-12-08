#pragma once
/**
stree.h : minimal representation of the structural geometry tree
=====================================================================

This is exploring a minimal approach to geometry translation

* u4/U4Tree.h populates stree.h from traversals of Geant4 volumes.
* stree.h replaces lots of GGeo code, notably: GInstancer.cc GNode.cc

* mat/sur/bnd materials/surfaces/boundaries are handled by sstandard

Example of stree.h population
------------------------------

~/o/u4/tests/U4TreeCreateTest.sh


Lifecycle
------------

* Canonical stree instance is SSim member instanciated by SSim::SSim
* stree is populated by U4Tree::Create


SSim+stree vs CSGFoundry
--------------------------

Some duplication between these is inevitable, however they have
different objectives:

* *SSim+stree* aims to collect and persist all needed info from Geant4
* *CSGFoundry* aims to prepare the subset that needs to be uploaded to GPU

  * narrowing to float is something that could be done when going from stree->CSGFoundry


Users of stree.h
-------------------

u4/U4Tree.h
    heavy lifting of populating stree.h

CSG_GGeo/CSG_GGeo_Convert.cc
    stree.h/tree member obtained from "SSim::Get()->get_tree()"
    tree used from CSG_GGeo_Convert::addInstances to stree::lookup_sensor_identifier
    the sensor_id and sensor_index are incorporated into the CSGFoundry instances
    (so this usage is "precache")

    NB : THIS IS UNHOLY MIX OF OLD AND NEW : NOW  REPLACED

ggeo/tests/GGeoLoadFromDirTest.cc
    dev of the interim stree GGeo integration for sensor info

    NOW REPLACED

ggeo/GGeo.cc
    GGeo:m_tree with setTree/getTree : but treated as foreign member, only GGeo::save saves it
    this m_tree was used for debugging a now resolved discrepancy between X4+GGeo and U4Test
    transforms : that is suspected but not confirmed to have been caused by a
    stree parent pointer bug

    NOW REPLACED

extg4/X4PhysicalVolume.cc
    X4PhysicalVolume::convertStructure creates stree.h and setTree into GGeo
    X4PhysicalVolume::convertStructure_r collects snode.h and transforms into the GGeo/stree

    NOW REPLACED

sysrap/SBnd.h
    SBnd::FillMaterialLine uses the boundary specs to convert stree.h mtname into mtline
    for texture lookups and material index to line mappings needed at genstep collection



Find users of stree.h
------------------------

::

    epsilon:opticks blyth$ opticks-fl stree.h | grep -v stree
    ./CSG/CSGTarget.cc
    ./CSG/tests/CSGFoundryLoadTest.cc
    ./extg4/X4PhysicalVolume.cc
    ./sysrap/CMakeLists.txt
    ./sysrap/SBnd.h
    ./sysrap/sphit.h
    ./sysrap/SSim.cc
    ./ggeo/GGeo.cc
    ./ggeo/tests/GGeoLoadFromDirTest.cc
    ./u4/U4Tree.h
    ./CSG_GGeo/CSG_GGeo_Convert.cc



TODO Overview
-------------------

* maintain correspondence between source nodes and destination nodes thru the factorization
* triplet_identity ?
* transform rebase
* solids nsphere ncone etc... into a more uniform direct to CSGPrim approach



WIP: standardize to using NPFold.h serialize/import pattern


Optimization ideas
--------------------

Work out how the time is split and consider pruning,
not everything needs to be persisted eg

gtd
inst_f4
iinst_f4

POSSIBLY : make saving full nds nodes optional as the
factorization might be made to replace the full info ?




TODO : mapping from "factorized" instances back to origin PV and vice-versa
-----------------------------------------------------------------------------

Excluding the remainder, the instances each correspond to contiguous ranges of nidx.
So can return back to the origin pv volumes using "U4Tree::get_pv(int nidx)" so long
as store the outer nidx and number of nodes within the instances.

Actually as all factorized instances of each type will have the same number of
subtree nodes it makes no sense to duplicate that info : better to store the node counts
in an "srepeat" instance held within stree.h and just store the first nidx within the instances.
The natural place for this is within the spare 4th column of the instance transforms.

TODO: modify sqat4.h::setIdentity to store this nidx and populate it
HMM : actually better to defer until do stree->CSGFoundry direct translation

For going in the other direction "int U4Tree::get_nidx(const G4VPhysicalVolume* pv) const"
provides the nidx of a pv. Then can search the factorized instances for that nidx
using the start nidx of each instance and number of nidx from the "srepeat".
When the query nidx is not found within the instances it must be from the remainder.

HMM: it would be faster to include the triplet_identity within the snode then
can avoid the searching

* need API to jump to the object within the CF model given the triplet_identity

The natural place to keep map back info is within the instance transforms.


mapping stree.h/nidx to CSGFoundry/globalPrimIdx ?
----------------------------------------------------

see populate_prim_nidx


mapping for the remainder non-instanced volumes
-------------------------------------------------

For the global remainder "instance" things are not so straightforward as there is only
one of them with an identity transform and the nodes within it are not contiguous, they
are what is left when all the repeated subtrees have been removed : so it will
start from root nidx:0 and will have lots of gaps.

Actually the natural place to keep "map-back" info for the remainder
is withing the CSGPrim.  Normally use of that is for identity purposes is restricted
because tthe CSGPrim are references from all the instances but for the remainder
the CSGPrim are only referenced once.

TODO: collect the nidx of the remainder into stree.h ?


static log level control
-------------------------

As stree (and also U4Tree) are header only they cannot easily
have a static EnvLevel as initing a static in header only situation
is complicated in C++11.
With C++17 can supposedly do this easily with "inline static". See

https://stackoverflow.com/questions/11709859/how-to-have-static-data-members-in-a-header-only-library

Pragmatic workaround for runtime logging control is to
rely on the "guardian" of stree, which is SSim,
as that instanciates stree in can easily set a member.

So the stree::set_level is invoked from SSim::init based on the envvar::

    export SSim__stree_level=0    # no logging
    export SSim__stree_level=1    # minimal logging
    export SSim__stree_level=2    # some logging
    export SSim__stree_level=3    # verbose logging

When SSim not in use can also use::

    export stree_level=1


**/

#include <cstdint>
#include <csignal>
#include <vector>
#include <string>
#include <sstream>
#include <map>
#include <functional>

#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "NP.hh"
#include "NPX.h"
#include "NPFold.h"
#include "OpticksCSG.h"

#include "ssys.h"
#include "sstr.h"

#include "scuda.h"   // HMM: needs vector_functions from CUDA

#include "snode.h"
#include "sdigest.h"
#include "sfreq.h"
#include "sstr.h"
#include "strid.h"
#include "sfactor.h"
#include "stran.h"
#include "stra.h"
#include "slist.h"

#include "s_csg.h"
#include "sn.h"
#include "s_unique.h"

#include "stra.h"
#include "sstandard.h"
#include "smatsur.h"
#include "snam.h"
#include "SBnd.h"
#include "SCenterExtentFrame.h"

// transitional ?
#include "sframe.h"

#include "sphoton.h"
#include "sphotonlite.h"
#include "sphit.h"



struct stree_standin
{
    std::vector<snode> nds ;               // snode info for all structural nodes, the volumes
    std::vector<glm::tmat4x4<double>> m2w ; // model2world transforms for all nodes
    std::vector<glm::tmat4x4<double>> gtd ; // GGeo Transform Debug, added from X4PhysicalVolume::convertStructure_r
};


struct stree
{
    typedef std::array<double,6> BB ;
    typedef std::vector<BB> VBB ;
    typedef glm::tmat4x4<double> TR ;
    typedef std::vector<TR> VTR ;
    typedef std::vector<snode> VND ;


#ifdef STREE_CAREFUL
    static constexpr const char* stree__populate_prim_nidx = "stree__populate_prim_nidx" ;
    static constexpr const char* stree__populate_nidx_prim = "stree__populate_nidx_prim" ;
#endif

    static constexpr const char* EXTENT_PFX = "EXTENT:" ;
    static constexpr const char* CE_PFX = "CE:" ;
    static constexpr const char* TE_PFX = "TE:" ;
    static constexpr const char* AXIS_PFX = "AXIS:" ;
    static constexpr const char* NIDX_PFX = "NIDX:" ;
    static constexpr const char* PRIM_PFX = "PRIM:" ;
    static constexpr const char* INST_PFX = "INST:" ;
    static constexpr const char* SID_PFX = "SID:" ;
    static constexpr const char* SIDX_PFX = "SIDX:" ;
    static constexpr const char* LVID_COPYNO_PFX = "LVID_COPYNO:" ;

    static constexpr const char* stree__force_triangulate_solid = "stree__force_triangulate_solid" ;
    static constexpr const char* stree__get_frame_dump = "stree__get_frame_dump" ;

    static constexpr const int MAXDEPTH = 15 ; // presentational limit only

    static constexpr const char* _FREQ_CUT = "stree__FREQ_CUT" ; // only active at geometry translation
    static constexpr const int    FREQ_CUT_DEFAULT = 500 ;   // HMM GInstancer using 400
    // subtree digests with less repeats than the FREQ_CUT within the entire geometry
    // are not regarded as repeats for instancing factorization purposes
    //
    static constexpr const char* BASE = "$CFBaseFromGEOM/CSGFoundry/SSim" ;
    static constexpr const char* RELDIR = "stree" ;
    static constexpr const char* DESC = "desc" ;

    static constexpr const char* NDS = "nds.npy" ;
    static constexpr const char* NDS_NOTE = "snode.h structural volume nodes" ;
    static constexpr const char* REM = "rem.npy" ;
    static constexpr const char* TRI = "tri.npy" ;
    static constexpr const char* M2W = "m2w.npy" ;
    static constexpr const char* W2M = "w2m.npy" ;
    static constexpr const char* GTD = "gtd.npy" ;  // GGeo transform debug, populated in X4PhysicalVolume::convertStructure_r
    static constexpr const char* TRS = "trs.npy" ;  // optional, when use save_trs
    static constexpr const char* MTNAME = "mtname.txt" ;
    static constexpr const char* MTNAME_NO_RINDEX = "mtname_no_rindex.txt" ;
    static constexpr const char* MTINDEX = "mtindex.npy" ;
    static constexpr const char* MTLINE = "mtline.npy" ;
    static constexpr const char* SUNAME = "suname.txt" ;
    static constexpr const char* IMPLICIT = "implicit.txt" ;

    static constexpr const char* FORCE_TRIANGULATE_LVID = "force_triangulate_lvid.npy" ;


#ifdef DEBUG_IMPLICIT
    static constexpr const char* IMPLICIT_ISUR = "implicit_isur.npy" ;
    static constexpr const char* IMPLICIT_OSUR = "implicit_osur.npy" ;
#endif



    static constexpr const char* SONAME = "soname.txt" ;
    static constexpr const char* CSG = "csg" ;
    static constexpr const char* _CSG = "_csg" ;
    static constexpr const char* SN = "sn" ;
    static constexpr const char* DIGS = "digs.txt" ;
    static constexpr const char* SUBS = "subs.txt" ;
    static constexpr const char* SUBS_FREQ = "subs_freq" ;
    static constexpr const char* FACTOR = "factor.npy" ;
    static constexpr const char* MATERIAL = "material" ;
    static constexpr const char* SURFACE = "surface" ;
    static constexpr const char* MESH = "mesh" ;
    static constexpr const char* STANDARD = "standard" ;


    static constexpr const char* INST = "inst.npy" ;
    static constexpr const char* IINST = "iinst.npy" ;
    static constexpr const char* INST_F4 = "inst_f4.npy" ;
    static constexpr const char* IINST_F4 = "iinst_f4.npy" ;

    static constexpr const char* SENSOR_ID = "sensor_id.npy" ;
    static constexpr const char* SENSOR_NAME = "sensor_name.npy" ;
    static constexpr const char* MTINDEX_TO_MTLINE = "mtindex_to_mtline.npy" ;

    static constexpr const char* INST_INFO = "inst_info.npy" ;
    static constexpr const char* INST_NIDX = "inst_nidx.npy" ;

    static constexpr const char* PRIM_NIDX = "prim_nidx.npy" ;
    static constexpr const char* NIDX_PRIM = "nidx_prim.npy" ;
    static constexpr const char* PRNAME = "prname.txt" ;


    int level ;                            // verbosity
    int FREQ_CUT ;
    const char*      force_triangulate_solid ;
    std::vector<int> force_triangulate_lvid ;
    bool get_frame_dump ;


    std::vector<std::string> mtname ;       // unique material names
    std::vector<std::string> mtname_no_rindex ;
    std::vector<int>         mtindex ;      // G4Material::GetIndex 0-based creation indices
    std::vector<int>         mtline ;
    std::map<int,int>        mtindex_to_mtline ;   // filled from mtindex and mtline via init_material_mapping

    std::vector<std::string> suname_raw ;   // surface names, direct from Geant4
    std::vector<std::string> suname ;       // surface names
    //std::vector<int>         suindex ;      // HMM: is this needed, its just 0,1,2,...
    std::vector<int4>        vbd ;
    std::vector<std::string> bdname ;
    std::vector<std::string> implicit ;  // names of implicit surfaces

    std::vector<std::string> soname_raw ;   // solid names, my have 0x pointer suffix
    std::vector<std::string> soname ;       // unique solid names, created with sstr::StripTail_Unique with _1 _2 ... uniqing
    std::vector<sn*>         solids ;       // used from U4Tree::initSolid but not available postcache, instead use sn::Get methods

    std::vector<glm::tmat4x4<double>> m2w ; // local (relative to parent) "model2world" transforms for all nodes
    std::vector<glm::tmat4x4<double>> w2m ; // local (relative to parent( "world2model" transforms for all nodes
    std::vector<glm::tmat4x4<double>> gtd ; // global (relative to root) "GGeo Transform Debug" transforms for all nodes
    // "gtd" formerly from X4PhysicalVolume::convertStructure_r

    std::vector<snode> nds ;               // snode info for all structural nodes, the volumes
    std::vector<snode> rem ;               // subset of nds with the remainder nodes
    std::vector<snode> tri ;               // subset of nds which are configured to be force triangulated (expected to otherwise be remainder nodes)
    std::vector<std::string> digs ;        // per-node digest for all nodes
    std::vector<std::string> subs ;        // subtree digest for all nodes
    std::vector<sfactor> factor ;          // small number of unique subtree factor, digest and freq

    std::vector<int> sensor_id ;           // updated by reorderSensors
    unsigned sensor_count ;
    std::vector<std::string> sensor_name ;


    sfreq* subs_freq ;                     // occurence frequency of subtree digests in entire tree
                                           // subs are collected in stree::classifySubtrees

    s_csg* _csg ;                          // sn.h based csg node trees

    sstandard* standard ;                  // mat/sur/bnd/bd/optical/wavelength/energy/rayleigh

    NPFold* material ;   // material properties from G4 MPTs
    NPFold* surface ;    // surface properties from G4 MPTs, includes OpticalSurfaceName osn in metadata
    NPFold* mesh ; // triangulation of all solids
    const char* MOI ;
    const char* IPF ;


    std::vector<glm::tmat4x4<double>> inst ;
    std::vector<glm::tmat4x4<float>>  inst_f4 ;
    std::vector<glm::tmat4x4<double>> iinst ;
    std::vector<glm::tmat4x4<float>>  iinst_f4 ;

    std::vector<int4>                 inst_info ;
    std::vector<int>                  inst_nidx ;

    std::vector<int>                  prim_nidx ; // experimental: see populate_prim_nidx
    std::vector<int>                  nidx_prim ; // experimental: see populate_nidx_prim
    std::vector<std::string>          prname ;    // prim names from faux_importPrim
    const char*                       loaddir ;

    stree();

    void init();
    void set_level(int level_);

    void save_desc(const char* base, const char* midl) const ;
    void save_desc(const char* base) const ;
    void save_desc_(const char* fold) const ;

    std::string desc_named(const char* key) const ;
    void populate_descMap( std::map<std::string, std::function<std::string()>>& m ) const ;


    std::string desc() const ;
    std::string desc_id() const ;
    std::string desc_meta() const ;
    std::string desc_soname() const ;
    std::string desc_lvid() const ;
    std::string desc_lvid_unique(const std::vector<int>& some_lvid) const ;

    std::string desc_size(char div='\n') const ;
    std::string desc_vec() const ;
    std::string desc_sub(bool all=false) const ;
    std::string desc_sub(const char* sub) const ;


    static std::string Digest(int lvid, const glm::tmat4x4<double>& tr );
    static std::string Digest(int lvid );

    template<typename T>
    static int GetPointerIndex( const std::vector<const T*>& vec, const T* obj) ;
    template<typename T>
    static int GetValueIndex( const std::vector<T>& vec, const T& obj) ;


    void get_children(std::vector<int>& children, int nidx) const ;   // immediate children
    void get_progeny( std::vector<int>& progeny, int nidx ) const ;   // recursively get children and all their children and so on...
    std::string desc_progeny(int nidx, int edge=1000) const ;  // edge=0 disables summarization

    void traverse(int nidx=0) const ;
    void traverse_r(int nidx, int depth, int sibdex) const ;

    void reorderSensors();
    void reorderSensors_r(int nidx);
    void get_sensor_id( std::vector<int>& arg_sensor_id ) const ;
    const char* get_sensor_name( size_t sensor_name_idx ) const ;

    void find_nodes_with_sensor_id( std::vector<snode>& nodes, int q_sensor_id ) const ;
    int  get_ordinal_nidx_with_sensor_id( int q_sensor_id, int ordinal ) const ;

    void find_nodes_with_sensor_index( std::vector<snode>& nodes, int q_sensor_index ) const ;
    int  get_ordinal_nidx_with_sensor_index( int q_sensor_index, int ordinal ) const ;





    void postcreate() const ;

    std::string desc_sensor() const ;
    int get_num_nd_sensor() const ;
    void get_sensor_nidx( std::vector<int>& sensor_nidx ) const ;

    std::string desc_sensor_nd(int edge) const ;

    std::string desc_sensor_id(unsigned edge=10) const ;
    static std::string DescSensor( const std::vector<int>& sensor_id, const std::vector<int>& sensor_idx, unsigned edge=10 );

    void lookup_sensor_identifier(
         std::vector<int>& arg_sensor_identifier,
         const std::vector<int>& arg_sensor_index,
         bool one_based_index, bool verbose=false, unsigned edge=10 ) const ;

    sfreq* make_progeny_freq(int nidx) const ;
    sfreq* make_freq(const std::vector<int>& nodes ) const ;



    int  find_lvid(const char* soname_, bool starting=true  ) const ;

    const std::vector<snode>* get_node_vector(      char _src ) const ; // 'N':nds 'R':rem 'T':tri
    const char*               get_node_vector_name( char _src ) const ;

    void find_lvid_nodes_( std::vector<snode>& nodes, int lvid, char _src ) const ;
    void find_lvid_nodes(  std::vector<int>& nodes, int lvid, char _src ) const ;

    void find_lvid_copyno_nodes( std::vector<int>& nodes, int q_lvid, int q_copyno, char _src ) const ;

    int count_lvid_nodes( int lvid, char _src='N' ) const ;



    void find_lvid_nodes( std::vector<int>& nodes, const char* soname_, bool starting ) const ;
    int  find_lvid_node( const char* q_soname, int ordinal ) const ;
    int  find_lvid_node( const char* q_spec ) const ; // eg HamamatsuR12860sMask_virtual:0:1000




    const snode* pick_lvid_ordinal_node( int lvid, int ordinal, char ridx_type ) const ;
    const snode* _pick_lvid_ordinal_node( int lvid, int ordinal, char ridx_type ) const ;

    int pick_lvid_ordinal_repeat_ordinal_inst_( int lvid, int lvid_ordinal, int repeat_ordinal ) const ;
    int parse_spec(int& lvid, int& lvid_ordinal, int& repeat_ordinal, const char* q_spec ) const ;
    int pick_lvid_ordinal_repeat_ordinal_inst( const char* q_spec ) const ;


   // transitional method for matching with CSGFoundry::getFrame
    void get_frame_f4( sframe& fr, int idx ) const ;


    sfr  get_frame_moi() const ;
    sfr  get_frame_moi_or_ipf() const ;

    sfr  get_frame(const char* q_spec ) const ;

    sfr  get_frame_top() const ;
    sfr  get_frame_extent(const char* s_extent ) const ;
    sfr  get_frame_ce(const char* s_ce ) const ;
    sfr  get_frame_ce(const float*  ce ) const ;
    sfr  get_frame_te(const char* s_te ) const ;
    sfr  get_frame_te(const float*  te ) const ;


    sfr  get_frame_axis(const char* s_axis ) const ;
    sfr  get_frame_prim(const char* s_prim ) const ;
    sfr  get_frame_nidx(const char* s_nidx ) const ;
    sfr  get_frame_inst(const char* s_inst ) const ;
    sfr  get_frame_sid( const char* s_sid ) const ;
    sfr  get_frame_sidx( const char* s_sidx ) const ;
    sfr  get_frame_lvid_copyno( const char* s_lvid_copyno ) const ;

    sfr  get_frame_prim(int prim ) const ;
    sfr  get_frame_nidx(int nidx ) const ;
    sfr  get_frame_inst(int inst ) const ;
    sfr  get_frame_sid( int sid  ) const ;
    sfr  get_frame_sidx( int sidx  ) const ;
    sfr  get_frame_lvid_copyno(int q_lvid, int q_copyno, char q_src ) const ;


    int  get_frame_from_npyfile(sfr& f, const char* q_spec ) const ;
    int  get_frame_from_triplet(sfr& f, const char* q_spec ) const ;
    int  get_frame_from_coords( sfr& f, const char* q_spec ) const ;
    int  get_frame_from_transform( sfr& f, const char* q_spec ) const ;

    bool has_frame(const char* q_spec) const ;


    int get_frame_instanced(  sfr& f, int lvid, int lvid_ordinal, int repeat_ordinal, std::ostream* out = nullptr, VTR* t_stack = nullptr ) const ;
    int get_frame_inst(sfr& f, int ii, std::ostream* out = nullptr, VTR* t_stack = nullptr ) const ;


    int get_frame_remainder(  sfr& f, int lvid, int lvid_ordinal, int repeat_ordinal ) const ;
    int get_frame_triangulate(sfr& f, int lvid, int lvid_ordinal, int repeat_ordinal ) const ;
    int get_frame_global(     sfr& f, int lvid, int lvid_ordinal, int repeat_ordinal ) const ;
    int _get_frame_global(     sfr& f, int lvid, int lvid_ordinal, int repeat_ordinal, char ridx_type ) const ;

    static constexpr const char* stree__get_frame_global_LVID = "stree__get_frame_global_LVID" ;
    static constexpr const char* stree__get_node_bb_LVID      = "stree__get_node_bb_LVID" ;
    static constexpr const char* stree__get_node_bb_CONSTITUENT = "stree__get_node_bb_CONSTITUENT" ;

    int get_node_ce_bb(  std::array<double,4>& ce , std::array<double,6>& bb, const snode& node, VBB* contrib_bb = nullptr, VTR* contrib_tr = nullptr ) const ;
    int get_node_bb(     std::array<double,6>& bb ,                           const snode& node, VBB* contrib_bb = nullptr, VTR* contrib_tr = nullptr ) const ;

    template<typename T>
    void find_nodes_containing_point(std::vector<snode>& nodes, const T* xyz ) const ;

    template<typename T>
    void        find_nodes_with_center_within_bb(std::vector<snode>& nodes, const T* qbb ) const ;

    template<typename T>
    void        find_nodes_with_center_within_ce(std::vector<snode>& nodes, const T* qce ) const ;

    template<typename T>
    std::string desc_nodes_with_center_within_ce( const T* qce ) const ;


    void get_sub_sonames( std::vector<std::string>& sonames ) const ;
    const char* get_sub_soname(const char* sub) const ;

    static std::string Name( const std::string& name, bool strip_tail );
    std::string get_lvid_soname(int lvid, bool strip ) const ;
    const std::string& get_lvid_soname_(int lvid) const ;

    void        get_meshname( std::vector<std::string>& names) const ;  // match CSGFoundry
    void        get_mmlabel(  std::vector<std::string>& names) const ;  // match CSGFoundry


    int         get_num_nodes() const ;
    const char* get_soname(int nidx) const ;
    const char* get_sub(   int nidx) const ;
    int         get_depth( int nidx) const ;
    int         get_parent(int nidx) const ;
    int         get_lvid(  int nidx) const ;
    int         get_copyno(int nidx) const ;

    const snode* get_top() const ;
    const snode* get_node(int nidx) const ;
    const snode* get_parent_node(int nidx) const ;
    bool         is_outer_node(int nidx) const ;

    void         get_ancestors(std::vector<int>& ancestors, int nidx, bool local, std::ostream* out ) const ;
    std::string desc_ancestors(                             int nidx, bool local ) const ;


    void get_node_transform( glm::tmat4x4<double>& m2w_, glm::tmat4x4<double>& w2m_, int nidx ) const ;
    void get_node_product(
           glm::tmat4x4<double>& m2w_,
           glm::tmat4x4<double>& w2m_, int nidx, bool local, bool reverse, std::ostream* out, VTR* t_stack ) const ;

    std::string desc_node_product(   glm::tmat4x4<double>& m2w_, glm::tmat4x4<double>& w2m_, int nidx, bool local, bool reverse ) const ;




    void get_combined_transform(
             glm::tmat4x4<double>& t,
             glm::tmat4x4<double>& v,
             const snode& node,
             const sn* nd,
             std::ostream* out,
             VTR* t_stack
             ) const ;

    std::string desc_combined_transform(
             glm::tmat4x4<double>& t,
             glm::tmat4x4<double>& v,
             const snode& node,
             const sn* nd
             ) const ;

    const Tran<double>* get_combined_tran_and_aabb(
             double* aabb,
             const snode& node,
             const sn* nd,
             std::ostream* out,
             VTR* t_stack
             ) const ;

    void get_transformed_aabb(
             double* aabb,
             const snode& node,
             const sn* nd,
             std::ostream* out,
             VTR* t_stack
             ) const ;

    void get_prim_aabb( double* aabb, const snode& node, std::ostream* out, VTR* t_stack ) const ;
    void get_prim_aabb( std::vector<std::array<double,6>>& vbb, const std::vector<snode>& nodes) const ;


    void get_nodes(std::vector<int>& nodes, const char* sub) const ;
    void get_depth_range(unsigned& mn, unsigned& mx, const char* sub) const ;
    int get_first( const char* sub ) const ;

    const char* get_tree_digest() const ;
    std::string make_tree_digest(const std::vector<unsigned char>& extra) const ;

    std::string subtree_digest( int nidx ) const ;
    std::string subtree_digest_plus(int nidx, const std::vector<unsigned char>& extra) const ;


    static std::string depth_spacer(int depth);

    std::string desc_node_(int nidx, const sfreq* sf ) const ;
    std::string desc_node(int nidx, bool show_sub=false) const ;

    std::string desc_nodes( const std::vector<int>&   nn, int edgeitems=10) const ;
    std::string desc_nodes_(const std::vector<snode>& nn, int edgeitems=10) const ;
    std::string desc_node_solids() const ;
    std::string desc_solids_0() const ;
    std::string desc_solids() const ;
    std::string desc_triangulate() const ;
    std::string desc_solid(int lvid) const ;


    NP* make_trs() const ;
    void save_trs(const char* fold) const ;


    void save_( const char* fold ) const ;
    void save( const char* base ) const ;
    NPFold* serialize() const ;


    template<typename S, typename T>   // S:compound type T:atomic "transport" type
    static void ImportArray( std::vector<S>& vec, const NP* a, const char* label );

    static void ImportNames( std::vector<std::string>& names, const NP* a, const char* label );


    static stree* Load(const char* base=BASE , const char* reldir=RELDIR );

    int load( const char* base, const char* reldir=RELDIR );
    int load_( const char* fold );
    void import_(const NPFold* fold);


    static int Compare( const std::vector<int>& a, const std::vector<int>& b ) ;
    static std::string Desc(const std::vector<int>& a, unsigned edgeitems=10 ) ;

    static void FindForceTriangulateLVID(std::vector<int>& lvid, const std::vector<std::string>& _sonames, const char* _force_triangulate_solid, char delim=','  );
    std::string descForceTriangulateLVID() const ;
    bool        is_force_triangulate( int lvid ) const ; // HMM: is_manual_triangulate would be better name

    static constexpr const char* stree__is_auto_triangulate_NAMES = "stree__is_auto_triangulate_NAMES" ;
    bool        is_auto_triangulate( int lvid ) const ;  // WIP: automate decision, avoiding hassle with geometry updates that change/add solid names
    bool        is_triangulate(int lvid) const ;  // OR of the above


    void classifySubtrees();
    bool is_contained_repeat(const char* sub) const ;
    void disqualifyContainedRepeats();
    void sortSubtrees();
    void enumerateFactors();
    void labelFactorSubtrees();
    void findForceTriangulateLVID();
    void collectGlobalNodes();
    std::string descNodes() const;

    static constexpr const char* _findForceTriangulateLVID_DUMP = "stree__findForceTriangulateLVID_DUMP" ;

    void factorize();

    int get_num_factor() const ;
    sfactor& get_factor_(unsigned idx) ;
    const sfactor& get_factor(unsigned idx) const ;

    int      get_factor_subtree(unsigned idx) const ;
    int      get_factor_olvid(unsigned idx) const ;   // outer-lv-id

    int      get_remainder_subtree() const ;
    int      get_triangulate_subtree() const ;
    int      get_remainder_olvid() const  ;
    int      get_triangulate_olvid() const  ;

    int      get_ridx_subtree(unsigned ridx) const ;
    int      get_ridx_olvid(  unsigned ridx) const ;

    int      get_num_ridx() const ;
    int      get_num_ridx_(char ridx_type) const ;
    int      get_num_remainder() const ;
    int      get_num_triangulated() const ;
    char     get_ridx_type(int ridx) const ;

    void get_global_nodes(std::vector<snode>& nodes ) const ;
    void get_factor_nodes(std::vector<int>& nodes, unsigned idx) const ;
    std::string desc_factor_nodes(unsigned idx) const ;
    std::string desc_factor() const ;

    static bool SelectNode( const snode& nd, int q_repeat_index, int q_repeat_ordinal );
    // q_repeat_ordinal:-2 selects all repeat_ordinal

    void get_repeat_field(std::vector<int>& result, char q_field , int q_repeat_index, int q_repeat_ordinal ) const ;
    void get_repeat_lvid( std::vector<int>& lvids, int q_repeat_index, int q_repeat_ordinal=-2 ) const ;
    void get_repeat_nidx( std::vector<int>& nidxs, int q_repeat_index, int q_repeat_ordinal=-2 ) const ;

    void get_remainder_nidx(std::vector<int>& nidxs ) const ;

    void get_repeat_node( std::vector<snode>& nodes, int q_repeat_index, int q_repeat_ordinal ) const ;
    std::string desc_repeat_node(int q_repeat_index, int q_repeat_ordinal) const ;

    std::string desc_repeat_nodes() const ;

    std::string desc_NRT() const ;
    std::string desc_nds() const ;
    std::string desc_rem() const ;
    std::string desc_tri() const ;
    std::string desc_NRT(char NRT) const ;

    size_t get_repeat_index_zero_count() const ;
    void count_repeat_index( std::map<size_t,size_t>& m, char NRT ) const ;
    std::string desc_repeat_index() const ;
    std::string desc_repeat_index(char NRT, size_t* _tot, size_t* _num0 ) const ;

    NPFold* get_global_aabb() const;
    NPFold* get_global_aabb_sibling_overlaps() const;

    std::string desc_node_ELVID() const ;
    std::string desc_node_ECOPYNO() const ;
    std::string desc_node_EBOUNDARY() const ;
    std::string desc_node_elist(const char* etag, const char* fallback) const ;


    void add_inst( glm::tmat4x4<double>& m2w, glm::tmat4x4<double>& w2m, int gas_idx, int nidx );
    void add_inst_identity( int gas_idx, int nidx );
    void add_inst();

    void narrow_inst();
    void clear_inst();
    std::string desc_inst() const ;
    std::string desc_inst_info() const ;
    std::string desc_inst_info_check() const;

    int find_inst_gas(        int q_gas_idx, int q_gas_ordinal ) const ;
    int find_inst_gas_slowly( int q_gas_idx, int q_gas_ordinal ) const ;
    void find_inst_gas_slowly_( std::vector<int>& v_inst_idx , int q_gas_idx ) const ;



    int get_inst_identity( glm::tvec4<int64_t>& col3, int ii ) const ;
    int get_inst_identity( int& inst_idx, int& gas_idx, int& sensor_identifier, int& sensor_index, int ii ) const ;

    // these DO have identity info in forth column
    const glm::tmat4x4<double>* get_inst(int idx) const ;
    const glm::tmat4x4<double>* get_iinst(int idx) const ;
    const glm::tmat4x4<float>*  get_inst_f4(int idx) const ;
    const glm::tmat4x4<float>*  get_iinst_f4(int idx) const ;





    void get_mtindex_range(int& mn, int& mx ) const ;
    std::string desc_mt() const ;
    std::string desc_bd() const ;

    void initStandard() ;

    static constexpr const char* _init_material_mapping_DUMP = "stree__init_material_mapping_DUMP" ;
    void init_material_mapping();

    int add_material( const char* name, unsigned g4index );
    int num_material() const ;

    int add_extra_surface( const char* name );
    int add_extra_surface( const std::vector<std::string>& names  );

    int get_surface( const char* name ) const ;
    int num_surface() const ;   // total including implicit


    int add_surface_implicit( const char* name );
    int get_surface_implicit( const char* name ) const ;
    int num_surface_implicit() const ;
    int num_surface_standard() const ; // total with implicit subtracted


    int add_boundary( const int4& bd_ );

    const char* get_material_name(int idx) const ;
    const char* get_surface_name(int idx) const ;
    std::string get_boundary_name( const int4& bd_, char delim ) const ;

    NPFold* get_surface_subfold(int idx) const ;

    //void import_bnd(const NP* bnd);
    void init_mtindex_to_mtline();
    int lookup_mtline( int mtindex ) const ;

    // experimental
    void populate_prim_nidx();
    void faux_importSolid();
    void faux_importSolidGlobal(int ridx, char ridx_type);
    void faux_importSolidFactor(int ridx, char ridx_type);
    int  faux_importPrim(int primIdx, const snode& node );
    const char* get_prname(int globalPrimIdx) const ;
    int  search_prim_for_nidx_first(int nidx) const ;

    void populate_nidx_prim();
    void check_nidx_prim() const ;
    int  get_prim_for_nidx(int nidx) const ;
    int  get_nidx_for_prim(int prim) const ;
    std::string desc_prim() const ;
    std::string desc_prim(int prim) const ;


    void localize_photon_inplace( sphoton& p ) const ;
    NP* localize_photon(const NP* photon, bool consistency_check) const ;
    void transform_consistency_check( const sphoton& l ) const;

    NP* create_photonlite_from_photon( const NP* photon ) const ;
    void create_photonlite_from_photon( sphotonlite& l, const sphoton& p ) const ;

};


/**
stree::stree
--------------

Q: why empty NPFold material and surface instead of nullptr ?


     wavelength(nullptr),
     energy(nullptr),
     rayleigh(nullptr),
     mat(nullptr),
     sur(nullptr),
     bd(nullptr),
     bnd(nullptr),
     optical(nullptr)

HMM the force_triangulate_solid envvar only relevant for stree creation, not with loaded stree ?

**/


inline stree::stree()
    :
    level(ssys::getenvint("stree__level", 0)),
    FREQ_CUT(ssys::getenvint(_FREQ_CUT, FREQ_CUT_DEFAULT)),
    force_triangulate_solid(ssys::getenvvar(stree__force_triangulate_solid,nullptr)),
    get_frame_dump(ssys::getenvbool(stree__get_frame_dump)),
    sensor_count(0),
    subs_freq(new sfreq),
    _csg(new s_csg),
    standard(new sstandard),
    material(new NPFold),
    surface(new NPFold),
    mesh(new NPFold),
    MOI(ssys::getenvvar("MOI", nullptr)),
    IPF(ssys::getenvvar("OPTICKS_INPUT_PHOTON_FRAME", nullptr)),
    loaddir(nullptr)
{
    init();
}

inline void stree::init()
{
    if(level > 0) std::cout
         << "stree::init "
         << " force_triangulate_solid [" << ( force_triangulate_solid ? force_triangulate_solid : "-" ) << "]"
         << std::endl
         ;
}


inline void stree::set_level(int level_)
{
    level = level_ ;
    if(level > 0)
    {
        std::cout
            << "stree::set_level " << level
            << " [adjust via envvar SSim__stree_level ]"
            << std::endl
            ;
    }
}

inline std::string stree::desc_size(char div) const
{
    std::stringstream ss ;
    ss
       << std::endl
       << "[stree::desc_size" << div
       << " mtname " << mtname.size() << div
       << " mtname_no_rindex " << mtname_no_rindex.size() << div
       << " mtindex " << mtindex.size() << div
       << " mtline " << mtline.size() << div
       << " mtindex_to_mtline " << mtindex_to_mtline.size() << div
       << " suname_raw " << suname_raw.size() << div
       << " suname " << suname.size() << div
       //<< " suindex " << suindex.size() << div
       << " vbd " << vbd.size() << div
       << " bdname " << bdname.size() << div
       << " implicit " << implicit.size() << div
       << " soname " << soname.size() << div
       << " force_triangulate_lvid " << force_triangulate_lvid.size() << div
       << " solids " << solids.size() << div
       << " sensor_count " << sensor_count << div
       << " nds " << nds.size() << div
       << " rem " << rem.size() << div
       << " tri " << tri.size() << div
       << " m2w " << m2w.size() << div
       << " w2m " << w2m.size() << div
       << " gtd " << gtd.size() << div
       << " digs " << digs.size() << div
       << " subs " << subs.size() << div
       << " soname " << soname.size() << div
       << " factor " << factor.size() << div
       << std::endl
       ;

    std::string str = ss.str();
    return str ;
}



/**
stree::save_desc
------------------

Save .txt files for each of the listed desc methods
within a *reldir* which defaults to "desc" which is
created within the *base* directory.

**/

inline void stree::save_desc(const char* base, const char* midl) const
{
    const char* fold = U::Resolve(base, midl, DESC);
    save_desc_(fold);
}
inline void stree::save_desc(const char* base) const
{
    const char* fold = U::Resolve(base, DESC);
    save_desc_(fold);
}


inline void stree::save_desc_(const char* fold) const
{
    std::cout << "[stree::save_desc_ fold [" << ( fold ? fold : "-" ) << "]\n" ;

    std::map<std::string, std::function<std::string()>> descMap ;
    populate_descMap(descMap);

    for (auto const& [k, fn] : descMap)
    {
        std::string name = k + ".txt" ;
        std::cout << "-stree::save_desc_ name [" << name.c_str() << "]\n" ;

        std::string desc = fn(); // move this after output as errors likely here

        U::WriteString( fold, name.c_str(), desc.c_str() );
    }
    std::cout << "]stree::save_desc_ fold [" << ( fold ? fold : "-" ) << "]\n" ;
}


inline std::string stree::desc_named(const char* key) const
{
    std::map<std::string, std::function<std::string()>> descMap ;
    populate_descMap(descMap);
    auto it = descMap.find(key);

    std::stringstream ss ;
    ss << "stree::desc_named key[" << ( key ? key : "-" ) << "]\n" ;


    if(it != descMap.end()) \
    {
        ss << it->second();   // access function and call it
    }
    else
    {
        ss << " ERROR : key not found in descMap \n" ;
    }
    std::string str = ss.str();
    return str ;
}


inline void stree::populate_descMap( std::map<std::string, std::function<std::string()>>& m ) const
{
    int NIDX = ssys::getenvint("NIDX", 0);
    int EDGE = ssys::getenvint("EDGE", 10);
    int PROGENY_EDGE = ssys::getenvint("PROGENY_EDGE", 1000);

    m["id"] = [this](){ return this->desc_id(); };
    m["meta"] = [this](){ return this->desc_meta(); };
    m["soname"] = [this](){ return this->desc_soname(); };
    m["lvid"] = [this](){ return this->desc_lvid(); };

    m["size"] = [this](){ return this->desc_size(); };
    m["vec"] = [this](){ return this->desc_vec(); };
    m["sub"] = [this](){ return this->desc_sub(); };
    m["progeny"] = [this,NIDX,PROGENY_EDGE](){ return this->desc_progeny(NIDX,PROGENY_EDGE); };

    m["sensor"] = [this](){ return this->desc_sensor(); };
    m["sensor_nd"] = [this,EDGE](){ return this->desc_sensor_nd(EDGE); };
    m["sensor_id"] = [this,EDGE](){ return this->desc_sensor_id(EDGE); };
    m["node_solids"] = [this](){ return this->desc_node_solids(); };
    m["nodes"] = [this](){ return this->descNodes(); };
    m["solids"] = [this](){ return this->desc_solids(); };
    m["prim"] = [this](){ return this->desc_prim(); };
    m["triangulate"] = [this](){ return this->desc_triangulate(); };
    m["factor"] = [this](){ return this->desc_factor(); };
    m["repeat_nodes"] = [this](){ return this->desc_repeat_nodes(); };

    m["NRT"] = [this](){ return this->desc_NRT(); };
    m["nds"] = [this](){ return this->desc_nds(); };
    m["rem"] = [this](){ return this->desc_rem(); };
    m["tri"] = [this](){ return this->desc_tri(); };

    m["node_ELVID"] = [this](){ return this->desc_node_ELVID(); };
    m["node_ECOPYNO"] = [this](){ return this->desc_node_ECOPYNO(); };
    m["node_EBOUNDARY"] = [this](){ return this->desc_node_EBOUNDARY(); };
    m["inst"] = [this](){ return this->desc_inst(); };
    m["inst_info"] = [this](){ return this->desc_inst_info(); };
    m["inst_info_check"] = [this](){ return this->desc_inst_info_check(); };
    m["mt"] = [this](){ return this->desc_mt(); };
    m["bd"] = [this](){ return this->desc_bd(); };

    m["subs_freq"] = [this](){ return this->subs_freq ? this->subs_freq->desc() : "-" ; };
    m["material"] = [this](){ return this->material ? this->material->desc() : "-" ; };
    m["surface"] = [this](){ return this->surface ? this->surface->desc() : "-" ; };
    m["mesh"] = [this](){ return this->mesh ? this->mesh->desc() : "-" ; };
    m["_csg"] = [this](){ return this->_csg ? this->_csg->desc() : "-" ; };

}

inline std::string stree::desc() const
{
    std::stringstream ss ;
    ss
       << std::endl
       << "[stree::desc"
       << desc_id()
       << desc_meta()
       << desc_size()
       << " stree.desc.subs_freq "
       << std::endl
       << ( subs_freq ? subs_freq->desc() : "-" )
       << std::endl
       << desc_factor()
       << std::endl
       << desc_repeat_nodes()
       << std::endl
       << desc_lvid()
       << std::endl
       ;

    if(level > 2) ss
       << "stree::desc.material "
       << std::endl
       << ( material ? material->desc() : "-" )
       << std::endl
       << " stree::desc.surface "
       << std::endl
       << ( surface ? surface->desc() : "-" )
       << std::endl
       << " stree::desc.mesh "
       << std::endl
       << ( mesh ? mesh->desc() : "-" )
       << std::endl
       << " stree::desc.csg "
       << std::endl
       << ( _csg ? _csg->desc() : "-" )
       << std::endl
       << "]stree::desc"
       << std::endl
       ;

    std::string str = ss.str();
    return str ;
}

inline std::string stree::desc_id() const
{
    std::stringstream ss ;
    ss << "[stree::desc_id\n" ;
    ss << " loaddir " << ( loaddir ? loaddir : "-" ) << "\n" ;
    ss << "]stree::desc_id\n" ;
    std::string str = ss.str();
    return str ;
}
inline std::string stree::desc_meta() const
{
    std::stringstream ss ;
    ss << "[stree::desc_meta\n" ;
    ss << "level:" << level << "\n" ;
    ss << "FREQ_CUT:" << FREQ_CUT << "\n" ;
    ss << "FREQ_CUT_DEFAULT:" << FREQ_CUT_DEFAULT << "\n" ;
    ss << "]stree::desc_meta\n" ;
    std::string str = ss.str();
    return str ;
}

inline std::string stree::desc_soname() const
{
    std::stringstream ss ;
    ss << "[stree::desc_soname\n" ;
    for(int i=0 ; i < int(soname.size()) ; i++) ss << "[" << soname[i] << "]\n" ;
    ss << "]stree::desc_soname\n" ;
    std::string str = ss.str();
    return str ;
}

inline std::string stree::desc_lvid() const
{
    std::stringstream ss ;
    ss << "[stree::desc_lvid\n" ;
    ss << "force_triangulate_lvid.size " << force_triangulate_lvid.size() << "\n" ;

    int sum[3] = {0,0,0} ;

    for(int i=0 ; i < int(soname.size()) ; i++)
    {
        const char* lvn = soname[i].c_str();
        bool starting = false ; // ie MatchAll not MatchStart
        int lvid = find_lvid(lvn, starting);
        bool ift = is_force_triangulate(lvid) ;

        int count_N = count_lvid_nodes(lvid, 'N' );
        int count_R = count_lvid_nodes(lvid, 'R' );
        int count_T = count_lvid_nodes(lvid, 'T' );

        ss
           << " i " << std::setw(4) << i
           << " lvid " << std::setw(4) << lvid
           << " is_force_triangulate " << ( ift ? "YES" : "NO " )
           << " count_N/R/T "
           << std::setw(6) << count_N
           << std::setw(6) << count_R
           << std::setw(6) << count_T
           << " lvn " << lvn
           << "\n"
           ;

        sum[0] += count_N ;
        sum[1] += count_R ;
        sum[2] += count_T ;

    }

    ss << "   " << "    "
       << "      " << "    "
       << "                      " << "   "
       << "   sum_N/R/T "
       << std::setw(6) << sum[0]
       << std::setw(6) << sum[1]
       << std::setw(6) << sum[2]
       << "\n"
       ;

    ss << " nds.size " << nds.size() << "\n" ;
    ss << " rem.size " << rem.size() << "\n" ;
    ss << " tri.size " << tri.size() << "\n" ;
    ss << "]stree::desc_lvid\n" ;
    std::string str = ss.str();
    return str ;
}

/**
stree::desc_lvid_unique
------------------------

Counts unique lvid from some_lvid and presents unique table
with occurence counts and solid names from soname. The table
is ordered by descending occurence counts.

**/


inline std::string stree::desc_lvid_unique(const std::vector<int>& some_lvid) const
{
    // count unique lvid
    std::vector<int>           u_lvid ;
    std::vector<std::size_t>   c_lvid ;  // count
    std::vector<std::size_t>   o_lvid ;  // order
    std::vector<std::size_t>   x_lvid ;  // first index

    s_unique( u_lvid, some_lvid.begin(), some_lvid.end(), &c_lvid, &o_lvid, &x_lvid );

    std::stringstream ss ;
    ss
        << "[stree::desc_unique_lvid\n"
        << " some_lvid.size " << some_lvid.size() << "\n"
        << " u_lvid.size " << u_lvid.size() << "\n"
        << " c_lvid.size " << c_lvid.size() << "\n"
        << " o_lvid.size " << o_lvid.size() << "\n"
        << " x_lvid.size " << x_lvid.size() << "\n"
        << s_unique_desc( u_lvid, &soname, &c_lvid, &o_lvid, &x_lvid ) << "\n"
        << "]stree::desc_unique_lvid\n"
        ;

    std::string str = ss.str();
    return str ;
}





/**
stree::desc_vec
-----------------

Description of subs_freq showing all subs and frequencies without any cut.

**/

inline std::string stree::desc_vec() const
{
    const sfreq::VSU& vsu = subs_freq->vsu ;
    std::stringstream ss ;
    for(unsigned i=0 ; i < vsu.size() ; i++)
    {
        const sfreq::SU& su = vsu[i] ;
        const char* sub = su.first.c_str() ;
        int freq = su.second ;

        ss << std::setw(3) << i
           << " : "
           << std::setw(32) << sub
           << " : "
           << std::setw(6) << freq
           << std::endl
           ;
    }
    std::string s = ss.str();
    return s;
}

/**
stree::desc_sub
----------------

Description of subtree digests and their frequencies obtained from "(sfreq*)subs_freq"
For all:false only qualified repeats are listed.

The depth range of all nodes with each subtree digest is listed
as well as the nidx of the first node with the digest and the
soname corresponding to that first nidx.::

    st.desc_sub(false)
        0 : 1af760275cafe9ea890bfa01b0acb1d1 : 25600 de:( 6  6) 1st:194249 PMT_3inch_pmt_solid0x66e59f0
        1 : 1e410142530e54d54db8aaaccb63b834 : 12612 de:( 6  6) 1st: 70965 NNVTMCPPMTsMask_virtual0x5f5f900
        2 : 0077df3ebff8aeec56c8a21518e3c887 :  5000 de:( 6  6) 1st: 70972 HamamatsuR12860sMask_virtual0x5f50d40
        3 : 019f9eccb5cf94cce23ff7501c807475 :  2400 de:( 4  4) 1st:322253 mask_PMT_20inch_vetosMask_virtual0x5f62e40
        4 : c051c1bb98b71ccb15b0cf9c67d143ee :   590 de:( 6  6) 1st: 68493 sStrutBallhead0x5853640
        5 : 5e01938acb3e0df0543697fc023bffb1 :   590 de:( 6  6) 1st: 69083 uni10x5832ff0
        6 : cdc824bf721df654130ed7447fb878ac :   590 de:( 6  6) 1st: 69673 base_steel0x58d3270
        7 : 3fd85f9ee7ca8882c8caa747d0eef0b3 :   590 de:( 6  6) 1st: 70263 uni_acrylic10x597c090
        8 : 7d9a644fae10bdc1899c0765077e7a33 :   504 de:( 7  7) 1st:    15 sPanel0x71a8d90

25600+12612+5000+2400+590*4+504+1=48477 this matches the number of GGeo->CSGFoundry inst

**/

inline std::string stree::desc_sub(bool all) const
{
    unsigned num = subs_freq->get_num();
    std::stringstream ss ;
    for(unsigned i=0 ; i < num ; i++)
    {
        const char* sub = subs_freq->get_key(i);
        int freq = subs_freq->get_freq(i);   // -ve freq means disqualified
        if(all == false && freq < FREQ_CUT) continue ;
        ss << desc_sub(sub) << std::endl ;
    }
    std::string str = ss.str();
    return str ;
}

inline std::string stree::desc_sub(const char* sub) const
{
    int first_nidx = get_first(sub);

    unsigned mn, mx ;
    get_depth_range(mn,mx,sub);

    std::stringstream ss ;
    ss << subs_freq->desc(sub)
       << " de:"
       << "(" << std::setw(2) << mn
       << " " << std::setw(2) << mx
       << ")"
       << " 1st:" << std::setw(6) << first_nidx
       << " " <<  get_soname(first_nidx)
       ;
    std::string str = ss.str();
    return str ;
}



/**
stree::Digest
----------------------

Progeny digest needs to include transforms + lvid of subnodes,
but only lvid of the upper subtree node.

**/

inline std::string stree::Digest(int lvid, const glm::tmat4x4<double>& tr ) // static
{
    sdigest u ;
    u.add( lvid );
    u.add( (char*)glm::value_ptr(tr), sizeof(double)*16 ) ;
    std::string dig = u.finalize();
    return dig ;
}

inline std::string stree::Digest(int lvid ) // static
{
    return sdigest::Int(lvid);
}


template<typename T>
inline int stree::GetPointerIndex( const std::vector<const T*>& vec, const T* obj) // static
{
    if( obj == nullptr || vec.size() == 0 ) return -1 ;
    size_t idx = std::distance( vec.begin(), std::find(vec.begin(), vec.end(), obj ));
    return idx < vec.size() ? int(idx) : -1 ;
}

template<typename T>
inline int stree::GetValueIndex( const std::vector<T>& vec, const T& obj) // static
{
    size_t idx = std::distance( vec.begin(), std::find(vec.begin(), vec.end(), obj ));
    return idx < vec.size() ? int(idx) : -1 ;
}



inline void stree::get_children( std::vector<int>& children , int nidx ) const
{
    int num_nd = nds.size();
    bool nidx_expect = nidx < num_nd ;
    if(!nidx_expect) std::cerr
        << "stree::get_children"
        << " nidx_expect " << ( nidx_expect ? "YES" : "NO ")
        << " num_nd " << num_nd
        << " nidx " << nidx
        << "\n"
        ;
    if(!nidx_expect) return ;


    const snode& nd = nds[nidx];
    bool nd_expect = nd.index == nidx ;
    if(!nd_expect) std::cerr
        << "stree::get_children"
        << " nd.index " << nd.index
        << " nidx " << nidx
        << " num_nd " << num_nd
        << " nidx_expect " << ( nidx_expect ? "YES" : "NO " )
        << " nd_expect " << ( nd_expect ? "YES" : "NO " )
        << "\n"
        ;
    assert( nd_expect );

    int ch = nd.first_child ;
    while( ch > -1 )
    {
        const snode& child = nds[ch] ;
        assert( child.parent == nd.index );
        children.push_back(child.index);
        ch = child.next_sibling ;
    }
    assert( int(children.size()) == nd.num_child );
}

inline void stree::get_progeny( std::vector<int>& progeny , int nidx ) const
{
    std::vector<int> children ;
    get_children(children, nidx);
    std::copy(children.begin(), children.end(), std::back_inserter(progeny));
    for(unsigned i=0 ; i < children.size() ; i++) get_progeny(progeny, children[i] );
}


inline std::string stree::desc_progeny(int nidx, int edge) const
{
    int num_nd = nds.size();
    bool nidx_valid = nidx < num_nd ;

    std::stringstream ss ;
    ss << "stree::desc_progeny\n"
       << " nidx " << nidx << "\n"
       << " nidx_valid " << ( nidx_valid ? "YES" : "NO " ) << "\n"
       ;


    if( nidx_valid )
    {
        std::vector<int> progeny ;
        get_progeny(progeny, nidx );
        sfreq* sf = make_freq(progeny);
        sf->sort();
        int num_progeny = progeny.size() ;

        ss
           << " num_progeny " << num_progeny << "\n"
           << " edge " << edge << "\n"
           << "[sf.desc\n"
           << sf->desc()
           << "]sf.desc\n"
           << " i " << std::setw(6) << -1
           << desc_node(nidx, true )
           << "\n"
           ;


        for(int i=0 ; i < num_progeny ; i++)
        {
            int nix = progeny[i] ;
            int depth = get_depth(nix);

            if( edge == 0 || i < edge || i > num_progeny - edge )
            {
                ss
                    << " i " << std::setw(6) << i
                    << " depth " << std::setw(2) << depth
                    << desc_node_(nix, sf )
                    << "\n"
                    ;
            }
            else if( i == edge )
            {
                ss
                    << " i " << std::setw(6) << i
                    << " depth " << std::setw(2) << depth
                    << " ... "
                    << "\n"
                    ;
            }
        }
    }


    std::string str = ss.str();
    return str ;
}


inline void stree::traverse(int nidx) const
{
    traverse_r(nidx, 0, -1);
}

inline void stree::traverse_r(int nidx, int depth, int sibdex) const
{
    std::vector<int> children ;
    get_children(children, nidx);

    const snode& nd = nds[nidx] ;

    assert( nd.index == nidx );
    assert( nd.depth == depth );
    assert( nd.sibdex == sibdex );
    assert( nd.num_child == int(children.size()) );

    const char* so = get_soname(nidx);

    if(nd.sensor_id > -1 )
    if(level > 0) std::cout
        << "stree::traverse_r"
        << " "
        << nd.desc()
        << " so " << so
        << std::endl
        ;

    for(unsigned i=0 ; i < children.size() ; i++) traverse_r(children[i], depth+1, i );
}


/**
stree::reorderSensors : changes nd.sensor_index across entire tree
----------------------------------------------------------------------

Invoked from U4Tree::identifySensitive

1. recursive node traverse changing nd.sensor_index
   into preorder traverse order

2. node loop collecting nd.sensor_id and updating
   stree::sensor_id vector


This attempts to mimic the preorder traverse sensor order
used by GGeo/CSG_GGeo to facilitate comparison.

HMM: I expect the same thing could be done by simply iterating over nds
as the snode are collected in preorder ?

**/

inline void stree::reorderSensors()
{
    if(level > 0) std::cout
        << "[ stree::reorderSensors"
        << std::endl
        ;

    sensor_count = 0 ;
    reorderSensors_r(0);

    if(level > 0) std::cout
        << "] stree::reorderSensors"
        << " sensor_count " << sensor_count
        << std::endl
        ;

    // change sensor_id vector by looping over
    // all nodes collecting it when > -1
    get_sensor_id(sensor_id);

    assert( sensor_count == sensor_id.size() );
}

/**
stree::reorderSensors_r
------------------------

For nodes with sensor_id > -1 change the sensor_index
into a 0-based preorder traversal count index.

**/

inline void stree::reorderSensors_r(int nidx)
{
    snode& nd = nds[nidx] ;

    if( nd.sensor_id > -1 )
    {
        nd.sensor_index = sensor_count ;
        sensor_count += 1 ;
    }

    std::vector<int> children ;
    get_children(children, nidx);
    for(unsigned i=0 ; i < children.size() ; i++) reorderSensors_r(children[i]);
}


/**
stree::get_sensor_id from snode nds
-------------------------------------

List *nd.sensor_id* obtained by iterating over all *nds* of the geometry.
As the *nds* vector is in preorder traversal order, the order of
the *sensor_id* should correspond to *sensor_index* from 0 to num_sensor-1.

**/

inline void stree::get_sensor_id( std::vector<int>& arg_sensor_id ) const
{
    arg_sensor_id.clear();
    for(unsigned nidx=0 ; nidx < nds.size() ; nidx++)
    {
        const snode& nd = nds[nidx] ;
        if( nd.sensor_id > -1 ) arg_sensor_id.push_back(nd.sensor_id) ;
    }
}

inline const char* stree::get_sensor_name( size_t sensor_name_idx ) const
{
    size_t num_sensor_name = sensor_name.size();
    return sensor_name_idx < num_sensor_name ? sensor_name[sensor_name_idx].c_str() : nullptr ;
}


/**
stree::find_nodes_with_sensor_id
---------------------------------

off-by-one suspicion::

    MOI=SID:50055 cxr_min.sh  # staked PMT

But the identity from cxt_min.sh is 50056

**/


inline void stree::find_nodes_with_sensor_id( std::vector<snode>& nodes, int q_sensor_id ) const
{
    unsigned num_nd = nds.size();
    for(unsigned nidx=0 ; nidx < num_nd ; nidx++)
    {
        const snode& nd = nds[nidx] ;
        if( nd.sensor_id == q_sensor_id ) nodes.push_back(nd);
    }
}
inline int stree::get_ordinal_nidx_with_sensor_id( int q_sensor_id, int ordinal ) const
{
    std::vector<snode> nodes ;
    find_nodes_with_sensor_id( nodes, q_sensor_id );
    int num = nodes.size() ;
    return ordinal > -1 && ordinal < num ? nodes[ordinal].index : -1 ;
}



inline void stree::find_nodes_with_sensor_index( std::vector<snode>& nodes, int q_sensor_index ) const
{
    unsigned num_nd = nds.size();
    for(unsigned nidx=0 ; nidx < num_nd ; nidx++)
    {
        const snode& nd = nds[nidx] ;
        if( nd.sensor_index == q_sensor_index ) nodes.push_back(nd);
    }
}
inline int stree::get_ordinal_nidx_with_sensor_index( int q_sensor_index, int ordinal ) const
{
    std::vector<snode> nodes ;
    find_nodes_with_sensor_index( nodes, q_sensor_index );
    int num = nodes.size() ;
    return ordinal > -1 && ordinal < num ? nodes[ordinal].index : -1 ;
}







/**
stree::postcreate
------------------

Called for reporting from U4Tree::Create

**/

inline void stree::postcreate() const
{
    std::cout << "[stree::postcreate" << std::endl ;

    std::cout << desc_sensor() ;
    std::cout << desc_sensor_nd(0) ;
    std::cout << desc_sensor_id(10) ;

    std::cout << "]stree::postcreate" << std::endl ;
}


/**
stree::desc_sensor
------------------

When live running from an original Geant4 geometry
volume names do not have pointers in them, so the
number of unique sensor volume names is small, eg ~6 for JUNO.

When running from a GDML "recreated" geometry the volume
names include pointers causing every volume to have a
unique name...

**/

inline std::string stree::desc_sensor() const
{
    int num_sensor_name = sensor_name.size() ;
    std::stringstream ss ;
    ss << "stree::desc_sensor" << std::endl
       << " sensor_id.size " << sensor_id.size() << std::endl
       << " sensor_count " << sensor_count << std::endl
       << " num_sensor_name " << num_sensor_name << " (expect small number of unique names)"
       << std::endl
       ;

    int edgeitems = 20 ;

    ss << "sensor_name[" << std::endl  ;
    for(int i=0; i < num_sensor_name ; i++)
    {
        if( i < edgeitems || i > num_sensor_name - edgeitems )
        {
            size_t sensor_name_idx = i ;
            const char* name = get_sensor_name(sensor_name_idx);
            ss << ( name ? name : "-" ) << std::endl ;
        }
        else if( i == edgeitems )
        {
            ss << "..." << std::endl ;
        }
    }
    ss << "]" << std::endl  ;
    std::string str = ss.str();
    return str ;
}

inline int stree::get_num_nd_sensor() const
{
    int num_nd = nds.size() ;
    int num_nd_sensor = 0 ;
    for(int nidx=0 ; nidx < num_nd ; nidx++) if(nds[nidx].sensor_id > -1) num_nd_sensor += 1 ;
    return num_nd_sensor ;
}

inline void stree::get_sensor_nidx( std::vector<int>& sensor_nidx ) const
{
    int num_nd = nds.size() ;
    for(int nidx=0 ; nidx < num_nd ; nidx++)
        if(nds[nidx].sensor_id > -1 )
            sensor_nidx.push_back(nidx) ;
}



/**
stree::desc_sensor_nd
-----------------------


**/


inline std::string stree::desc_sensor_nd(int edge) const
{
    int num_nd = nds.size() ;
    int num_nd_sensor = get_num_nd_sensor() ;

    std::vector<int> sensor_nidx ;
    get_sensor_nidx(sensor_nidx);

    int num_sid = sensor_nidx.size() ;
    assert( num_sid == num_nd_sensor );

    size_t num_sensor_name = sensor_name.size();

    std::stringstream ss ;
    ss << "[stree::desc_sensor_nd" << std::endl ;
    ss << " edge            " << edge << std::endl ;
    ss << " num_nd          " << num_nd << std::endl ;
    ss << " num_nd_sensor   " << num_nd_sensor << std::endl ;
    ss << " num_sid         " << num_sid << std::endl ;
    ss << " num_sensor_name " << num_sensor_name << std::endl ;

    int offset = -1 ;


    for(int i=0 ; i < num_sid ; i++)
    {
        int nidx = sensor_nidx[i] ;
        int n_nidx = i < num_sid - 1 ? sensor_nidx[i+1] : sensor_nidx[i] ;

        const snode& nd = nds[nidx] ;
        const snode& n_nd = nds[n_nidx] ;

        int sid = nd.sensor_id ;
        int n_sid = n_nd.sensor_id ;

        assert( sid > -1 );
        assert( n_sid > -1 );

        bool head = i < edge ;
        bool tail = (i > (num_sid - edge)) ;
        bool tran = std::abs(n_sid - sid) > 1 ;

        if(tran) offset=0 ;
        bool tran_post = offset > -1 && offset < 4 ;

        if(head || tail || tran || tran_post)
        {
            const char* name = get_sensor_name(nd.sensor_name);
            ss
                << " nidx " << std::setw(6) << nidx
                << " i " << std::setw(6) << i
                << " sensor_id " << std::setw(6) << nd.sensor_id
                << " sensor_index " << std::setw(6) << nd.sensor_index
                << " sensor_name " << std::setw(6) << nd.sensor_name
                << " [" << ( name ? name : "-" ) << "]"
                << std::endl
                ;
        }
        else if(i == edge)
        {
            ss << "..." << std::endl ;
        }
        offset += 1 ;
    }
    ss << "]stree::desc_sensor_nd" << std::endl ;
    std::string str = ss.str();
    return str ;
}



inline std::string stree::desc_sensor_id(unsigned edge) const
{
    unsigned num_sid = sensor_id.size() ;
    std::stringstream ss ;
    ss << "stree::desc_sensor_id sensor_id.size "
       << num_sid
       << std::endl
       << "["
       << std::endl
       ;

    int offset = -1 ;
    for(unsigned i=0 ; i < num_sid ; i++)
    {
        int sid = sensor_id[i] ;
        int nid = i < num_sid - 1 ? sensor_id[i+1] : sid ;

        bool head = i < edge ;
        bool tail = (i > (num_sid - edge)) ;
        bool tran = std::abs(nid - sid) > 1 ;

        if(tran) offset=0 ;
        bool tran_post = offset > -1 && offset < 4 ;

        if(head || tail || tran || tran_post)
        {
            ss << std::setw(7) << i << " sid " << std::setw(8) << sid << std::endl ;
        }
        else if(i == edge)
        {
            ss << "..." << std::endl ;
        }
        offset += 1 ;
    }
    ss << "]" ;
    std::string s = ss.str();
    return s ;
}

inline std::string stree::DescSensor( const std::vector<int>& sensor_identifier, const std::vector<int>& sensor_index, unsigned edge )  // static
{
    assert( sensor_identifier.size() == sensor_index.size() );
    unsigned num_sensor = sensor_identifier.size() ;

    std::stringstream ss ;
    ss << "stree::DescSensor num_sensor " << num_sensor << std::endl ;
    unsigned offset = 0 ;
    for(unsigned i=0 ; i < num_sensor ; i++)
    {
        int s_index      = sensor_index[i] ;
        int s_identifier = sensor_identifier[i] ;
        int n_identifier = i < num_sensor - 1 ? sensor_identifier[i+1] : s_identifier ;

        bool jump = std::abs(n_identifier - s_identifier) > 1 ; // sensor identifier transition
        if(jump) offset = 0 ;

        if( i < edge || i > num_sensor - edge || offset < 5 )
        {
            ss
                << " i " << std::setw(7) << i
                << " s_index " << std::setw(7) << s_index
                << " s_identifier " << std::setw(7) << s_identifier
                << std::endl
                ;
        }
        else if( i == edge || i == num_sensor - edge )
        {
            ss << "..." << std::endl ;
        }
        offset += 1 ;
    }

    std::string s = ss.str();
    return s ;
}





/**
stree::lookup_sensor_identifier
---------------------------------

1. arg_sensor_identifier vector is resized to match the size of arg_sensor_index
2. for arg_sensor_index that are not "not-a-sensor" returns s_identifier from stree::sensor_id vector

This is used from CSG_GGeo_Convert::addInstances

**/

inline void stree::lookup_sensor_identifier(
             std::vector<int>& arg_sensor_identifier,
       const std::vector<int>& arg_sensor_index,
       bool one_based_index,
       bool verbose,
       unsigned edge ) const
{
    if(verbose) std::cerr
         << "stree::lookup_sensor_identifier.0"
         << " arg_sensor_identifier.size " << arg_sensor_identifier.size()
         << " arg_sensor_index.size " << arg_sensor_index.size()
         << " sensor_id.size " << sensor_id.size()
         << " edge " << edge
         << std::endl
         ;

    arg_sensor_identifier.resize(arg_sensor_index.size());

    unsigned num_lookup = arg_sensor_index.size() ;
    for(unsigned i=0 ; i < num_lookup ; i++)
    {
        int s_index = one_based_index ? arg_sensor_index[i] - 1 : arg_sensor_index[i] ;
        // "correct" 1-based to be 0-based
        bool s_index_inrange = s_index > -1 && s_index < int(sensor_id.size()) ;
        int s_identifier = s_index_inrange ? sensor_id[s_index] : -1 ;
        arg_sensor_identifier[i] = s_identifier ;

        if(verbose)
        {
            if( i < edge || i > num_lookup - edge)
            {
                std::cerr
                    << "stree::lookup_sensor_identifier.1"
                    << " i " << std::setw(3) << i
                    << " s_index " << std::setw(7) << s_index
                    << " s_index_inrange " << std::setw(1) << s_index_inrange
                    << " s_identifier " << std::setw(7) << s_identifier
                    << " sensor_id.size " << std::setw(7) << sensor_id.size()
                    << std::endl
                    ;
            }
            else if( i == edge )
            {
                std::cerr
                    << "stree::lookup_sensor_identifier.1"
                    << " i " << std::setw(3) << i
                    << " ... "
                    << std::endl
                    ;
            }
        }      // verbose
    }          // over num_lookup
}


inline sfreq* stree::make_progeny_freq(int nidx) const
{
    std::vector<int> progeny ;
    get_progeny(progeny, nidx );
    return make_freq(progeny);
}

inline sfreq* stree::make_freq(const std::vector<int>& nodes ) const
{
    sfreq* sf = new sfreq ;
    for(unsigned i=0 ; i < nodes.size() ; i++)
    {
        int nidx = nodes[i];
        sf->add(get_sub(nidx));
    }
    return sf ;
}

/**
stree::find_lvid
------------------

Find lvid index of solid with name q_soname

**/

inline int stree::find_lvid(const char* q_soname, bool starting ) const
{
    int lvid = -1 ;
    for(unsigned i=0 ; i < soname.size() ; i++)
    {
        const char* name = soname[i].c_str();
        if(sstr::Match( name, q_soname, starting))
        {
            lvid = i ;
            break ;
        }
    }
    return lvid ;
}


/**
stree::get_node_vector
-----------------------

The *nds* vector includes all the structural nodes (aka volumes) with the
*rem* and *tri* vectors being subsets of those.

**/

inline const std::vector<snode>* stree::get_node_vector( char _src ) const
{
    const std::vector<snode>* src = nullptr ;
    switch( _src )
    {
        case 'N': src = &nds ; break ;
        case 'R': src = &rem ; break ;
        case 'T': src = &tri ; break ;
    }
    return src ;
}

inline const char* stree::get_node_vector_name( char _src ) const
{
    const char* name = nullptr ;
    switch( _src )
    {
        case 'N': name = NDS ; break ;
        case 'R': name = REM ; break ;
        case 'T': name = TRI ; break ;
    }
    return name ;
}





/**
stree::find_lvid_nodes_
-------------------------

Collect all snode from src vector nds/rem/tri which have the provided lvid shape into nodes vector.

**/

inline void stree::find_lvid_nodes_( std::vector<snode>& nodes, int lvid, char _src ) const
{
    const std::vector<snode>* src = get_node_vector(_src);
    for(unsigned i=0 ; i < src->size() ; i++)
    {
        const snode& sn = (*src)[i] ;
        if( _src == 'N' )
        {
            assert( int(i) == sn.index );
        }
        if(sn.lvid == lvid) nodes.push_back(sn) ;
    }
}

/**
stree::find_lvid_nodes
-----------------------

Collect all snode::index from src vector nds/rem/tri which have the provided lvid shape into nodes vector.
NB this should correpond to the absolute nidx indices not the indices into the selected src (unless the
src is nds which corresponds to all nodes)

**/

inline void stree::find_lvid_nodes( std::vector<int>& nodes, int q_lvid, char _src ) const
{
    const std::vector<snode>* src = get_node_vector(_src);
    for(unsigned i=0 ; i < src->size() ; i++)
    {
        const snode& sn = (*src)[i] ;
        if( _src == 'N' )
        {
            assert( int(i) == sn.index );
        }
        if(sn.lvid == q_lvid) nodes.push_back(sn.index) ;
    }
}

inline void stree::find_lvid_copyno_nodes( std::vector<int>& nodes, int q_lvid, int q_copyno, char _src ) const
{
    const std::vector<snode>* src = get_node_vector(_src);
    for(unsigned i=0 ; i < src->size() ; i++)
    {
        const snode& sn = (*src)[i] ;
        if( _src == 'N' )
        {
            assert( int(i) == sn.index );
        }
        if(sn.lvid == q_lvid && sn.copyno == q_copyno) nodes.push_back(sn.index) ;
    }
}












/**
stree::find_lvid_nodes
-------------------------

1. lookup int:lvid from q_soname, for starting:true only a string start match is used
2. collect snode::index of all structural snode with int:lvid

**/

inline void stree::find_lvid_nodes( std::vector<int>& nodes, const char* q_soname, bool starting ) const
{
    int lvid = find_lvid(q_soname, starting);
    find_lvid_nodes(nodes, lvid, 'N' );
}


inline int stree::count_lvid_nodes( int lvid, char _src ) const
{
    std::vector<int> nodes ;
    find_lvid_nodes( nodes, lvid, _src );
    return nodes.size();
}



/**
stree::find_lvid_node
---------------------

1. find all lvid node index
2. return the ordinal-th node index

**/
inline int stree::find_lvid_node( const char* q_soname, int ordinal ) const
{
    std::vector<int> nodes ;
    bool starting = true ;
    find_lvid_nodes(nodes, q_soname, starting );
    if(ordinal < 0) ordinal += nodes.size() ; // -ve ordinal counts from back

    return ordinal > -1 && ordinal < int(nodes.size()) ? nodes[ordinal] : -1 ;
}

/**
stree::find_lvid_node
----------------------

1. split q_spec on ':' into vector of elements (str:q_soname, int:middle, int:q_ordinal)

   * default ints are zero
   * HMM: MIDDLE REQUIRED TO BE ZERO CURRENTLY

2. lookup nidx using (str:q_soname,int:ordinal)


**/
inline int stree::find_lvid_node( const char* q_spec ) const
{
    std::vector<std::string> elem ;
    sstr::Split(q_spec, ':', elem );

    const char* q_soname  = elem.size() > 0 ? elem[0].c_str() : nullptr ;
    const char* q_middle  = elem.size() > 1 ? elem[1].c_str() : nullptr ;
    const char* q_ordinal = elem.size() > 2 ? elem[2].c_str() : nullptr ;

    int middle  = q_middle  ? std::atoi(q_middle)  : 0 ;
    int ordinal = q_ordinal ? std::atoi(q_ordinal) : 0 ;

    bool middle_expect = middle == 0  ;
    if(!middle_expect) std::cerr << "stree::find_lvid_node middle_expect " << std::endl ;
    assert( middle_expect ); // slated for use with global addressing (like MOI)

    int nidx = find_lvid_node(q_soname, ordinal);
    return nidx ;
}











/**
stree::pick_lvid_ordinal_node
-------------------------------

For ridx_type '?' look for the frame first using rem 'R' nodes and then tri 'T' nodes

**/
inline const snode* stree::pick_lvid_ordinal_node( int lvid, int lvid_ordinal, char ridx_type  ) const
{
    const snode* _node = nullptr ;
    assert( ridx_type == 'R' || ridx_type == 'T' || ridx_type == '?' );
    if( ridx_type == 'R' || ridx_type == 'T' )  // remainder OR triangulated
    {
        _node = _pick_lvid_ordinal_node(lvid, lvid_ordinal, ridx_type );
    }
    else if( ridx_type == '?' )
    {
        _node = _pick_lvid_ordinal_node(lvid, lvid_ordinal, 'R' );
        if(_node == nullptr)
        {
            _node = _pick_lvid_ordinal_node(lvid, lvid_ordinal, 'T' );
        }
    }
    return _node ;
}


/**
stree::_pick_lvid_ordinal_node
-------------------------------

Returns selected node (pointer into nds vector)

1. collect indices of all snode (volumes) with lvid shape from the ridx_type vector nds/rem/tri
2. select the ordinal-th snode (-ve ordinal counts from back of the selected set)
3. use selected nn node index from find_lvid_nodes, which is an absolute nidx
   to return pointer into the nds vector or nullptr

**/
inline const snode* stree::_pick_lvid_ordinal_node( int lvid, int lvid_ordinal, char ridx_type  ) const
{
    std::vector<int> nn ;
    find_lvid_nodes( nn, lvid, ridx_type );

    int num = nn.size() ;
    if( lvid_ordinal < 0 ) lvid_ordinal += num ;
    bool valid =  lvid_ordinal > -1 && lvid_ordinal < num ;
    int nidx = valid ? nn[lvid_ordinal] : -1 ;

    const snode* nds_data = nds.data() ;
    return nidx > -1 && nidx < int(nds.size()) ? nds_data + nidx : nullptr ;
}

/**
stree::pick_lvid_ordinal_repeat_ordinal_inst_
----------------------------------------------

1. pick_lvid_ordinal_node provides the snode, giving the repeat_index (aka gas_idx)
2. find_inst_gas uses that repeat_index and the repeat_ordinal to access the instance index

This is trying to repeat the MOI logic from CSGTarget::getInstanceTransform

**/

inline int stree::pick_lvid_ordinal_repeat_ordinal_inst_( int lvid, int lvid_ordinal, int repeat_ordinal ) const
{
    const snode* n = _pick_lvid_ordinal_node(lvid, lvid_ordinal, 'N' );
    if( n == nullptr ) return -1 ;

    int q_gas_idx = n->repeat_index ;  // aka gas_idx
    int q_gas_ordinal = repeat_ordinal ;
    int inst_idx = find_inst_gas( q_gas_idx, q_gas_ordinal );

    return inst_idx ;
}


/**
stree::parse_spec
------------------

Parse string of below form into lvid index by name lookup
from 1st field and integers lvid_ordinal repeat_ordinal from 2nd and 3rd::

    Hama:0:0
    NNVT:0:0
    Hama:0:1000
    NNVT:0:1000
    sDeadWater:0:0
    GZ1.A06_07_FlangeI_Web_FlangeII:0:0
    GZ1.B06_07_FlangeI_Web_FlangeII:0:0
    GZ1.A06_07_FlangeI_Web_FlangeII:15:0
    GZ1.B06_07_FlangeI_Web_FlangeII:15:0
    0:0:0

When no 2nd and 3rd field is provided eg with "sDeadWater" the
ordinals default to 0.

A integer string in the first field is converted to lvid int.

TODO: get this to ignore comments in the q_spec line like::

    sDeadWater:0:-1   # some comment

**/

inline int stree::parse_spec(
    int& lvid,
    int& lvid_ordinal,
    int& repeat_ordinal,
    const char* q_spec ) const
{
    std::vector<std::string> elem ;
    sstr::Split(q_spec, ':', elem );

    const char* q_soname  = elem.size() > 0 ? elem[0].c_str() : nullptr ;
    const char* q_lvid_ordinal  = elem.size() > 1 ? elem[1].c_str() : nullptr ;
    const char* q_repeat_ordinal = elem.size() > 2 ? elem[2].c_str() : nullptr ;


    if(sstr::IsInteger(q_soname))
    {
        lvid = sstr::To<int>(q_soname) ;
    }
    else
    {
        bool starting = true ;
        lvid = find_lvid(q_soname, starting);
    }

    if(lvid == -1 )
    {
        std::cerr << "stree::parse_spec FAILED to find lvid for q_soname [" << ( q_soname ? q_soname : "-" ) << "]\n" ;
        std::cerr << desc_soname() ;
    }
    if( lvid == -1 ) return -1 ;

    lvid_ordinal = q_lvid_ordinal  ? std::atoi(q_lvid_ordinal) : 0 ;
    repeat_ordinal = q_repeat_ordinal ? std::atoi(q_repeat_ordinal)  : 0 ;

    return 0 ;
}

inline int stree::pick_lvid_ordinal_repeat_ordinal_inst( const char* q_spec ) const
{
    int lvid ;
    int lvid_ordinal ;
    int repeat_ordinal ;
    [[maybe_unused]] int rc = parse_spec( lvid, lvid_ordinal, repeat_ordinal, q_spec );
    assert( rc == 0 );
    int inst_idx = pick_lvid_ordinal_repeat_ordinal_inst_( lvid, lvid_ordinal, repeat_ordinal );
    return inst_idx ;
}



/**
stree::get_frame_f4
--------------------

transitional method to match with CSGFoundry::getFrame

See ~/o/notes/issues/sframe_dtor_double_free_from_CSGOptiX__initFrame.rst

**/

inline void stree::get_frame_f4( sframe& fr, int idx ) const
{
    typedef glm::tmat4x4<float> M44 ;

    const M44* _m2w = get_inst_f4(idx);
    const M44* _w2m = get_iinst_f4(idx);

    assert( sizeof(M44) == sizeof(fr.m2w ) );
    memcpy( fr.m2w.data(), _m2w , sizeof(M44) );
    memcpy( fr.w2m.data(), _w2m , sizeof(M44) );
}








/**
stree::get_frame_moi
---------------------

This is invoked from high level initialization stacks such as::

    CSGOptiXRenderInteractiveTest::init
    SGLM::setTreeScene

Special cased MOI envvar starting "EXTENT:" normally MOI is of the below form::

    sWaterTube:0:-1


**/

inline sfr stree::get_frame_moi() const
{
    return get_frame(MOI);
}


/**
stree::get_frame_moi_or_ipf
---------------------------

Returns the frame specified by the "MOI" envvar or if that is
not defined by the "OPTICKS_INPUT_PHOTON_FRAME" envvar.
Note the envvar name is duplicated here, as do not want stree.h
to depend on SEventConfig.cc.
Suggests some of SEventConfig needs to be split off.

Principal caller of this method is SSim::afterLoadOrCreate
which lodges the resulting sfr into SEvt via SEvt::SetFr

**/


inline sfr stree::get_frame_moi_or_ipf() const
{
    const char* q_spec = MOI ? MOI : IPF ;
    return get_frame(q_spec);
}






/**
stree::get_frame
-----------------


Q: An instance may encompasses multiple lv (and multiple snode)
   so which nidx is collected together with the inst
   transforms into inst_nidx ? The outer one would be most useful.

A: By observation the outer instance node is collected into inst_nidx

TODO: AVOID DUPLICATION BETWEEN THIS AND CSGFoundry::getFrame

**/

inline sfr stree::get_frame(const char* q_spec_ ) const
{
    const char* q_spec = q_spec_ ? q_spec_ : "" ;
    char delim = ',' ;

    bool is_TOP = q_spec == nullptr || strcmp(q_spec, "-1") == 0 || strcmp(q_spec, "") == 0 ;
    bool is_EXTENT = sstr::StartsWith(q_spec, EXTENT_PFX) ;
    bool is_CE = sstr::StartsWith(q_spec, CE_PFX) ;
    bool is_TE = sstr::StartsWith(q_spec, TE_PFX) ;
    bool is_AXIS = sstr::StartsWith(q_spec,  AXIS_PFX) ;
    bool is_NIDX = sstr::StartsWith(q_spec,  NIDX_PFX) ;
    bool is_PRIM = sstr::StartsWith(q_spec,  PRIM_PFX) ;
    bool is_INST = sstr::StartsWith(q_spec,  INST_PFX) ;
    bool is_SID = sstr::StartsWith(q_spec,  SID_PFX) ;
    bool is_SIDX = sstr::StartsWith(q_spec,  SIDX_PFX) ;
    bool is_LVID_COPYNO = sstr::StartsWith(q_spec,  LVID_COPYNO_PFX) ;
    bool is_NPYFILE =  sstr::EndsWith(q_spec, ".npy");
    bool is_TRIPLET = sstr::StartsWithLetterAZaz(q_spec) || strstr(q_spec, ":") || strcmp(q_spec,"-1") == 0 ;
    bool is_COORDS = sstr::looks_like_list(q_spec, delim, 1, 4) ;
    bool is_TRANSFORM = sstr::looks_like_list(q_spec, delim, 16, 16) ;

    sfr f = {} ;
    f.set_name(q_spec);
    f.set_treedir(loaddir);

    int rc = 0 ;

    if( is_TOP )
    {
        f = get_frame_top() ;
    }
    else if( is_EXTENT )
    {
        f = get_frame_extent( q_spec + strlen(EXTENT_PFX) );
    }
    else if( is_CE )
    {
        f = get_frame_ce( q_spec + strlen(CE_PFX) );
    }
    else if( is_TE )
    {
        f = get_frame_te( q_spec + strlen(TE_PFX) );
    }
    else if( is_AXIS )
    {
        f = get_frame_axis( q_spec + strlen(AXIS_PFX) );
    }
    else if( is_NIDX )
    {
        f = get_frame_nidx( q_spec + strlen(NIDX_PFX) );
    }
    else if( is_PRIM )
    {
        f = get_frame_prim( q_spec + strlen(PRIM_PFX) );
    }
    else if( is_INST )
    {
        f = get_frame_inst( q_spec + strlen(INST_PFX) );
    }
    else if( is_SID )
    {
        f = get_frame_sid( q_spec + strlen(SID_PFX) );
    }
    else if( is_SIDX )
    {
        f = get_frame_sidx( q_spec + strlen(SIDX_PFX) );
    }
    else if( is_LVID_COPYNO )
    {
        f = get_frame_lvid_copyno( q_spec + strlen(LVID_COPYNO_PFX) );
    }
    else if( is_NPYFILE )
    {
        rc = get_frame_from_npyfile(f, q_spec);
    }
    else if( is_TRIPLET )
    {
        rc = get_frame_from_triplet(f, q_spec);
    }
    else if( is_COORDS )
    {
        rc = get_frame_from_coords(f, q_spec);
    }
    else if( is_TRANSFORM )
    {
        rc = get_frame_from_transform(f, q_spec);
    }
    else
    {
        rc = 1 ;
    }

    if(rc != 0) std::cerr
        << "stree::get_frame FAIL "
        << " q_spec_[" << ( q_spec_ ? q_spec_ : "-" ) << "]"
        << " q_spec[" << ( q_spec ? q_spec : "-" ) << "]"
        << " rc " << rc
        << "\n"
        ;

    return f ;
}

/**
stree::get_frame_top
---------------------

Contrast the simplicity of this with the contortions done in CSGFoundry::iasBB
**/

inline sfr stree::get_frame_top() const
{
    return get_frame_nidx(0);
}


inline sfr stree::get_frame_extent(const char* s_extent ) const
{
    return sfr::MakeFromExtent<float>( s_extent );
}

inline sfr stree::get_frame_ce(const char* s_ce ) const
{
    return sfr::MakeFromCE<float>( s_ce, ',' );
}
inline sfr stree::get_frame_ce(const float* _ce ) const
{
    return sfr::MakeFromCE<float>( _ce );
}

inline sfr stree::get_frame_te(const char* s_te ) const
{
    return sfr::MakeFromTranslateExtent<float>( s_te, ',' );
}
inline sfr stree::get_frame_te(const float* _te ) const
{
    return sfr::MakeFromTranslateExtent<float>( _te );
}



inline sfr stree::get_frame_axis(const char* s_axis ) const
{
    return sfr::MakeFromAxis<float>(s_axis, ',');
}

/**
stree::get_frame_prim
-----------------------

::

     MOI=PRIM:691 cxr_min.sh

**/

inline sfr stree::get_frame_prim(const char* s_prim ) const
{
    std::string name = PRIM_PFX ;
    name += s_prim ;
    int prim = sstr::AsInt(s_prim, -1);
    sfr fr = get_frame_prim( prim );
    fr.set_name(name.c_str());
    return fr ;
}
inline sfr stree::get_frame_nidx(const char* s_nidx ) const
{
    std::string name = NIDX_PFX ;
    name += s_nidx ;
    int nidx = sstr::AsInt(s_nidx, -1);
    sfr fr = get_frame_nidx( nidx );
    fr.set_name(name.c_str());
    return fr ;
}

inline sfr stree::get_frame_inst(const char* s_inst ) const
{
    std::string name = INST_PFX ;
    name += s_inst ;
    int ii = sstr::AsInt(s_inst, -1);
    sfr fr = get_frame_inst( ii );
    fr.set_name(name.c_str());
    return fr ;
}

inline sfr stree::get_frame_sid(const char* s_sid ) const
{
    std::string name = SID_PFX ;
    name += s_sid ;
    int sid = sstr::AsInt(s_sid, -1);
    sfr fr = get_frame_sid( sid );
    fr.set_name(name.c_str());
    return fr ;
}

inline sfr stree::get_frame_sidx(const char* s_sidx ) const
{
    std::string name = SIDX_PFX ;
    name += s_sidx ;
    int sidx = sstr::AsInt(s_sidx, -1);
    sfr fr = get_frame_sidx( sidx );
    fr.set_name(name.c_str());
    return fr ;
}

/**
stree::get_frame_lvid_copyno
-----------------------------

::

    MOI=LVID_COPYNO:66/3305 cxr_min.sh
    MOI=LVID_COPYNO:s_EMF_bar_box_810mm/3305 cxr_min.sh

**/


inline sfr stree::get_frame_lvid_copyno(const char* s_lvid_copyno ) const
{
    std::string name = LVID_COPYNO_PFX ;
    name += s_lvid_copyno ;

    std::vector<std::string> elem ;
    sstr::Split(s_lvid_copyno, '/', elem );

    const char* s_lvid  = elem.size() > 0 ? elem[0].c_str() : nullptr ;
    const char* s_copyno  = elem.size() > 1 ? elem[1].c_str() : nullptr ;
    const char* s_src = elem.size() > 2 ? elem[2].c_str() : nullptr ;

    int lvid = -1 ;
    if(s_lvid && sstr::StartsWithLetterAZaz(s_lvid))
    {
        const char* soname = s_lvid ;
        bool starting = false ; // require exact match
        lvid = find_lvid(soname, starting);
        if( lvid < 0 ) std::cerr
            << "stree::get_frame_lvid_copyno"
            << " find_lvid FAILED "
            << " soname[" << ( soname ? soname : "-" ) << "]"
            << " lvid " << lvid
            << "\n"
            ;
    }
    else
    {
        lvid = s_lvid ? std::atoi(s_lvid) : 0 ;
    }


    int copyno = s_copyno ? std::atoi(s_copyno) : 0 ;
    char src = s_src ? s_src[0] : 'N' ;
    assert( src == 'N' || src == 'R' || src == 'T' );

    sfr fr = get_frame_lvid_copyno( lvid, copyno, src );
    fr.set_name(name.c_str());
    return fr ;
}





/**
stree::get_frame_prim
----------------------

For instanced prim this will give the frame of the
first nidx node. To access the frame of a specific node of
the tree rather than just an example first node
use stree::get_frame_nidx

**/


inline sfr stree::get_frame_prim(int prim) const
{
    int nidx = get_nidx_for_prim(prim); // many nidx will havse same prim
    sfr fr = get_frame_nidx(nidx);
    fr.set_prim(prim);
    return fr ;
}
inline sfr stree::get_frame_nidx(int nidx) const
{
    assert( nidx > -1 );
    const snode& node = nds[nidx];
    BB bb ;
    get_prim_aabb( bb.data(), node, nullptr, nullptr );

    sfr f = {} ;
    f.m2w = m2w[nidx] ;
    f.w2m = w2m[nidx] ;
    s_bb::CenterExtent<double>( f.ce_data(), bb.data() );
    f.set_bb(bb.data());
    f.set_nidx(nidx);

    int prim = get_prim_for_nidx(nidx);
    f.set_prim(prim);

    return f ;
}


/**
stree::get_frame_inst
----------------------

THIS NEEDS TO MATCH : CSGTarget::getFrame(sframe& fr, int inst_idx )
CSGImport::importInst uses inst_f4 so can do it with better precision here

**/

inline sfr stree::get_frame_inst(int ii) const
{
    sfr f = {} ;

    std::ostream* out = nullptr ;
    VTR* t_stack = nullptr ;

    get_frame_inst(f, ii, out, t_stack );

    return f ;
}


inline sfr stree::get_frame_sid(int sid) const
{
    std::vector<snode> nodes ;
    find_nodes_with_sensor_id( nodes, sid );
    int num = nodes.size();
    int nidx = num > 0 ? nodes[0].index : -1 ;
    if( nidx == -1 )
    {
        std::cerr
           << "stree::get_frame_sid"
           << " sid " << sid
           << " num " << num
           << " nidx " << nidx
           << " FAILED TO FIND NODES FOR SID - FALLBACK TO nidx 0 "
           << "\n"
           ;
        nidx = 0 ;
    }
    sfr f = get_frame_nidx( nidx );
    return f ;
}


inline sfr stree::get_frame_sidx(int sidx) const
{
    std::vector<snode> nodes ;
    find_nodes_with_sensor_index( nodes, sidx );
    int num = nodes.size();
    int nidx = num > 0 ? nodes[0].index : -1 ;
    if( nidx == -1 )
    {
        std::cerr
           << "stree::get_frame_sidx"
           << " sidx " << sidx
           << " num " << num
           << " nidx " << nidx
           << " failed to find nodes for sidx - fallback to nidx 0 "
           << "\n"
           ;
        nidx = 0 ;
    }
    sfr f = get_frame_nidx( nidx );
    return f ;
}

inline sfr stree::get_frame_lvid_copyno(int q_lvid, int q_copyno, char q_src) const
{
    std::vector<int> nodes ;
    find_lvid_copyno_nodes( nodes, q_lvid, q_copyno, q_src );

    int num = nodes.size();
    int nidx = num > 0 ? nodes[0] : -1 ;

    if( nidx == -1 )
    {
        std::cerr
           << "stree::get_frame_lvid_copyno"
           << " q_lvid " << q_lvid
           << " q_copyno " << q_copyno
           << " q_src " << q_src
           << " num " << num
           << " nidx " << nidx
           << " failed to find nodes for lvid_copyno - fallback to nidx 0 "
           << "\n"
           ;
        nidx = 0 ;
    }
    sfr f = get_frame_nidx( nidx );
    return f ;
}







inline int stree::get_frame_from_npyfile(sfr& f, const char* q_spec ) const
{
    NP* a = NP::Load(q_spec);
    if(!a) return 1 ;
    if(a->uifc != 'f') return 2 ;
    if(!a->has_shape(4,4)) return 3 ;


    if(a->ebyte == 8)
    {
        const double* aa = a->values<double>();
        f.set_m2w(aa);

        double extent = a->get_meta<double>("extent", 1000.);
        f.set_extent(extent);
    }
    else if(a->ebyte == 4)
    {
        const float* aa = a->values<float>();
        f.set_m2w(aa);

        float extent = a->get_meta<float>("extent", 1000.f);
        f.set_extent(extent);
    }
    else
    {
        return 4;
    }


    std::cout << "stree::get_frame_from_npyfile\n" << f.desc() << "\n" ;

    return 0 ;
}




/**
stree::get_frame_from_triplet
-----------------------------

1. parse_spec from q_spec get (lvid, lvid_ordinal, repeat_ordinal)


repeat_ordinal:-1/-2/-3
   get_frame_global

repeat_ordinal:0,...
   get_frame_instanced


**/


inline int stree::get_frame_from_triplet(sfr& f, const char* q_spec ) const
{
    int lvid ;
    int lvid_ordinal ;
    int repeat_ordinal ;
    int parse_rc = parse_spec( lvid, lvid_ordinal, repeat_ordinal, q_spec );

    if(parse_rc != 0) std::cerr
        << "stree::get_frame"
        << " FATAL parse_spec failed "
        << " q_spec [" << ( q_spec ? q_spec : "-" ) << "]"
        << " parse_rc " << parse_rc
        << "\n"
        ;
    assert( parse_rc == 0 );


    [[maybe_unused]] int get_rc = 0 ;
    if( repeat_ordinal == -1 || repeat_ordinal == -2 || repeat_ordinal == -3 )
    {
        get_rc = get_frame_global(  f,  lvid, lvid_ordinal, repeat_ordinal );
    }
    else
    {
        get_rc = get_frame_instanced(f,  lvid, lvid_ordinal, repeat_ordinal );
    }

    if(get_rc != 0 ) std::cerr
        << "stree::get_frame FAIL q_spec[" << ( q_spec ? q_spec : "-" ) << "]\n"
        << " THIS CAN BE CAUSED BY NOT USING REPEAT_ORDINAL -1 (LAST OF TRIPLET) FOR GLOBAL GEOMETRY "
        << "\n"
        ;

    assert( get_rc == 0 );
    return get_rc ;
}




/**
stree::get_frame_from_coords
------------------------------

HMM: perhaps move into sfr.h

This enables manual targetting some position::

     MOI=3345.569,20623.73,21000,1000 ssst.sh

**/


inline int stree::get_frame_from_coords(sfr& f, const char* q_spec ) const
{
    char delim = ',' ;
    std::vector<double> elem ;
    sstr::split<double>( elem, q_spec, delim );
    int num_elem = elem.size();
    bool expect_elem = num_elem == 4 || num_elem == 3 || num_elem == 2 || num_elem == 1 ;
    std::cout
        << "stree::get_frame_from_coords"
        << " num_elem " << num_elem
        << " expect_elem " << ( expect_elem ? "YES" : "NO " )
        << " elem " << sstr::desc<double>(elem)
        << "\n"
        ;
    if(!expect_elem) return 1 ;

    std::array<double,4> ce = {} ;
    ce[0] = num_elem > 0 ? elem[0] : 0. ;
    ce[1] = num_elem > 1 ? elem[1] : 0. ;
    ce[2] = num_elem > 2 ? elem[2] : 0. ;
    ce[3] = num_elem > 3 ? elem[3] : 1000. ;

    f.set_ce(ce.data() );

    std::array<double,6> bb = {};
    bb[0] = ce[0] - ce[3] ;
    bb[1] = ce[1] - ce[3] ;
    bb[2] = ce[2] - ce[3] ;
    bb[3] = ce[0] + ce[3] ;
    bb[4] = ce[1] + ce[3] ;
    bb[5] = ce[2] + ce[3] ;
    f.set_bb( bb.data() );
    f.set_prim(-1);


    bool rtp_tangential = false ;
    bool extent_scale = false ;
    SCenterExtentFrame<double> cef(ce[0], ce[1], ce[2], ce[3], rtp_tangential, extent_scale ) ;
    f.m2w = cef.model2world ;
    f.w2m = cef.world2model ;

    return 0;
}


inline int stree::get_frame_from_transform(sfr& f, const char* q_spec ) const
{
    char delim = ',' ;
    std::vector<double> elem ;
    sstr::split<double>( elem, q_spec, delim );
    int num_elem = elem.size();
    bool expect_elem = num_elem == 16  ;
    std::cout
        << "stree::get_frame_from_transform"
        << " num_elem " << num_elem
        << " expect_elem " << ( expect_elem ? "YES" : "NO " )
        << " elem " << sstr::desc<double>(elem)
        << "\n"
        ;
    if(!expect_elem) return 1 ;

    f.set_m2w(elem.data() );

    return 0;
}




/**
stree::has_frame
------------------

The spec are of form::

    Hama:0:1000
    solidXJanchor:20:-1
    sSurftube_38V1_0:0:-1

Where the three fields provide the ints::

    (lvid, lvid_ordinal, repeat_ordinal)


From v0.3.7
   returns false when q_spec is invalid (formerly asserted),
   Invalid q_spec is usually because the lv name starting the q_spec
   is not present in the geometry

**/

inline bool stree::has_frame(const char* q_spec) const
{
    int lvid ;
    int lvid_ordinal ;
    int repeat_ordinal ;
    int parse_rc = parse_spec( lvid, lvid_ordinal, repeat_ordinal, q_spec );
    //assert( parse_rc == 0 );
    if(parse_rc != 0)
    {
        std::cerr
            << "stree::has_frame"
            << " FATAL parse_spec failed "
            << " q_spec [" << ( q_spec ? q_spec : "-" ) << "]"
            << " parse_rc " << parse_rc
            << "\n"
            ;
        return false ;
    }

    sfr f ;
    f.set_name(q_spec);

    int get_rc = 0 ;
    if( repeat_ordinal == -1 || repeat_ordinal == -2 || repeat_ordinal == -3)
    {
        get_rc = get_frame_global(  f,  lvid, lvid_ordinal, repeat_ordinal );
    }
    else
    {
        get_rc = get_frame_instanced(f,  lvid, lvid_ordinal, repeat_ordinal );
    }

    if(get_rc != 0 ) std::cerr
        << "stree::has_frame FAIL q_spec[" << ( q_spec ? q_spec : "-" ) << "]\n"
        << " THIS CAN BE CAUSED BY NOT USING REPEAT_ORDINAL -1 (LAST OF TRIPLET) FOR GLOBAL GEOMETRY "
        << "\n"
        ;

    return get_rc == 0 ;
}



/**
stree::get_frame_instanced
----------------------------

1. pick_lvid_ordinal_repeat_ordinal_inst_ gives ii from (lvid, lvid_ordinal, repeat_ordinal)

   * for non-instanced *ii* "instance-index" will be zero

2. get_inst, get_iinst : lookup the instance transforms using *ii*

   * for non-instanced will yield identity transforms

3.  use inst_nidx and nds to get the snode for the ii

   * for global that will be the outer world volume

4. get_prim_aabb : find bounding box of the snode by delving into
   the transformed CSG constituent nds for the node.lvid


**/

inline int stree::get_frame_instanced(sfr& f, int lvid, int lvid_ordinal, int repeat_ordinal, std::ostream* out, VTR* t_stack ) const
{
    int ii = pick_lvid_ordinal_repeat_ordinal_inst_( lvid, lvid_ordinal, repeat_ordinal );
    int nidx = inst_nidx[ii] ;
    const snode& nd = nds[nidx] ;

    //assert( nd.lvid == lvid );
    //    lvid will not in general match nd.lvid
    //    because there are multiple lv within the instance
    //    (would only work for the outer CSGPrim of the CSGSolid presumably)

    //assert( nd.repeat_ordinal == repeat_ordinal );
    //    not so for globals


    if(get_frame_dump) std::cout
        << "stree::get_frame_instanced"
        << "\n"
        << " lvid " << lvid
        << " soname[lvid] " << soname[lvid]
        << " soname[nd.lvid] " << soname[nd.lvid]
        << "\n"
        << " lvid_ordinal " << lvid_ordinal
        << " repeat_ordinal " << repeat_ordinal
        << " ii " << ii
        << " nidx " << nidx
        << "\n"
        << " nd.desc " << nd.desc()
        << "\n"
        ;
    return get_frame_inst(f, ii, out, t_stack );
}


inline int stree::get_frame_inst(sfr& f, int ii, std::ostream* out, VTR* t_stack) const
{
    const glm::tmat4x4<double>* m2w = get_inst(ii);
    const glm::tmat4x4<double>* w2m = get_iinst(ii);
    bool missing_transform = !m2w || !w2m ;

    if(missing_transform) std::cerr
        << "stree::get_frame_inst FAIL missing_transform "
        << " w2m " << ( w2m ? "YES" : "NO " )
        << " m2w " << ( m2w ? "YES" : "NO " )
        << " ii " << ii
        << "\n"
        ;

    assert( m2w );
    assert( w2m );

    int nidx = inst_nidx[ii] ;
    const snode& nd = nds[nidx] ;

    std::array<double,6> bb ;
    get_prim_aabb( bb.data(), nd, out, t_stack );

    s_bb::CenterExtent( f.ce_data(), bb.data() );

    f.m2w = *m2w ;
    f.w2m = *w2m ;

    f.set_bb(bb.data());
    f.set_inst(ii);
    f.set_nidx(nidx);


    int inst_idx = -1 ;
    int gas_idx = -1 ;
    int sensor_identifier = -1 ;
    int sensor_index = -1 ;

    [[maybe_unused]] int rc = get_inst_identity( inst_idx, gas_idx, sensor_identifier, sensor_index, ii );
    assert( rc == 0 );
    assert( inst_idx == ii );
    f.set_identity( inst_idx, gas_idx, sensor_identifier, sensor_index );
    // cf CSGTarget::getFrame

    return 0 ;
}




/**
stree::get_frame_remainder
--------------------------------

Note the similartity to MOI targetting,
at CSG level which is handled by::

    CSGTarget::getFrameComponents
    CSGTarget::getGlobalCenterExtent
    CSGImport::importSolidRemainder

The info is definitely here, just have different access
here at stree level.

* look inside rem snode for the specified (lvid, lvid_ordinal) ?

TODO: avoid the duplication in frame access impls

**/
inline int stree::get_frame_remainder(sfr& f, int lvid, int lvid_ordinal, int repeat_ordinal ) const
{
    return _get_frame_global( f, lvid, lvid_ordinal, repeat_ordinal, 'R' );
}
inline int stree::get_frame_triangulate(sfr& f, int lvid, int lvid_ordinal, int repeat_ordinal ) const
{
    return _get_frame_global( f, lvid, lvid_ordinal, repeat_ordinal, 'T' );
}
inline int stree::get_frame_global(sfr& f, int lvid, int lvid_ordinal, int repeat_ordinal ) const
{
    return _get_frame_global( f, lvid, lvid_ordinal, repeat_ordinal, '?' );
}


/**
stree::_get_frame_global
--------------------------

This is called for special cased -ve repeat_ordinal, which
is only appropriate for global non-instanced volumes.

1. find the snode using (lvid, lvid_ordinal, ridx_type['R','T','?'])
2. compute bounding box and hence center_extent for the snode
3. form frame transforms m2w/w2m using SCenterExtentFrame or not
   depending on repeat_ordinal -1/-2/-3

Global repeat_ordinal special case convention
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

repeat_ordinal:-1
   sets CE only, does not set m2w w2m into the frame
   [WHAT USE IS THIS ?]

repeat_ordinal:-2
   sets CE, m2w, w2m into the frame using SCenterExtentFrame with rtp_tangential:false

repeat_ordinal:-3
   sets CE, m2w, w2m into the frame using SCenterExtentFrame with rtp_tangential:true


27 May 2025 behaviour change for repeat_ordinal:-1
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

WIP: test this

Formerly the stree::_get_frame_global repeat_ordinal:-1 gave frames
with transforms that CSGTarget::getFrameComponents
would need repeat_ordinal:-2 for.

The stree::_get_frame_global implementation is
now aligned with CSGTarget::getFrameComponents
to avoid the need to keep swapping MOI -1/-2 arising from
a former difference in the convention used.

**/

inline int stree::_get_frame_global(sfr& f, int lvid, int lvid_ordinal, int repeat_ordinal, char ridx_type ) const
{
    assert( repeat_ordinal == -1 || repeat_ordinal == -2 || repeat_ordinal == -3 );
    const snode* _node = pick_lvid_ordinal_node( lvid, lvid_ordinal, ridx_type );
    if(_node == nullptr) return 1 ;

    const snode& node = *_node ;

    std::array<double,4> ce = {} ;
    std::array<double,6> bb = {} ;


    int LVID = ssys::getenvint(stree__get_frame_global_LVID,-1);

    VBB* contrib_bb = nullptr ;
    VTR* contrib_tr = nullptr ;
    if( node.lvid == LVID )
    {
        contrib_bb = new VBB ;
        contrib_tr = new VTR ;
    }

    int rc = get_node_ce_bb( ce, bb, node, contrib_bb, contrib_tr );
    f.set_ce(ce.data() );
    f.set_bb(bb.data() );

    f.set_nidx( node.index );

    int prim = get_prim_for_nidx( node.index );
    f.set_prim( prim );

    f.set_lvid(lvid);
    f.set_lvid_ordinal(lvid_ordinal);


    if(contrib_bb)
    {
        NP* a = NP::Make<double>( contrib_bb->size(), 6 );
        double* aa = a->values<double>();
        for(size_t i=0 ; i < contrib_bb->size() ; i++)
        {
            const BB& cbb = (*contrib_bb)[i] ;
            for(size_t j=0 ; j < 6 ; j++) aa[i*6+j] = cbb[j] ;
        }
        std::stringstream ss ;
        ss << stree__get_frame_global_LVID << "_" << LVID << "_contrib_bb.npy" ;
        std::string name = ss.str();
        std::cout << "stree::_get_frame_global saving [" << name << "]\n" ;
        a->save( name.c_str() );
    }

    if(contrib_tr)
    {
        NP* a = NP::Make<double>( contrib_tr->size(), 4, 4 );
        double* aa = a->values<double>();
        for(size_t i=0 ; i < contrib_tr->size() ; i++)
        {
            const TR& ctr = (*contrib_tr)[i] ;
            for(size_t j=0 ; j < 16 ; j++) aa[i*16+j] = glm::value_ptr(ctr)[j] ; ;
        }
        std::stringstream ss ;
        ss << stree__get_frame_global_LVID << "_" << LVID << "_contrib_tr.npy" ;
        std::string name = ss.str();
        std::cout << "stree::_get_frame_global saving [" << name << "]\n" ;
        a->save( name.c_str() );
    }




    if( repeat_ordinal == -2 || repeat_ordinal == -3 )
    {
        bool rtp_tangential = repeat_ordinal == -3 ? true : false ;
        bool extent_scale = false ;
        SCenterExtentFrame<double> cef(ce[0], ce[1], ce[2], ce[3], rtp_tangential, extent_scale ) ;
        f.m2w = cef.model2world ;
        f.w2m = cef.world2model ;
    }

    if(get_frame_dump) std::cout
        << "stree::get_frame_remainder"
        << "\n"
        << " lvid " << lvid
        << " soname[lvid] " << soname[lvid]
        << " soname[node.lvid] " << ( soname[node.lvid] )
        << "\n"
        << " lvid_ordinal " << lvid_ordinal
        << " repeat_ordinal " << repeat_ordinal
        << "\n"
        << " node.desc " << ( node.desc())
        << "\n"
        << " bb \n"
        << s_bb::Desc( bb.data() )
        << "\n"
        ;

    return rc ;
}


/**
stree::get_node_ce_bb
------------------------

1. get bbox for the snode with stree::get_node_bb
2. derive CenterExtent ce from the bbox bb

**/


inline int stree::get_node_ce_bb(    std::array<double,4>& ce , std::array<double,6>& bb,  const snode& node, VBB* contrib_bb, VTR* contrib_tr ) const
{
    int rc = get_node_bb(bb, node, contrib_bb, contrib_tr );
    s_bb::CenterExtent( ce.data(), bb.data() );
    return rc ;
}

/**
stree::get_node_bb
-------------------

1. get bds binary tree nodes
2. get lns list nodes
3. iterate over binary tree nodes

4. A: when a listnode is encountered collect the immediate child nodes into subs
4. B: when a non-listnode leaf is encountered obtain n_bb bounding box and include that into bb

5. iterate over the subs, which are required to all be leaf nodes, getting their n_bb and including it into bb


**/

inline int stree::get_node_bb(  std::array<double,6>& bb , const snode& node, VBB* contrib_bb, VTR* contrib_tr ) const
{
    int lvid = node.lvid ;
    int LVID = ssys::getenvint(stree__get_node_bb_LVID,-1);
    int CONSTITUENT = ssys::getenvint(stree__get_node_bb_CONSTITUENT,-1);


    // 1. get bds binary tree nodes

    std::vector<const sn*> bds ;         // binary tree nodes
    sn::GetLVNodesComplete(bds, lvid);   // many nullptr in unbalanced deep complete binary trees
    int bn = bds.size();                 // number of binary tree nodes


   // 2. get lns list nodes

    std::vector<const sn*> lns ;
    sn::GetLVListnodes( lns, lvid );
    //int num_sub_total = sn::GetChildTotal( lns );

    [[maybe_unused]] int ln = lns.size();
    assert( ln == 0 || ln == 1 ); // simplify initial impl  : see CSGImport::importPrim

    std::ostream* out = contrib_bb ? new std::stringstream : nullptr ;
    if(out) *out << "stree::get_node_bb bn " << bn << "\n" ;


    // 3. iterate over binary tree nodes
    std::vector<const sn*> subs ;

    for(int i=0 ; i < bn ; i++)
    {
        if(out) *out << "stree::get_node_bb.bn_loop.HEAD i[" << i << "/" << bn << "]\n" ;
        const sn* n = bds[i];
        int  typecode = n ? n->typecode : CSG_ZERO ;

        if(n && n->is_listnode())
        {
            // 4. A: when a listnode is encountered collect the immediate child nodes into subs
            int num_sub = n->child.size() ;
            for(int j=0 ; j < num_sub ; j++)
            {
                const sn* c = n->child[j];
                subs.push_back(c);
            }
        }
        else
        {
            // 4. B: when a non-listnode leaf  is encountered obtain n_bb bounding box and include that into bb
            bool leaf = CSG::IsLeaf(typecode) ;

            if(0) std::cout
                << "stree::get_node_bb"
                << " i " << std::setw(2) << i
                << " typecode " << typecode
                << " leaf " << ( leaf ? "Y" : "N" )
                << "\n"
                ;

            if(!leaf) continue ;

            std::array<double,6> n_bb0 = {} ;
            n->copyBB_data(n_bb0.data()) ; // without transform

            std::array<double,6> n_bb = {} ;
            double* n_aabb = leaf ? n_bb.data() : nullptr ;

            if(out) *out << "stree::get_node_bb.bn_loop.GET_COMBINED_TRAN_AND_AABB i[" << i << "]\n" ;

            const Tran<double>* tv = leaf ? get_combined_tran_and_aabb( n_aabb, node, n, out, nullptr ) : nullptr ;
            bool is_degenerate = s_bb::Degenerate<double>( n_aabb );

            if(is_degenerate) std::cerr
                << "stree::get_node_bb.tree"
                << " i " << std::setw(2) << i
                << " SKIP DEGENERATE bb "
                << " typecode " << typecode
                << " "
                << s_bb::Desc(n_aabb)
                << "\n"
                ;

            if(tv && leaf && n_aabb && !is_degenerate && !n->is_complement_primitive())
            {
                if(contrib_bb) contrib_bb->push_back(n_bb0);
                if(contrib_bb) contrib_bb->push_back(n_bb);
                if(contrib_tr) contrib_tr->push_back(tv->t);
                if(out) *out << "stree::get_node_bb.bn_loop.IncludeAABB i[" << i << "]\n" ;
                s_bb::IncludeAABB( bb.data(), n_aabb, out );
            }

        }
        if(out) *out << "stree::get_node_bb.bn_loop.TAIL i[" << i << "/" << bn << "]\n" ;
    }


    // NOT FULLY TESTED : but it succeeds to do nothing with subtracted multiunion of holes (that becomes listnode)

    // 5. iterate over the subs, which are required to all be leaf nodes, getting their n_bb and including it into bb

    int num_sub_total = subs.size();
    for( int i=0 ; i < num_sub_total ; i++ )
    {
        if(out) *out << "stree::get_node_bb.sub_loop.HEAD i[" << i << "/" << num_sub_total <<  "]\n" ;
        const sn* n = subs[i];
        bool leaf = CSG::IsLeaf(n->typecode) ;
        assert(leaf);
        if(!leaf) continue ;

        std::array<double,6> n_bb0 = {} ;
        n->copyBB_data(n_bb0.data()) ; // without transform

        std::array<double,6> n_bb ;
        double* n_aabb = n_bb.data() ;


        if(out) *out << "stree::get_node_bb.sub_loop.GET_COMBINED_TRAN_AND_AABB i[" << i << "]\n" ;

        VTR* isub_t_stack = lvid == LVID && ( CONSTITUENT == -1 || CONSTITUENT == i ) ? new VTR : nullptr ;

        const Tran<double>* tv = get_combined_tran_and_aabb( n_aabb, node, n, out, isub_t_stack  ) ;
        bool is_degenerate = s_bb::Degenerate<double>( n_aabb );

        if(is_degenerate) std::cerr
            << "stree::get_node_bb.subs"
            << " i " << std::setw(2) << i
            << " SKIP DEGENERATE bb "
            << " typecode " << n->typecode
            << " "
            << s_bb::Desc(n_aabb)
            << "\n"
            ;

        if(tv && leaf && n_aabb && !is_degenerate && !n->is_complement_primitive())
        {
            if(contrib_bb) contrib_bb->push_back(n_bb0);
            if(contrib_bb) contrib_bb->push_back(n_bb);
            if(contrib_tr) contrib_tr->push_back(tv->t);

            if(out) *out << "stree::get_node_bb.sub_loop.i[" << i << "].n_bb0 " << s_bb::Desc(n_bb0.data()) << "\n" ;
            if(out) *out << "stree::get_node_bb.sub_loop.i[" << i << "].n_bb  " << s_bb::Desc(n_bb.data())  << "\n" ;
            s_bb::IncludeAABB( bb.data(), n_aabb, out );
        }
        // HMM does the complement message get thru to listnode subs ?
        if(out) *out << "stree::get_node_bb.sub_loop.TAIL i[" << i << "/" << num_sub_total <<  "]\n" ;

        if(isub_t_stack)
        {
            NP* a = NP::Make<double>( isub_t_stack->size(), 4, 4 );
            double* aa = a->values<double>();
            for(size_t i=0 ; i < isub_t_stack->size() ; i++)
            {
                const TR& ctr = (*isub_t_stack)[i] ;
                for(size_t j=0 ; j < 16 ; j++) aa[i*16+j] = glm::value_ptr(ctr)[j] ; ;
            }
            std::stringstream ss ;
            ss << stree__get_node_bb_LVID << "_" << lvid << "_" << i << "_isub_t_stack.npy" ;
            std::string name = ss.str();
            std::cout << "stree::_get_frame_global saving [" << name << "]\n" ;
            a->save( name.c_str() );
            delete isub_t_stack ;
        }

    }

    if(out)
    {
        std::stringstream* ss = dynamic_cast<std::stringstream*>(out) ;
        std::string msg = ss ? ss->str() : "-" ;
        std::cout
            << "stree::get_node_bb out\n[\n"
            << msg
            << "\n]\n"
            ;
    }


    return 0 ;
}



template<typename T>
inline void stree::find_nodes_containing_point(std::vector<snode>& nodes, const T* xyz ) const
{
    T x = xyz[0] ;
    T y = xyz[1] ;
    T z = xyz[2] ;

    int num_nd = nds.size();
    BB bb ;
    for(int i=0 ; i < num_nd ; i++)
    {
        int nidx = i ;
        const snode& node = nds[nidx];
        get_prim_aabb( bb.data(), node, nullptr, nullptr );
        bool in_bb = x >= bb[0] && x <= bb[3]  && y >= bb[1] && y <= bb[4] && z >= bb[2] && z <= bb[5] ;
        if( in_bb ) nodes.push_back(node);
    }
}


template<typename T>
inline void stree::find_nodes_with_center_within_bb(std::vector<snode>& nodes, const T* qbb ) const
{
    int num_nd = nds.size();
    std::array<double,4> ce = {} ;
    std::array<double,6> bb = {} ;

    for(int i=0 ; i < num_nd ; i++)
    {
        int nidx = i ;
        const snode& node = nds[nidx];
        get_node_ce_bb( ce , bb, node, nullptr, nullptr );

        bool in_bb = ce[0] >= qbb[0] && ce[0] <= qbb[3] &&
                     ce[1] >= qbb[1] && ce[1] <= qbb[4] &&
                     ce[2] >= qbb[2] && ce[2] <= qbb[5] ;

        if(in_bb) nodes.push_back(node);
    }
}



template<typename T>
inline void stree::find_nodes_with_center_within_ce(std::vector<snode>& nodes, const T* ce ) const
{
     std::array<T,6> bb ;
     bb[0] = ce[0] - ce[3] ;
     bb[1] = ce[1] - ce[3] ;
     bb[2] = ce[2] - ce[3] ;
     bb[3] = ce[0] + ce[3] ;
     bb[4] = ce[1] + ce[3] ;
     bb[5] = ce[2] + ce[3] ;

     find_nodes_with_center_within_bb<T>( nodes, bb.data() );
}

template<typename T>
inline std::string stree::desc_nodes_with_center_within_ce( const T* qce ) const
{
    std::vector<snode> nodes ;
    find_nodes_with_center_within_ce<T>( nodes, qce );
    int num_nodes = nodes.size();

    std::stringstream ss ;
    ss << "[stree::desc_nodes_with_center_within_ce\n"
       << " qce ["
       << std::setw(10) << std::fixed << std::setprecision(3) << qce[0]
       << std::setw(10) << std::fixed << std::setprecision(3) << qce[1]
       << std::setw(10) << std::fixed << std::setprecision(3) << qce[2]
       << std::setw(10) << std::fixed << std::setprecision(3) << qce[3]
       << "]\n"
       << " num_nodes " << num_nodes
       << "\n"
       ;

    for(int i=0 ; i < num_nodes ; i++)
    {
        const snode& nd = nodes[i];
        ss << nd.desc() << "\n" ;
    }

    std::string str = ss.str() ;
    return str ;
}




/**
stree::get_sub_sonames
-----------------------

// TODO: should this be using sfactor ?

**/
inline void stree::get_sub_sonames( std::vector<std::string>& sonames ) const
{
    std::vector<std::string> subs ;
    subs_freq->get_keys(subs, FREQ_CUT );
    for(unsigned i=0 ; i < subs.size() ; i++)
    {
        const char* sub = subs[i].c_str();
        const char* soname_ = get_sub_soname(sub);
        sonames.push_back(soname_);
    }
}


inline const char* stree::get_sub_soname(const char* sub) const
{
    int first_nidx = get_first(sub);
    return first_nidx == -1 ? nullptr : get_soname(first_nidx ) ;
}


/**
stree::Name
------------

HMM: tail stripping now done at collection with sstr::StripTail_Unique

**/
inline std::string stree::Name( const std::string& name, bool strip_tail ) // static
{
    return strip_tail ? sstr::StripTail(name, "0x") : name ;
}
inline std::string stree::get_lvid_soname(int lvid, bool strip) const
{
    if(lvid < 0 || lvid >= int(soname.size())) return "bad_lvid" ;
    return Name(soname[lvid], strip) ;
}

inline const std::string& stree::get_lvid_soname_(int lvid) const
{
    assert( lvid >= 0 && lvid < int(soname.size()) ) ;
    return soname[lvid] ;
}


/**
stree::get_meshname
---------------------

Same names everywhere::

     (ok) A[blyth@localhost CSGFoundry]$ diff meshname.txt SSim/stree/soname_names.txt
     (ok) A[blyth@localhost CSGFoundry]$ diff meshname.txt SSim/scene/soname_names.txt

**/

inline void stree::get_meshname( std::vector<std::string>& names) const
{
    bool strip_tail = true ;    // suspect does nothing, as already done when this called
    assert( names.size() == 0 );
    for(unsigned i=0 ; i < soname.size() ; i++) names.push_back( Name(soname[i],strip_tail) );
}

inline void stree::get_mmlabel( std::vector<std::string>& names) const
{
    assert( names.size() == 0 );
    int num_ridx = get_num_ridx();

    if(level > 1) std::cout
        << "stree::get_mmlabel"
        << " level " << level
        << " num_ridx " << num_ridx
        << "\n"
        ;

    for(int ridx=0 ; ridx < num_ridx ; ridx++)
    {
        int num_prim = get_ridx_subtree(ridx) ;
        int olvid    = get_ridx_olvid(ridx) ;

        assert( olvid < int(soname.size()) );
        std::string name = get_lvid_soname(olvid, true);

        std::stringstream ss ;
        ss << num_prim << ":" << name ;
        std::string mmlabel = ss.str();

        if(level > 1) std::cout
            << "stree::get_mmlabel"
            << " level " << level
            << " ridx " << ridx
            << " mmlabel " << mmlabel
            << "\n"
            ;

        names.push_back(mmlabel);
    }
}


inline int stree::get_num_nodes() const
{
    return nds.size() ;
}

inline const char* stree::get_soname(int nidx) const
{
    return nidx > -1 ? soname[nds[nidx].lvid].c_str() : "?" ;
}
inline const char* stree::get_sub(int nidx) const
{
    return nidx > -1 ? subs[nidx].c_str() : nullptr ;
}
inline int stree::get_depth(int nidx) const
{
    return nidx > -1 ? nds[nidx].depth : -1 ;
}
inline int stree::get_parent(int nidx) const
{
    return nidx > -1 ? nds[nidx].parent : -1 ;
}
inline int stree::get_lvid(int nidx) const
{
    return nidx > -1 ? nds[nidx].lvid : -1 ;
}
inline int stree::get_copyno(int nidx) const
{
    return nidx > -1 ? nds[nidx].copyno : -1 ;
}

/**
stree::get_top
---------------

Returns root node, the first "World" node which has no parent node.

**/

inline const snode* stree::get_top() const
{
    return get_node(0);
}
inline const snode* stree::get_node(int nidx) const
{
    int num_nd = nds.size();
    return nidx > -1 && nidx < num_nd ? &nds[nidx] : nullptr ;
}
inline const snode* stree::get_parent_node(int nidx) const
{
    const snode* n0 = &nds[nidx] ;
    const snode* nd = n0->parent > -1 ? &nds[n0->parent] : nullptr ;
    return nd ;
}

/**
stree::is_outer_node
----------------------

Used by::

   stree::get_ancestors
   stree::get_node_product

An outer node is either the root node which has no parent
or some other node with a parent from a different repeat_index.
Typically the different repeat_index with be the global zero.

The outer nodes correspond to base nodes of the instances,
and similarly the root node is the base node of the remainder nodes.

**/

inline bool stree::is_outer_node(int nidx) const
{
    const snode* n = get_node(nidx);
    assert(n);
    const snode* p = get_parent_node(nidx);

    return p == nullptr ?
                           true
                        :
                           p->repeat_index != n->repeat_index
                        ;

}



/**
stree::get_ancestors
---------------------

This should work even during node collection immediately
after the parent link has been set and the snode pushed back.

local:false
    Collects parent, then parent-of-parent and so on
    until reaching root (nidx:0) which has no parent.
    Then reverses the list to put into root first order.

    At first glance you might think this would miss root, but that
    is not the case as it collects parents and the node prior
    to the parent results in collecting root nidx:0.

local:true
    Gets ancestors of *nidx* that have the same repeat_index as the *nidx* node.
    For *nidx* within the remainder nodes this is expected to start from root, nidx 0.
    For *nidx* within instanced nodes this will only include ancestor
    nodes within that same instance. Note also that the outer node of
    the instance is BY DESIGN : NOT INCLUDED.

**/

inline void stree::get_ancestors(
    std::vector<int>& ancestors,
    int nidx,
    bool local,
    std::ostream* out ) const
{
    const snode* nd0 = &nds[nidx] ;
    const snode* nd = nd0->parent > -1 ? &nds[nd0->parent] : nullptr ;

    while(nd)
    {
        if(local == false)
        {
            ancestors.push_back(nd->index);
        }
        else if( !is_outer_node(nd->index) && nd->repeat_index == nd0->repeat_index )
        {
            ancestors.push_back(nd->index);
        }

        nd = nd->parent > -1 ? &nds[nd->parent] : nullptr ;
    }
    std::reverse( ancestors.begin(), ancestors.end() );

    if(out)
    {
        int num_ancestors = ancestors.size() ;
        *out
            << "stree::get_ancestors"
            << " nidx " << nidx
            << " local " << local
            << " nd0.repeat_index " << ( nd0 ? nd0->repeat_index : -10 )
            << " nd.repeat_index "  << ( nd  ? nd->repeat_index  : -10 )
            ;

        *out
            << " num_ancestors " << num_ancestors
            << " ["
            ;
        for(int i=0 ; i < num_ancestors ; i++) *out << ancestors[i] << " " ;
        *out << "]" << std::endl ;

        bool show_sub = true ;
        for(int i=0 ; i < num_ancestors ; i++) *out << desc_node(ancestors[i], show_sub) << std::endl ;
        *out << desc_node(nidx, show_sub) << " " << std::endl ;
    }


}


inline std::string stree::desc_ancestors(int nidx, bool local) const
{
    std::stringstream ss ;
    std::vector<int> ancestors ;
    get_ancestors(ancestors, nidx, local, &ss );

    ss << "stree::desc_ancestors" << std::endl ;
    std::string str = ss.str();
    ss << str ;
    std::string s = ss.str();
    return s ;
}


/**
stree::get_node_transform
---------------------------

Returns local (relative to parent) transforms for the nidx snode

**/

inline void stree::get_node_transform( glm::tmat4x4<double>& m2w_, glm::tmat4x4<double>& w2m_, int nidx ) const
{
    assert( w2m.size() == m2w.size() );
    assert( nidx > -1 && nidx < int(m2w.size()));

    m2w_ = m2w[nidx];
    w2m_ = w2m[nidx];
}

/**
stree::get_node_product
-------------------------

local:true
   note that the get_ancestors does not include the outer node index,
   where the outer node is the one that has parent of different repeat_idx,
   or root with no parent.

   The reason to skip the outer node is because the transform for that node
   will differ for all instances whereas with local:true are operating
   within the frame of the instance such that the transform product will
   be the same for all instances.  Indeed that skipped transform
   will become part of the instance transforms.


Q: What transforms are provided when called from the nidx of outer instanced nodes ?
A: In that case num_nodes=0 so identity transforms are returned.

**/

inline void stree::get_node_product(
                      glm::tmat4x4<double>& m2w_,
                      glm::tmat4x4<double>& w2m_,
                      int nidx,
                      bool local,
                      bool reverse,
                      std::ostream* out,
                      VTR* t_stack ) const
{

    if(out) *out << "stree::get_node_product.HEAD nidx " << nidx << " local " << local << " reverse " << reverse << "\n" ;

    std::vector<int> nodes ;
    get_ancestors(nodes, nidx, local, out);  // root-first-order (from collecting parent links then reversing the vector)

    bool is_local_outer = local && is_outer_node(nidx) ;
    if(is_local_outer == false ) nodes.push_back(nidx);
    // dont include the local_outer node, here either


    int num_nodes = nodes.size();

    if(out)
    {
        *out << "stree::get_node_product"
             << " nidx " << nidx
             << " local " << local
             << " reverse " << reverse
             << " is_local_outer " << is_local_outer
             << " num_nodes " << num_nodes
             << " ["
             ;
        for(int i=0 ; i < num_nodes ; i++ ) *out << " " << nodes[i] ;
        *out << "]" << std::endl ;
    }


    glm::tmat4x4<double> tp(1.);
    glm::tmat4x4<double> vp(1.);

    for(int i=0 ; i < num_nodes ; i++ )
    {
        int j = num_nodes - 1 - i ;
        int ii = nodes[reverse ? j : i] ;
        int jj = nodes[reverse ? i : j] ;

        if(out)
        {
            const char* s_ii = get_soname(ii) ;
            const char* s_jj = get_soname(jj) ;

            *out
               << std::endl
               << " i " << i
               << " j " << j
               << " ii " << ii
               << " jj " << jj
               << " s_ii " << s_ii
               << " s_jj " << s_jj
               << std::endl
               ;
        }

        glm::tmat4x4<double> it(1.);
        glm::tmat4x4<double> iv(1.);
        get_node_transform( it, iv, ii );   // m2w and w2m for nidx:ii
        if(out) *out << stra<double>::Desc(it, iv, "it", "iv" );
        if(t_stack) t_stack->push_back(it);

        glm::tmat4x4<double> jt(1.);
        glm::tmat4x4<double> jv(1.);
        get_node_transform( jt, jv, jj );  // m2w and w2m for nidx:jj
        if(out) *out << stra<double>::Desc(jt, jv, "jt", "jv" );

        tp *= it ;
        vp *= jv ; // inverse-transform product in opposite order

        //if(out) *out << stra<double>::Desc(tp, vp, "tp", "vp" );   // product not always identity
    }

    if(out) *out
         << "stree::get_node_product tp:product.it, vp:product.jv in opposite order\n"
         << stra<double>::Desc(tp, vp, "tp", "vp" )
         ;

    memcpy( glm::value_ptr(m2w_), glm::value_ptr(tp), sizeof(glm::tmat4x4<double>) );
    memcpy( glm::value_ptr(w2m_), glm::value_ptr(vp), sizeof(glm::tmat4x4<double>) );

    if(out) *out << "stree::get_node_product.TAIL nidx " << nidx << " local " << local << " reverse " << reverse << "\n" ;
}


inline std::string stree::desc_node_product( glm::tmat4x4<double>& m2w_, glm::tmat4x4<double>& w2m_, int nidx, bool local, bool reverse ) const
{
    VTR* t_stack = nullptr ;
    std::stringstream ss ;
    ss << "stree::desc_node_product" ;
    get_node_product( m2w_, w2m_, nidx, local, reverse, &ss, t_stack );
    std::string s = ss.str();
    return s ;
}

/**
stree::get_combined_transform : combining structural and CSG transforms
------------------------------------------------------------------------

NB::

     local = node.repeat_index > 0

**The local argument to get_node_product drastically changes the
character of the returned transforms for the global ridx:0 and
the "local" ridx>0 instances by changing which transforms
are included in the product**

* combines structural (volume level) and CSG (solid level) transforms
* canonical usage from CSGImport::importNode

The CSG constituent *snd/sn* lvid is required to directly match that of
the structural *snode*, not just by containment but directly.


modelFrame
   typically close to origin coordinates

worldFrame
   typically far from origin coordinates

m2w
   modelFrame to worldFrame
w2m
   worldFrame to modelFrame

get_m2w_product
    product of m2w transforms from root then down volume tree to the structural snode *index*

get_w2m_product
    product of w2m transforms from snode *index* then up the structural tree


GParts::applyPlacementTransform does::

    1243     for(unsigned i=0 ; i < ni ; i++)
    1244     {
    1245         nmat4triple* tvq = m_tran_buffer->getMat4TriplePtr(i) ;
    1247         bool match = true ;
    1248         const nmat4triple* ntvq = nmat4triple::make_transformed( tvq, placement, reversed, "GParts::applyPlacementTransform", match );
    1251         if(!match) mismatch.push_back(i);
    1253         m_tran_buffer->setMat4Triple( ntvq, i );



sysrap/tests/stree_create_test.cc
   sets up a geometry with structural translations+rotations
   and csg translations+rotations+scales to test the get_transform product ordering


local:true for instances node.repeat_index > 0
    get_node_product with local:true gives structural transform
    product within the instance, excluding the outer node transform.
    That transform product will often be identity.


**/

inline void stree::get_combined_transform(
    glm::tmat4x4<double>& t,
    glm::tmat4x4<double>& v,
    const snode& node,
    const sn* nd,
    std::ostream* out,
    VTR* t_stack ) const
{
    bool local = node.repeat_index > 0 ;   // for instanced nodes restrict to same repeat_index excluding outer
    if(out) *out << "stree::get_combined_transform.HEAD local " << local << "\n" ;

    glm::tmat4x4<double> tt(1.) ;
    glm::tmat4x4<double> vv(1.) ;
    get_node_product( tt, vv, node.index, local, false, out, t_stack ); // reverse:false
    if(out) *out << "stree::get_combined_transform.nd (tt,vv)\n" << stra<double>::Desc( tt, vv, "(tt)", "(vv)" ) << "\n\n" ;


    glm::tmat4x4<double> tc(1.) ;
    glm::tmat4x4<double> vc(1.) ;

    if(nd)
    {
        assert( node.lvid == nd->lvid );
        sn::NodeTransformProduct(nd->idx(), tc, vc, false, out, t_stack );  // reverse:false
        if(out) *out << "stree::get_combined_transform.nd (tc,vc)\n" << stra<double>::Desc( tc, vc, "(tc)", "(vc)" ) << "\n\n" ;
    }

    // combine structural (volume level) and CSG (solid level) transforms
    t = tt * tc ;
    v = vc * vv ;

    if(out) *out << "stree::get_combined_transform.product (t,v)\n" << stra<double>::Desc( t, v, "(tt*tc)", "(vc*vv)" ) << "\n\n" ;
    if(out) *out << "stree::get_combined_transform.TAIL local " << local << "\n" ;
}

inline std::string stree::desc_combined_transform(
    glm::tmat4x4<double>& t,
    glm::tmat4x4<double>& v,
    const snode& node,
    const sn* nd ) const
{
    VTR* t_stack = nullptr ;
    std::stringstream ss ;
    ss << "stree::desc_combined_transform" << std::endl;
    get_combined_transform(t, v, node, nd, &ss, t_stack );
    std::string str = ss.str();
    return str ;
}

/**
stree::get_combined_tran_and_aabb
--------------------------------------

Critical usage of this from CSGImport::importNode

0. early exits returning nullptr for non leaf nodes
1. gets combined structural(snode.h) and CSG tree(sn.h) transform
2. collects that combined transform and its inverse (t,v) into Tran instance
3. copies leaf frame bbox values from the CSG nd into callers aabb array
4. transforms the bbox of the callers aabb array using the combined structural node
   + tree node transform


Note that sn::uncoincide needs CSG tree frame AABB but whereas this needs leaf
frame AABB. These two demands are met by changing the AABB frame
within sn::postconvert

**/

inline const Tran<double>* stree::get_combined_tran_and_aabb(
    double* aabb,
    const snode& node,
    const sn* nd,
    std::ostream* out,
    VTR* t_stack
    ) const
{
    assert( nd );
    if(!CSG::IsLeaf(nd->typecode)) return nullptr ;


    glm::tmat4x4<double> t(1.) ;
    glm::tmat4x4<double> v(1.) ;
    get_combined_transform(t, v, node, nd, out, t_stack );

    // NB ridx:0 full stack of transforms from root down to CSG constituent nodes
    //    ridx>0 only within the instance and within constituent CSG tree

    const Tran<double>* tv = new Tran<double>(t, v);

    nd->copyBB_data( aabb );
    stra<double>::Transform_AABB_Inplace(aabb, t);

    return tv ;
}


/**
stree::get_transformed_aabb
----------------------------

snode.repeat_index:0
    full stack of transforms from root down into CSG constituent sn nodes
snode.repeat_index>0
    only within the instance and down into constituent sn nodes

**/

inline void stree::get_transformed_aabb(
    double* aabb,
    const snode& node,
    const sn* nd,
    std::ostream* out,
    VTR* t_stack
    ) const
{
    assert( nd );
    if(!CSG::IsLeaf(nd->typecode)) return ;

    glm::tmat4x4<double> t(1.) ;
    glm::tmat4x4<double> v(1.) ;
    get_combined_transform(t, v, node, nd, out, t_stack );

    nd->copyBB_data( aabb );
    stra<double>::Transform_AABB_Inplace(aabb, t);
}


/**
stree::get_prim_aabb
---------------------

Follow pattern of::

    CSGImport::importPrim_
    CSGImport::importNode

1. gets CSG constituent nds for the node.lvid with sn::GetLVNodesComplete
2. combines the transformed constituent bounding box

HMM: THIS DOES NOT CONSIDER LISTNODE

**/
inline void stree::get_prim_aabb( double* aabb, const snode& node, std::ostream* out, VTR* t_stack ) const
{
    std::vector<const sn*> nds ;
    sn::GetLVNodesComplete(nds, node.lvid); // many nullptr in unbalanced deep complete binary trees
    int numParts = nds.size();

    std::array<double,6> pbb = {} ;

    for(int i=0 ; i < numParts ; i++)
    {
        int partIdx = i ;
        const sn* nd = nds[partIdx];

        int  typecode = nd ? nd->typecode : CSG_ZERO ;
        bool leaf = CSG::IsLeaf(typecode) ;
        if(!leaf) continue ;

        bool is_complemented_primitive = nd->complement && CSG::IsPrimitive(typecode) ;
        if(is_complemented_primitive) continue ;

        bool external_bbox_is_expected = CSG::ExpectExternalBBox(typecode);
        bool expect = external_bbox_is_expected == false ;
        if(!expect) std::cerr << " NOT EXPECTING LEAF WITH EXTERNAL BBOX EXPECTED : DEFERRED UNTIL HAVE EXAMPLES\n" ;
        assert(expect);
        if(!expect) std::raise(SIGINT);

        std::array<double,6> nbb {} ;
        get_transformed_aabb( nbb.data(), node, nd, out, t_stack );
        s_bb::IncludeAABB( pbb.data(), nbb.data(), out );
    }
    for(int i=0 ; i < 6 ; i++) aabb[i] = pbb[i] ;
}


inline void stree::get_prim_aabb( std::vector<std::array<double,6>>& vbb, const std::vector<snode>& nodes) const
{
    for( size_t i = 0 ; i < nodes.size() ; i++ )
    {
        const snode& node = nodes[i];
        BB bb ;
        get_prim_aabb( bb.data(), node, nullptr, nullptr );
        vbb.push_back(bb);
    }
}



/**
stree::get_nodes : node indices of nodes with *sub* subtree digest
---------------------------------------------------------------------

Collects node indices of all nodes with the subtree digest provided in the argument.
This simply matches against the subs vector that contains subtree digest
strings for all nodes in node order.

Hence when providing the *sub* digest of factor subtrees this
will return the node indices of all "outer volume" nodes
of that factor.  This is done by stree::get_factor_nodes

**/

inline void stree::get_nodes(std::vector<int>& nodes, const char* sub) const
{
    for(unsigned i=0 ; i < subs.size() ; i++)
        if(strcmp(subs[i].c_str(), sub)==0)
            nodes.push_back(int(i)) ;
}

inline void stree::get_depth_range(unsigned& mn, unsigned& mx, const char* sub) const
{
    std::vector<int> nodes ;
    get_nodes(nodes, sub);
    mn = 100 ;
    mx = 0 ;
    for(unsigned i=0 ; i < nodes.size() ; i++)
    {
        unsigned nidx = nodes[i];
        const snode& sn = nds[nidx] ;
        if( unsigned(sn.depth) > mx ) mx = sn.depth ;
        if( unsigned(sn.depth) < mn ) mn = sn.depth ;
    }
}


inline int stree::get_first( const char* sub ) const
{
    for(unsigned i=0 ; i < subs.size() ; i++) if(strcmp(subs[i].c_str(), sub)==0) return int(i) ;
    return -1 ;
}


/**
stree::get_tree_digest
------------------------

Returns subtree digest of *nidx* zero, the root node.
The string returned can be accessed at bash level from a
persisted geometry with eg::

    (ok) A[blyth@localhost InstallArea]$ head -1 .opticks/GEOM/$GEOM/CSGFoundry/SSim/stree/subs_names.txt
    f94d93c709d76d3f6c8cc0ad6c25e61a

**/

inline const char* stree::get_tree_digest() const
{
    int num_sub = subs.size() ;
    return num_sub > 0 ? subs[0].c_str() : nullptr ;
}

inline std::string stree::make_tree_digest(const std::vector<unsigned char>& extra) const
{
    int nidx = 0 ;
    return subtree_digest_plus(nidx, extra);
}

/**
stree::subtree_digest
-----------------------

Returns digest string of the subtree of *nidx* node.  For root node
the subtree is expected to cover all other nodes.

Canonical usage from stree::classifySubtrees

0. get progeny indices of *nidx* node
1. form digest from lvid of *nidx* node and *digs* string from all the progeny nodes

The *nidx* node transform is not included in the subtree digest as wish
the sameness of subtrees that are placed differently to be reflected by them
having the same subtree digest.

The basis *digs* of each node are obtained and collected by the
recursive U4Tree::initNodes_r


Q: Is nidx 0 the root node ?
A: YES, see U4Tree::initNodes, nidx 0 corresponds to the *top*
   Geant4 volume passed to U4Tree::Create which is typically
   the outermost "World" volume

**/


inline std::string stree::subtree_digest(int nidx) const
{
    std::vector<int> progeny ;
    get_progeny(progeny, nidx);

    sdigest u ;
    u.add( nds[nidx].lvid );  // just lvid of subtree top, not the transform
    for(unsigned i=0 ; i < progeny.size() ; i++) u.add(digs[progeny[i]]) ;
    return u.finalize() ;
}

inline std::string stree::subtree_digest_plus(int nidx, const std::vector<unsigned char>& extra) const
{
    std::vector<int> progeny ;
    get_progeny(progeny, nidx);

    sdigest u ;
    u.add( extra );
    u.add( nds[nidx].lvid );  // just lvid of subtree top, not the transform
    for(unsigned i=0 ; i < progeny.size() ; i++) u.add(digs[progeny[i]]) ;
    return u.finalize() ;
}





inline std::string stree::depth_spacer(int depth) // static
{
    std::string spacer(MAXDEPTH, ' ');
    if(depth < MAXDEPTH) spacer[depth] = '+' ;
    return spacer ;
}

inline std::string stree::desc_node_(int nidx, const sfreq* sf) const
{
    const snode& nd = nds[nidx];
    const char* sub = subs[nidx].c_str();
    assert( nd.index == nidx );
    bool is_outer = is_outer_node(nidx);

    std::stringstream ss ;
    ss << depth_spacer(nd.depth) ;
    ss << nd.desc() ;
    ss << " ou " << ( is_outer ? "Y" : "N" ) ;
    if(sf) ss << " " << sf->desc(sub) ;
    ss << " " << soname[nd.lvid]  ;
    std::string s = ss.str();
    return s ;
}
inline std::string stree::desc_node(int nidx, bool show_sub) const
{
   const sfreq* sf = show_sub ? subs_freq : nullptr ;
   return desc_node_(nidx, sf );
}



inline std::string stree::desc_nodes(const std::vector<int>& nn, int edgeitems) const
{
    int num = nn.size();
    std::stringstream ss ;
    ss << "stree::desc_nodes " << num << std::endl ;
    for(int i=0 ; i < num ; i++)
    {
        if( i < edgeitems || ( i > num - edgeitems ))
        {
            ss << desc_node(nn[i]) << std::endl ;
        }
        else if( i == edgeitems )
        {
            ss << " ... " << std::endl ;
        }
    }
    std::string s = ss.str();
    return s ;
}

// HMM: could use template specialization to avoid the duplication here
inline std::string stree::desc_nodes_(const std::vector<snode>& nn, int edgeitems) const
{
    int num = nn.size();
    std::stringstream ss ;
    ss << "stree::desc_nodes_ " << num << std::endl ;
    for(int i=0 ; i < num ; i++)
    {
        if( i < edgeitems || ( i > num - edgeitems ))
        {
            ss << desc_node(nn[i].index) << std::endl ;
        }
        else if( i == edgeitems )
        {
            ss << " ... " << std::endl ;
        }
    }
    std::string s = ss.str();
    return s ;
}



/**
stree::desc_node_solids
-------------------------

HUH: this is horribly repetitive and long presentation of soname for every node

**/


inline std::string stree::desc_node_solids() const
{
    int num_nodes = get_num_nodes();
    std::stringstream ss ;
    ss << "stree::desc_node_solids num_nodes " << num_nodes  << std::endl ;
    for(int nidx=0 ; nidx < num_nodes ; nidx++)
    {
        ss
            << " nidx " << std::setw(6) << nidx
            << " so " << get_soname(nidx)
            << std::endl
            ;
    }
    std::string str = ss.str();
    return str ;
}



/**
stree::desc_solids_0
---------------------

OBSERVE THAT THE stree::solids ARE NOT PERSISTED,
SO THIS IS ONLY USEFUL DURING TRANSLATION AFTER U4Tree::initSolids

TODO : FIND WAY TO RECOVER THE stree::solids vector using sn::Get
methods to access the s_csg.h persisted sn.h
**/

inline std::string stree::desc_solids_0() const
{
    int num_solids = solids.size() ;
    std::stringstream ss ;
    ss << "[stree::desc_solids_0 num_solids " << num_solids  << "\n" ;
    for(int i=0 ; i < num_solids ; i++)
    {
        const char* srn = soname_raw[i].c_str();
        const char* son = soname[i].c_str();

        const sn* root = solids[i] ;

        int lvid = i ;
        const sn* root2 = sn::GetLVRoot(lvid);
        bool root2_match = root == root2 ;

        ss
            << " i " << std::setw(3) << i
            << " (sn)root.lvid " << std::setw(3) << root->lvid
            << " root2_match " << ( root2_match ? "YES" : "NO " )
            << " soname_raw[i] " << std::setw(60) << ( srn ? srn : "-" )
            << " soname[i] " << std::setw(60) << ( son ? son : "-" )
            << "\n"
            ;
    }
    ss << "]stree::desc_solids_0 num_solids " << num_solids  << "\n" ;
    std::string str = ss.str();
    return str ;
}

inline std::string stree::desc_solids() const
{
    int num_soname = soname.size() ;
    std::stringstream ss ;
    ss << "[stree::desc_solids num_soname " << num_soname  << "\n" ;
    for(int i=0 ; i < num_soname ; i++)
    {
        int lvid = i ;

        bool ift = is_force_triangulate(lvid) ;
        bool iat = is_auto_triangulate(lvid) ;
        bool it = is_triangulate(lvid) ;

        const char* son = lvid < int(soname.size())     ? soname[lvid].c_str() : nullptr ;
        const sn* root = sn::GetLVRoot(lvid);
        assert(root);
        assert( root->lvid == lvid );
        ss
            << " lvid " << std::setw(3) << lvid
            << " is_force_triangulate " << ( ift ? "YES" : "NO " )
            << " is_auto_triangulate " << ( iat ? "YES" : "NO " )
            << " is_triangulate " << ( it ? "YES" : "NO " )
            << " maxdepth " << std::setw(2) << root->maxdepth()
            << " num_node " << std::setw(3) << root->num_node()
            << " num_leaf " << std::setw(3) << root->num_leaf()
            << " soname[lvid] " << std::setw(60) << ( son ? son : "-" )
            << " " << ( root ? root->rbrief() : "" )
            << "\n"
            ;
    }
    ss << "]stree::desc_solids num_soname " << num_soname  << "\n" ;
    std::string str = ss.str();
    return str ;
}

inline std::string stree::desc_triangulate() const
{
    int num_soname = soname.size() ;

    int count_triangulate = 0 ;
    int count_force_triangulate = 0 ;
    int count_auto_triangulate = 0 ;
    int count_auto_triangulate_only = 0 ;
    int count_force_triangulate_only = 0 ;

    std::vector<std::string> names_auto_triangulate_only ;
    std::vector<std::string> names_force_triangulate_only ;

    std::stringstream ss ;
    ss << "[stree::desc_triangulate num_soname " << num_soname  << "\n" ;
    for(int i=0 ; i < num_soname ; i++)
    {
        int lvid = i ;

        bool ift = is_force_triangulate(lvid) ;
        bool iat = is_auto_triangulate(lvid) ;
        bool it = is_triangulate(lvid) ;
        bool fto = ift == true && iat == false ;
        bool ato = ift == false && iat == true ;

        if(it)  count_triangulate += 1 ;
        if(ift) count_force_triangulate += 1 ;
        if(iat) count_auto_triangulate += 1 ;
        if(fto) count_force_triangulate_only += 1 ;
        if(ato) count_auto_triangulate_only += 1 ;

        if(!it) continue ;
        //if(!fto) continue ;

        const char* son = lvid < int(soname.size())     ? soname[lvid].c_str() : nullptr ;
        assert(son);

        if(ato) names_auto_triangulate_only.push_back(son);
        if(fto) names_force_triangulate_only.push_back(son);

        const sn* root = sn::GetLVRoot(lvid);
        assert(root);
        assert( root->lvid == lvid );
        ss
            << " lvid " << std::setw(3) << lvid
            << " is_force_triangulate " << ( ift ? "YES" : "NO " )
            << " is_auto_triangulate " << ( iat ? "YES" : "NO " )
            << " is_triangulate " << ( it ? "YES" : "NO " )
            << " force_triangulate_only " << ( fto ? "YES" : "NO " )
            << " soname[lvid] " << std::setw(60) << ( son ? son : "-" )
            << " " << ( root ? root->rbrief() : "" )
            << "\n"
            ;
    }

    ss << "-stree::desc_triangulate.[names_auto_triangulate_only\n" ;
    for(int i=0 ; i < int(names_auto_triangulate_only.size()) ; i++ ) ss << names_auto_triangulate_only[i] << "\n" ;
    ss << "-stree::desc_triangulate.]names_auto_triangulate_only\n" ;

    ss << "-stree::desc_triangulate.[names_force_triangulate_only\n" ;
    for(int i=0 ; i < int(names_force_triangulate_only.size()) ; i++ ) ss << names_force_triangulate_only[i] << "\n" ;
    ss << "-stree::desc_triangulate.]names_force_triangulate_only\n" ;


    ss << "]stree::desc_triangulate\n"
       << " num_soname                   " << num_soname  << "\n"
       << " count_triangulate            " << count_triangulate << "\n"
       << " count_auto_triangulate       " << count_auto_triangulate << "\n"
       << " count_force_triangulate      " << count_force_triangulate << "\n"
       << " count_auto_triangulate_only  " << count_auto_triangulate_only << "\n"
       << " count_force_triangulate_only " << count_force_triangulate_only  << "\n"
       ;


    std::string str = ss.str();
    return str ;


}




inline std::string stree::desc_solid(int lvid) const
{
    const sn* root = sn::GetLVRoot(lvid) ;
    const std::string& lvn = get_lvid_soname_(lvid) ;
    assert( root ) ;

    std::stringstream ss ;
    ss << "stree::desc_solid"
       << " lvid " << lvid
       << " lvn " << lvn
       << " root " << ( root ? "Y" : "N" )
       << " " << ( root ? root->rbrief() : "" )
       ;
    std::string str = ss.str();
    return str ;
}



/**
stree::make_trs
-----------------

This is used from U4Tree::simtrace_scan as the basis for u4/tests/U4SimtraceTest.sh
 HMM: this is based on GTD: "GGeo Transform Debug" so it is not future safe

   * TODO: adopt the modern equivalent of GTD, or create one if non-existing

2. saves solid names for every node of the geometry, so thats lots of
   repeated solid names in full geometries

3. implication is that the number of nodes in the geometry
   matches the number of gtd and trs transforms (CHECK THAT)

**/

inline NP* stree::make_trs() const
{
    NP* trs = NP::Make<double>( gtd.size(), 4, 4 );
    trs->read2<double>( (double*)gtd.data() ) ;

    std::vector<std::string> nd_soname ;
    int num_nodes = get_num_nodes();
    for(int nidx=0 ; nidx < num_nodes ; nidx++)
    {
        const char* so = get_soname(nidx);
        nd_soname.push_back(so);
    }
    trs->set_names(nd_soname);

    return trs ;
}

inline void stree::save_trs(const char* fold) const
{
    NP* trs = make_trs();
    trs->save(fold, TRS );
}









inline void stree::save( const char* base) const
{
    const char* dir = U::Resolve(base, RELDIR );
    save_(dir);
}
inline void stree::save_( const char* dir ) const
{
    NPFold* fold = serialize() ;
    fold->save(dir) ;
    save_desc(dir);   // saves .txt for most desc methods into <base>/stree/desc
}

inline NPFold* stree::serialize() const
{
    NPFold* fold = new NPFold ;

    NP* _nds = NPX::ArrayFromVec<int,snode>( nds, snode::NV ) ;
    NP* _rem = NPX::ArrayFromVec<int,snode>( rem, snode::NV ) ;
    NP* _tri = NPX::ArrayFromVec<int,snode>( tri, snode::NV ) ;
    NP* _m2w = NPX::ArrayFromVec<double,glm::tmat4x4<double>>( m2w, 4, 4 ) ;
    NP* _w2m = NPX::ArrayFromVec<double,glm::tmat4x4<double>>( w2m, 4, 4 ) ;
    NP* _gtd = NPX::ArrayFromVec<double,glm::tmat4x4<double>>( gtd, 4, 4 ) ;

    fold->add( NDS, _nds );
    fold->add( REM, _rem );
    fold->add( TRI, _tri );
    fold->add( M2W, _m2w );
    fold->add( W2M, _w2m );
    fold->add( GTD, _gtd );

    NP* _mtname = NPX::Holder(mtname) ;
    NP* _mtname_no_rindex = NPX::Holder(mtname_no_rindex) ;
    NP* _mtindex = NPX::ArrayFromVec<int,int>( mtindex );
    NP* _mtline = NPX::ArrayFromVec<int,int>( mtline );
    NP* _force_triangulate_lvid = NPX::ArrayFromVec<int,int>( force_triangulate_lvid );


    fold->add( MTNAME,  _mtname );
    fold->add( MTNAME_NO_RINDEX,  _mtname_no_rindex );
    fold->add( MTINDEX, _mtindex );
    fold->add( MTLINE , _mtline );

    fold->add( FORCE_TRIANGULATE_LVID, _force_triangulate_lvid ) ;

    if(material) fold->add_subfold( MATERIAL, material );
    if(surface)  fold->add_subfold( SURFACE,  surface );
    if(mesh)     fold->add_subfold( MESH,     mesh );


    fold->add( SUNAME,   NPX::Holder(suname) );
    fold->add( IMPLICIT, NPX::Holder(implicit) );
    //fold->add( SUINDEX,  NPX::ArrayFromVec<int,int>( suindex )  );

    NPFold* f_standard = standard->serialize() ;
    fold->add_subfold( STANDARD, f_standard );
    fold->add_subfold( _CSG, _csg->serialize() );
    fold->add( SONAME, NPX::Holder(soname) );

    fold->add( DIGS, NPX::Holder(digs) );
    fold->add( SUBS, NPX::Holder(subs) );

    NPFold* f_subs_freq = subs_freq->serialize() ;
    fold->add_subfold( SUBS_FREQ, f_subs_freq );

    fold->set_meta<int>("FREQ_CUT", FREQ_CUT);
    fold->set_meta<int>("FREQ_CUT_DEFAULT", FREQ_CUT_DEFAULT);


    NP* _factor = NPX::ArrayFromVec<int,sfactor>( factor, sfactor::NV );

    NP* _inst = NPX::ArrayFromVec<double, glm::tmat4x4<double>>( inst, 4, 4) ;
    NP* _iinst = NPX::ArrayFromVec<double, glm::tmat4x4<double>>( iinst, 4, 4) ;

    // inst_f4 crucially used from CSGImport::importInst
    NP* _inst_f4 = NPX::ArrayFromVec<float, glm::tmat4x4<float>>( inst_f4, 4, 4) ;
    NP* _iinst_f4 = NPX::ArrayFromVec<float, glm::tmat4x4<float>>( iinst_f4, 4, 4) ;

    NP* _inst_info = NPX::ArrayFromVec<int,int4>( inst_info, 4 ) ;
    NP* _inst_nidx = NPX::ArrayFromVec<int,int>( inst_nidx ) ;
    NP* _sensor_id = NPX::ArrayFromVec<int,int>( sensor_id ) ;
    NP* _sensor_name = NPX::Holder(sensor_name);
    NP* _mtindex_to_mtline = NPX::ArrayFromDiscoMap<int>( mtindex_to_mtline ) ;


#ifdef STREE_CAREFUL
    if(ssys::getenvbool(stree__populate_prim_nidx))
    {
        NP* _prim_nidx = NPX::ArrayFromVec<int,int>( prim_nidx ) ;
        fold->add( PRIM_NIDX, _prim_nidx );
    }
    else if(ssys::getenvbool(stree__populate_nidx_prim))
    {
        NP* _prim_nidx = NPX::ArrayFromVec<int,int>( prim_nidx ) ;
        NP* _nidx_prim = NPX::ArrayFromVec<int,int>( nidx_prim ) ;
        NP* _prname = NPX::Holder(prname) ;

        fold->add( PRIM_NIDX, _prim_nidx );
        fold->add( NIDX_PRIM, _nidx_prim );
        fold->add( PRNAME,  _prname );
    }
#else
    NP* _prim_nidx = NPX::ArrayFromVec<int,int>( prim_nidx ) ;
    NP* _nidx_prim = NPX::ArrayFromVec<int,int>( nidx_prim ) ;
    NP* _prname = NPX::Holder(prname) ;

    fold->add( PRIM_NIDX, _prim_nidx );
    fold->add( NIDX_PRIM, _nidx_prim );
    fold->add( PRNAME,  _prname );
#endif


    fold->add( FACTOR, _factor );
    fold->add( INST,   _inst );
    fold->add( IINST,   _iinst );
    fold->add( INST_F4,   _inst_f4 );
    fold->add( IINST_F4,   _iinst_f4 );
    fold->add( INST_INFO,   _inst_info );
    fold->add( INST_NIDX,   _inst_nidx );
    fold->add( SENSOR_ID,   _sensor_id );
    fold->add( SENSOR_NAME, _sensor_name );
    fold->add( MTINDEX_TO_MTLINE, _mtindex_to_mtline  );



    return fold ;
}




template<typename S, typename T>
inline void stree::ImportArray( std::vector<S>& vec, const NP* a, const char* label  )
{
    if(a == nullptr)
    {
        std::cerr << "stree::ImportArray array is null, label[" << ( label ? label : "-" ) << "]\n" ;
        return ;
    }
    vec.resize(a->shape[0]);
    memcpy( (T*)vec.data(),    a->cvalues<T>() ,    a->arr_bytes() );
}

template void stree::ImportArray<snode, int>(std::vector<snode>& , const NP* , const char* label);
template void stree::ImportArray<int  , int>(std::vector<int>&   , const NP* , const char* label);
template void stree::ImportArray<int4 , int>(std::vector<int4>&  , const NP* , const char* label);
template void stree::ImportArray<glm::tmat4x4<double>, double>(std::vector<glm::tmat4x4<double>>& , const NP*, const char* label );
template void stree::ImportArray<glm::tmat4x4<float>, float>(std::vector<glm::tmat4x4<float>>& , const NP*, const char* label );
template void stree::ImportArray<sfactor, int>(std::vector<sfactor>& , const NP*, const char* label );

inline void stree::ImportNames( std::vector<std::string>& names, const NP* a, const char* label ) // static
{
    if( a == nullptr )
    {
        std::cerr << "stree::ImportNames array is null, label[" << ( label ? label : "-" ) << "]\n" ;
        std::cerr << "(typically this means the stree.h serialization code has changed compared to the version used for saving the tree)\n" ;
        return ;
    }
    a->get_names(names);
}


inline stree* stree::Load(const char* _base, const char* reldir ) // static
{
    const char* base = spath::ResolveTopLevel(_base) ;
    stree* st = nullptr ;
    if(base)
    {
        st = new stree ;
        st->load(base, reldir);
    }
    return st ;
}
inline int stree::load( const char* base, const char* reldir )
{
    const char* dir = U::Resolve(base, reldir );
    int rc = load_(dir);
    return rc ;
}

inline int stree::load_( const char* dir )
{
    loaddir = dir ? strdup(dir) : nullptr ;
    if(level > 0) std::cerr << "stree::load_ " << ( dir ? dir : "-" ) << std::endl ;
    NPFold* top = NPFold::Load(dir) ;
    import_(top);
    return 0 ;
}

/**
stree::import_
----------------

The stree is imported by SSim::load_ before CSGFoundry instanciation, example call stack::

    stree::import_
    SSim::load_
    SSim::load
    SSim::Load
    CSGFoundry::Load_   ## static loader invoked before CSGFoundry::CSGFoundry ctor which uses SSim::Get
    CSGFoundry::Load
    CSGOptiX::SimtraceMain
    main

**/

inline void stree::import_(const NPFold* fold)
{
    if( fold == nullptr )
    {
        std::cerr
            << "stree::import_"
            << " : ERROR : null fold "
            << std::endl ;
        return ;
    }

    ImportArray<snode, int>( nds,                  fold->get(NDS), NDS );
    ImportArray<snode, int>( rem,                  fold->get(REM), REM );
    ImportArray<snode, int>( tri,                  fold->get(TRI), TRI );
    ImportArray<glm::tmat4x4<double>, double>(m2w, fold->get(M2W), M2W );
    ImportArray<glm::tmat4x4<double>, double>(w2m, fold->get(W2M), W2M );
    ImportArray<glm::tmat4x4<double>, double>(gtd, fold->get(GTD), GTD );

    ImportNames( soname,            fold->get(SONAME) , SONAME);
    ImportNames( mtname,            fold->get(MTNAME) , MTNAME);
    ImportNames( mtname_no_rindex,  fold->get(MTNAME_NO_RINDEX), MTNAME_NO_RINDEX );
    ImportNames( suname,            fold->get(SUNAME) ,  SUNAME );
    ImportNames( implicit,          fold->get(IMPLICIT), IMPLICIT);

    ImportArray<int, int>( force_triangulate_lvid, fold->get(FORCE_TRIANGULATE_LVID), FORCE_TRIANGULATE_LVID );

    ImportArray<int, int>( mtindex, fold->get(MTINDEX),  MTINDEX );
    //ImportArray<int, int>( suindex, fold->get(SUINDEX), SUINDEX );

    NPX::DiscoMapFromArray<int>( mtindex_to_mtline, fold->get(MTINDEX_TO_MTLINE) );

    NPFold* f_standard = fold->get_subfold(STANDARD) ;

    if(f_standard->is_empty())
    {
        std::cerr
            << "stree::import_ skip asserts for empty f_standard : assuming trivial test geometry "
            << std::endl
            ;
    }
    else
    {
        standard->import(f_standard);

        assert( standard->bd );
        NPX::VecFromArray<int4>( vbd, standard->bd );
        standard->bd->get_names( bdname );

        assert( standard->bnd );
        //import_bnd( standard->bnd );
    }


    NPFold* csg_f = fold->get_subfold(_CSG) ;

    if(csg_f == nullptr) std::cerr
        << "stree::import"
        << " FAILED : DUE TO LACK OF subfold _CSG : " << _CSG
        << std::endl
        ;

    _csg->import(csg_f);


    ImportNames( digs, fold->get(DIGS), DIGS );
    ImportNames( subs, fold->get(SUBS), SUBS );

    NPFold* f_subs_freq = fold->get_subfold(SUBS_FREQ) ;
    subs_freq->import(f_subs_freq);

    FREQ_CUT = fold->get_meta<int>("FREQ_CUT");


    ImportArray<sfactor, int>( factor, fold->get(FACTOR), FACTOR );

    material = fold->get_subfold( MATERIAL) ;
    surface  = fold->get_subfold( SURFACE ) ;
    mesh     = fold->get_subfold( MESH ) ;

    ImportArray<glm::tmat4x4<double>, double>(inst,   fold->get(INST), INST);
    ImportArray<glm::tmat4x4<double>, double>(iinst,  fold->get(IINST), IINST);
    ImportArray<glm::tmat4x4<float>, float>(inst_f4,  fold->get(INST_F4), INST_F4);
    ImportArray<glm::tmat4x4<float>, float>(iinst_f4, fold->get(IINST_F4), IINST_F4);

    ImportArray<int, int>( sensor_id, fold->get(SENSOR_ID), SENSOR_ID );
    sensor_count = sensor_id.size();
    ImportNames( sensor_name, fold->get(SENSOR_NAME), SENSOR_NAME );

    ImportArray<int4,int>( inst_info, fold->get(INST_INFO), INST_INFO );
    ImportArray<int, int>( inst_nidx, fold->get(INST_NIDX), INST_NIDX );


#ifdef STREE_CAREFUL
    if(ssys::getenvbool(stree__populate_prim_nidx))
    {
        ImportArray<int, int>( prim_nidx, fold->get(PRIM_NIDX), PRIM_NIDX );
    }
    else if(ssys::getenvbool(stree__populate_nidx_prim))
    {
        ImportArray<int, int>( prim_nidx, fold->get(PRIM_NIDX), PRIM_NIDX );
        ImportArray<int, int>( nidx_prim, fold->get(NIDX_PRIM), NIDX_PRIM );
        ImportNames( prname, fold->get(PRNAME), PRNAME );
    }
#else
    ImportArray<int, int>( prim_nidx, fold->get(PRIM_NIDX), PRIM_NIDX );
    ImportArray<int, int>( nidx_prim, fold->get(NIDX_PRIM), NIDX_PRIM );
    ImportNames( prname, fold->get(PRNAME), PRNAME );
#endif
}


inline int stree::Compare( const std::vector<int>& a, const std::vector<int>& b ) // static
{
    if( a.size() != b.size() ) return -1 ;
    int mismatch = 0 ;
    for(unsigned i=0 ; i < a.size() ; i++) if(a[i] != b[i]) mismatch += 1 ;
    return mismatch ;
}

inline std::string stree::Desc(const std::vector<int>& a, unsigned edgeitems ) // static
{
    std::stringstream ss ;
    ss << "stree::Desc " << a.size() << " : " ;
    for(unsigned i=0 ; i < a.size() ; i++)
    {
        if(i < edgeitems || i > (a.size() - edgeitems) ) ss << a[i] << " " ;
        else if( i == edgeitems ) ss << "... " ;
    }
    std::string s = ss.str();
    return s ;
}


/**
stree::FindForceTriangulateLVID
--------------------------------

Canonical usage from stree::findForceTriangulateLVID

1. if _force_triangulate_solid is nullptr return doing nothing
2. split _force_triangulate_solid delimited string into *force* vector of potential solid names

   * when have lots of solid names to force triangulate its easier to manage these in a file, see stree::findForceTriangulateLVID
   * when the string contains '\n' sstr::SplitTrimSuppress overrides delim to '\n'

3. for each solid name found in the *_soname* vector collect corresponding indices into *lvid* vector

**/


inline void stree::FindForceTriangulateLVID(std::vector<int>& lvid, const std::vector<std::string>& _soname, const char* _force_triangulate_solid, char delim  )  // static
{
    if(_force_triangulate_solid == nullptr) return ;

    std::vector<std::string> force ;
    sstr::SplitTrimSuppress( _force_triangulate_solid, delim, force );
    unsigned num_force = force.size();

    for(unsigned i=0 ; i < num_force ; i++)
    {
        const char* f = force[i].c_str() ;
        int lv = slist::FindIndex(_soname, f );
        if(lv == -1) std::cerr << "stree::FindForceTriangulateLVID name not found [" << ( f ? f : "-" ) << "]\n" ;
        if(lv > -1) lvid.push_back(lv);
    }
}



inline std::string stree::descForceTriangulateLVID() const
{
    std::stringstream ss ;
    ss << "stree::descForceTriangulateLVID\n"
       << " force_triangulate_solid [" << ( force_triangulate_solid ? force_triangulate_solid : "-" ) << "]\n"
       << " force_triangulate_lvid.size  " << force_triangulate_lvid.size() << "\n"
       << " soname.size  " << soname.size() << "\n"
       ;
    std::string str = ss.str();
    return str ;
}


/**
stree::is_force_triangulate
----------------------------
**/


inline bool stree::is_force_triangulate( int lvid ) const
{
    return slist::Contains( force_triangulate_lvid, lvid );
}

/**
stree::is_auto_triangulate
----------------------------

WIP: to reproduce the manual list of lvid also need to judge
based on the CSG complexity, depth etc.. even with supported
nodes

**/


inline bool stree::is_auto_triangulate( int lvid ) const
{
    const sn* root = sn::GetLVRoot(lvid);
    assert( root );

    const char* names = "torus,notsupported,cutcylinder,phicut,halfspace" ;
    const char* NAMES = ssys::getenvvar(stree__is_auto_triangulate_NAMES, names);
    std::vector<int> tcq ;
    CSG::TypeCodeVec(tcq, NAMES, ',');
    int minsubdepth = 0;  // 0:entire tree
    int count = root->typecodes_count(tcq, minsubdepth );
    return count > 0 ;
}


/**
stree::is_triangulate
------------------------

WARNING : DEPENDENCE ON ENVVARS MAKES THIS INAPPROPRIATE
TO CONSULT WHEN RUNNING FROM A LOADED GEOMETRY -
AS IT IS THE ENVIRONMENT WHEN THE CONVERSION WAS DONE THAT IS RELEVANT
NOT THE CURRENT ENVIRONMENT THAT IMPACTS THIS

SO MUST QUERY BASED ON THE CONSEQUENCES OF THIS TRI/REM DECISION
THAT ARE PERSISTED INTO THE SAVED GEOMETRY


How the result of stree::is_triangulate is used is spread over
the geometry handling of sysrap, CSG and CSGOptiX packages.
Relevant methods/fields include:


stree:nds
    vector of all structural snode (equivalent to Geant4 PV) - both global and factored

stree:nds[repeat_index>0]
    subset of the structural snode which are instanced into factor snode

stree:nds[repeat_index=0]
    subset of the structural snode which are insufficiently repeated to be instanced

    * these global nodes are split into (snode)tri and (snode)rem
      by stree::factorize/stree::collectGlobalNodes based on stree::is_triangulate

stree::tri
    vector of global[repeat_index=0] snode : which are to use triangulated geom

stree::rem
    vector of global[repeat_index=0] snode : which are to use analytic geom


how (snode)tri + (snode)rem propagate into CSGFoundry
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


stree::get_ridx_type(int ridx)
    returns 'R' 'F' or 'T' (depending on get_num_remainder (always 1), get_num_factor(for JUNO ~8), get_num_triangulated (0 or 1))

    'R' analytic global solid
    'T' triangulated global solid
    'F' analytic factor solid
    ## NB no 'Q' for triangulated factor solid : NOT YET IMPLEMENTED


void CSGSolid::setIntent(char _intent)
   invoked by the below importers, where _intent is one of::

CSGImport::importSolid
CSGImport::importSolidGlobal
CSGImport::importSolidFactor

CSGFoundry::isSolidTrimesh
   returns true when CSGFoundry::getSolidIntent yields 'T' ... this is
   used extensively by the below CSGOptiX methods to setup the GPU geometry

CSGOptiX/SBT::createGAS
   depending on CSGFoundry::isSolidTrimesh switches between the mesh and analytic buildInput
   passed to SOPTIX_Accel::Create

CSGOptiX/SBT::createHitgroup


In order to dump the triangulation status, need to dump the compound CSGSolid

**/


inline bool stree::is_triangulate( int lvid ) const
{
    return is_force_triangulate(lvid) || is_auto_triangulate(lvid);
}





/**
stree::classifySubtrees
------------------------

This is invoked by stree::factorize

Traverse all nodes, computing and collecting subtree digests and adding them to (sfreq*)subs_freq
to find the top repeaters.

**/

inline void stree::classifySubtrees()
{
    if(level>0) std::cout << "[ stree::classifySubtrees " << std::endl ;
    for(int nidx=0 ; nidx < int(nds.size()) ; nidx++)
    {
        std::string sub = subtree_digest(nidx) ;
        subs.push_back(sub) ;
        subs_freq->add(sub.c_str());
    }
    if(level>0) std::cout << "] stree::classifySubtrees " << std::endl ;
}


/**
stree::is_contained_repeat
----------------------------

The result of this is used to disqualify repeated subtrees
that are contained within other repeated subtrees in order to find
the largest subtrees of repeated nodes. In that case the parent node
would be a candidate to be the outer factor node. But of course the
parent could itself be a contained repeat.

A contained repeat *sub* digest is defined as one where the subtree
digest of the parent of the first node with *sub* digest passes "pfreq >= FREQ_CUT"

Note that this definition assumes the first node of a *sub* is representative.
That might not always be the case.

Initially tried changing criteria for a contained repeat to be
that the parent of the first node with the supplied subtree digest
has a subtree digest frequency equal to that of the original first node,
but that fails to match GGeo due to a repeats inside repeats recursively
which do not have the same counts.

Dump ancestry of first sBar::

    SO sBar lvs [8 9]
    lv:8 bb=st.find_lvid_nodes(lv)  bb:[   18    20    22    24    26 ... 65713 65715 65717 65719 65721] b:18
    b:18 anc=st.get_ancestors(b) anc:[0, 1, 5, 6, 12, 13, 14, 15, 16, 17]
    st.desc_nodes(anc, brief=True))
    +               snode ix:      0 dh: 0 nc:    2 lv:138. sf 138 :       1 : 8ab45. sWorld0x577e4d0
     +              snode ix:      1 dh: 1 nc:    2 lv: 17. sf 118 :       1 : 6eaf9. sTopRock0x578c0a0
      +             snode ix:      5 dh: 2 nc:    1 lv: 16. sf 120 :       1 : 6db9a. sExpRockBox0x578ce00
       +            snode ix:      6 dh: 3 nc:    3 lv: 15. sf 121 :       1 : 3736e. sExpHall0x578d4f0
        +           snode ix:     12 dh: 4 nc:   63 lv: 14. sf 127 :       1 : f6323. sAirTT0x71a76a0
         +          snode ix:     13 dh: 5 nc:    2 lv: 13. sf  36 :      63 : 66a4f. sWall0x71a8b30
          +         snode ix:     14 dh: 6 nc:    4 lv: 12. sf  35 :     126 : 09a56. sPlane0x71a8bb0
           +        snode ix:     15 dh: 7 nc:    1 lv: 11. sf  32 :     504 : 7d9a6. sPanel0x71a8d90
            +       snode ix:     16 dh: 8 nc:   64 lv: 10. sf  31 :     504 : a1a35. sPanelTape0x71a9090
             +      snode ix:     17 dh: 9 nc:    1 lv:  9. sf   1 :   32256 : 72cfb. sBar0x71a9200
    st.desc_nodes([b], brief=True))
              +     snode ix:     18 dh:10 nc:    0 lv:  8. sf   0 :   32256 : 34f45. sBar0x71a9370

CAUTION : that the sf digest counts are for entire geometry, not the subtree of one node.

The deepest sBar is part of 6 potential repeated instances::

    sWall,sPlane,sPanel,sPanelTape,sBar0x71a9200,sBar0x71a9370.

GGeo picked sPanel (due to repeat candidate cut of 500).

* For now I need to duplicate that here.

**/

inline bool stree::is_contained_repeat(const char* sub) const
{
    int nidx = get_first(sub);            // first node with this subtree digest
    int parent = get_parent(nidx);        // parent of first node
    const char* psub = get_sub(parent) ;
    int p_freq = subs_freq->get_freq(psub) ;
    return p_freq >= FREQ_CUT ;
}

/**
stree::disqualifyContainedRepeats
----------------------------------

Disqualification is not applied during the loop
as that would prevent some disqualifications
from working as the parents will sometimes
no longer be present.

**/

inline void stree::disqualifyContainedRepeats()
{
    if(level>0) std::cout << "[ stree::disqualifyContainedRepeats " << std::endl ;

    unsigned num = subs_freq->get_num();
    std::vector<std::string> disqualify ;

    for(unsigned i=0 ; i < num ; i++)
    {
        const char* sub = subs_freq->get_key(i);
        int freq = subs_freq->get_freq(i);   // -ve freq means disqualified
        if(freq < FREQ_CUT) continue ;
        if(is_contained_repeat(sub)) disqualify.push_back(sub) ;
    }

    subs_freq->set_disqualify( disqualify );

    if(level > 0) std::cout
        << "] stree::disqualifyContainedRepeats "
        << " disqualify.size " << disqualify.size()
        << std::endl
        ;
}


/**
stree_subs_freq_ordering
------------------------

Used from stree::sortSubtrees ordering (sub, freq) based on:

1. nidx obtained from stree::get_first(sub:subtree_digest)
2. freq:frequency count

It is necessary to use two level ordering
to ensure that same order is achieved
on different machines.

**/

struct stree_subs_freq_ordering
{
    const stree* st ;
    stree_subs_freq_ordering( const stree* st_ ) : st(st_) {} ;

    bool operator()(
        const std::pair<std::string,int>& a,
        const std::pair<std::string,int>& b ) const
    {
        const char* a_sub = a.first.c_str();
        const char* b_sub = b.first.c_str();
        int a_nidx = st->get_first(a_sub);
        int b_nidx = st->get_first(b_sub);
        int a_freq = a.second ;
        int b_freq = b.second ;

        return a_freq == b_freq ?  b_nidx > a_nidx : a_freq > b_freq ;
    }
};


/**
stree::sortSubtrees
---------------------

Order the subs_freq (sub,freq) pairs within the vector
The subtrees are sorted in order for the order of factors
to be reproducible between different machines.

**/

inline void stree::sortSubtrees()  // hmm sortSubtreeDigestFreq would be more accurate
{
    if(level > 0) std::cout << "[ stree::sortSubtrees " << std::endl ;

    stree_subs_freq_ordering ordering(this) ;
    sfreq::VSU& vsu = subs_freq->vsu ;
    std::sort( vsu.begin(), vsu.end(), ordering );

    if(level > 0) std::cout << "] stree::sortSubtrees " << std::endl ;
}

/**
stree::enumerateFactors
------------------------

For remaining subs that pass the "freq >= FREQ_CUT"
create sfactor and collect into *factor* vector

Q: What about ridx:0 is there a factor ?
A: from the freq cut in stree::enumerateFactors and
   the offset by one in stree::labelFactorSubtrees it looks
   like the factor are really just for the instanced

**/

inline void stree::enumerateFactors()
{
    if(level > 0) std::cout << "[ stree::enumerateFactors " << std::endl ;
    const sfreq* sf = subs_freq ;
    unsigned num = sf->get_num();
    for(unsigned i=0 ; i < num ; i++)
    {
        const char* sub = sf->get_key(i);
        int freq = sf->get_freq(i);
        if(freq < FREQ_CUT) continue ;

        sfactor fac ;
        fac.index = i ;
        fac.freq = freq ;
        fac.sensors = 0 ; // set later, from U4Tree::identifySensitiveInstances
        fac.subtree = 0 ; // set later, by stree::labelFactorSubtrees
        fac.set_sub(sub) ;

        factor.push_back( fac );
    }
    if(level > 0) std::cout << "] stree::enumerateFactors " << std::endl ;
}


/**
stree::labelFactorSubtrees
------------------------------

label all nodes of subtrees of all repeats with repeat_index,
leaving remainder nodes at default of zero repeat_index

**/

inline void stree::labelFactorSubtrees()
{
    int num_factor = factor.size();
    if(level>0) std::cout << "[ stree::labelFactorSubtrees num_factor " << num_factor << std::endl ;

    for(int f=0 ; f < num_factor ; f++)
    {
        int repeat_index = f + 1 ;   // leave repeat_index zero for the global remainder
        sfactor& fac = factor.at(repeat_index-1) ;  // .at is appropriate for small loops
        std::string sub = fac.get_sub() ;
        assert( fac.index == repeat_index - 1 );

        std::vector<int> outer_node ;
        get_nodes( outer_node, sub.c_str() );
        assert( int(outer_node.size()) ==  fac.freq );

        int fac_olvid = -1 ;
        int fac_subtree = -1 ;

        for(unsigned i=0 ; i < outer_node.size() ; i++)
        {
            int outer = outer_node[i] ;

            const snode& ond = nds[outer] ;

            if( fac_olvid == -1 )
            {
                fac_olvid = ond.lvid ;
            }
            else
            {
                // all the instances should have the same outer lvid
                assert( ond.lvid == fac_olvid );
            }

            std::vector<int> subtree ;
            get_progeny(subtree, outer);
            subtree.push_back(outer);

            if(fac_subtree == -1)
            {
                fac_subtree = subtree.size() ;
            }
            else
            {
                // all the instances must have same number of nodes
                assert( int(subtree.size()) == fac_subtree );
            }


            for(unsigned j=0 ; j < subtree.size() ; j++)
            {
                int nidx = subtree[j] ;
                snode& nd = nds[nidx] ;
                assert( nd.index == nidx );
                nd.repeat_index = repeat_index ;
                nd.repeat_ordinal = i ;  // index over occurence of the subtree digest
            }
        }
        fac.subtree = fac_subtree ;  // notes on the subtree
        fac.olvid = fac_olvid ;      // outer node lvid

        if(level>0) std::cout
            << "stree::labelFactorSubtrees"
            << fac.desc()
            << " outer_node.size " << outer_node.size()
            << std::endl
            ;
    }
    if(level>0) std::cout << "] stree::labelFactorSubtrees " << std::endl ;
}



/**
stree::findForceTriangulateLVID
--------------------------------

Canonically invoked during stree creation by U4Tree::Create/.../stree::factorize.
Populates *force_triangulate_lvid* vector of indices, which is used by stree::is_force_triangulate.

HMM: the envvar is an input to creation... how to persist that info ?
To make is_force_triangulated work for a loaded stree ?
Just need to persist the vector ?

Uses the optional comma delimited stree__force_triangulate_solid envvar list of unique solid names
together with the member variable vector of all solid names *soname* to form the indices.

When there are many solids that need to be triangulated it is more
convenient to adopt a config approach like the below example using
a replacement path to load the solid names from a file::

    cd ~/.opticks/GEOM

    cp J_2024aug27/CSGFoundry/meshname.txt J_2024aug27_meshname_stree__force_triangulate_solid.txt

        ## copy meshname.txt with all the solid names to a suitable location
        ## "J_2024aug27" is an example GEOM identifier

    vi J_2024aug27_meshname_stree__force_triangulate_solid.txt

        ## edit the file leaving only global solids to be force triangulated
        ## note that as sstr::SplitTrimSuppress is used lines starting with '#' are skipped

    export GEOM=J_2024aug27
    export stree__force_triangulate_solid='filepath:$HOME/.opticks/GEOM/${GEOM}_meshname_stree__force_triangulate_solid.txt'

        ## configure envvar within runner script to load the filepath instead of directly using a delimited string
        ## NB the names and paths are just examples

**/


inline void stree::findForceTriangulateLVID()
{
    FindForceTriangulateLVID(force_triangulate_lvid, soname, force_triangulate_solid, ',' );

    if(ssys::getenvbool(_findForceTriangulateLVID_DUMP)) std::cout
        << "stree::findForceTriangulateLVID\n"
        << " [" << _findForceTriangulateLVID_DUMP << "] "
        << descForceTriangulateLVID()
        ;
}

/**
stree::collectGlobalNodes
---------------------------

This is invoked from the tail of stree::factorize
where subsets of the *nds* snode collected from Geant4 by *U4Tree::initNodes_r*
are copied into the *rem* and *tri* vectors.

Done by iterating over the *nds* vector of all nodes copying global non-instanced
snode with repeat_index:0 into the *rem* and *tri* vectors
depending on the "stree__force_triangulate_solid" envvar list of unique solid names.

The default is to collect globals into the *rem* vector.

NB simplifying assumption that all configured tri nodes are global (not instanced)

NB as this action is pre-cache it means that currently must configure triangulation envvar
when doing the from Geant4 to stree.h conversion with U4Tree.h, hence the triangulation
setting configured is baked into the cache geometry

could triangulation action be done post-cache ?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* probably yes, but not easily : would need to defer the tri rem formation

should triangulation action be done post-cache ?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* probably no, flexibility would be convenient during testing
  but for actual use the definiteness of getting same geometry from cache has value



Q: HOW TO EXTEND TO TRIANGULATED FACTOR NODES ?

A: LOOKS LIKE NO FUNDAMENTAL THING STOPPING TRI FACTOR NODES IN CSGOptiX,
   PERHAPS JUST BOOKKEEPING CHANGE IN stree.h ?

   * ONE THING TO NOTE IS THAT THE ENTIRE factor subtree that becomes
     the compound CSGSolid will need to be all triangulated or all analytic
     ... cannot mix ana and tri in the same CSGSolid

   * HOW TO PROCEED : NEED EXAMPLE TO WORK WITH


**/


inline void stree::collectGlobalNodes()
{
    assert( rem.size() == 0u );
    assert( tri.size() == 0u );

    for(int nidx=0 ; nidx < int(nds.size()) ; nidx++)
    {
        const snode& nd = nds[nidx] ;
        assert( nd.index == nidx );
        bool do_triangulate = is_triangulate(nd.lvid) ;
        bool do_triangulate_non_global = nd.repeat_index > 0 && do_triangulate ;

        if( do_triangulate_non_global ) std::cerr
            << "stree::collectGlobalNodes"
            << " nidx " << nidx
            << " nd.lvid " << nd.lvid
            << " soname[nd.lvid] " << soname[nd.lvid]
            << " do_triangulate " << ( do_triangulate ? "YES" : "NO " )
            << " do_triangulate_non_global " << ( do_triangulate_non_global ? "YES" : "NO " )
            << "\n"
            ;


        if( nd.repeat_index == 0 )
        {
            std::vector<snode>& dst = do_triangulate ? tri : rem  ;
            dst.push_back(nd) ;
        }
        else
        {

            assert( do_triangulate == false && "triangulate solid is currently only supported for remainder nodes" );
            // HMM: FOR TRI FACTOR NODES NEED TO OPERATE WITH THE SUBTREES : AS ALL OF THE FUTURE CSGSolid
            // HAS TO BE TRI TOGETHER : SO CAN DO NOTHING HERE
        }
    }
    if(level>0) std::cout
       << "stree::collectGlobalNodes "
       << descNodes()
       << descForceTriangulateLVID()
       << std::endl
       ;
}


inline std::string stree::descNodes() const
{
    std::stringstream ss ;
    ss
       << "stree::descNodes "
       << " nds.size " << nds.size()
       << " rem.size " << rem.size()
       << " tri.size " << tri.size()
       << " (rem.size + tri.size) " << (rem.size() + tri.size() )
       << " (nds.size - rem.size - tri.size; inst nodes) " << (nds.size() - rem.size() - tri.size() )
       ;
    std::string str = ss.str();
    return str ;
}



/**
stree::factorize
-------------------

Canonically invoked from U4Tree::Create

classifySubtrees
   compute and store stree::subtree_digest for subtrees of all nodes using (sfreq*)subs_freq

disqualifyContainedRepeats
   flip freq sign in (sfreq*)subs_freq to disqualify all contained repeats, as want factors
   to have the largest subtrees

sortSubtrees
   order the subs_freq (sub,freq) pairs within the vector, for reproducible factors between different machines

enumerateFactors
   create sfactor instances and collect into factor vector

labelFactorSubtrees
   label all nodes of subtrees of all repeats with repeat_index,
   leaving remainder nodes at default of zero repeat_index

findForceTriangulateLVID
   populates force_triangulate_lvid vector of lvid int based on force_triangulate
   envvar and solid names. The vector is used by stree::is_force_triangulate

collectGlobalNodes
   collect global non-instanced nodes into *rem* vector and depending on envvars collect
   nodes to be force triangulated into *tri* vector


**/

inline void stree::factorize()
{
    if(level>0) std::cout << "[ stree::factorize (" << level << ")" << std::endl ;

    classifySubtrees();
    disqualifyContainedRepeats();
    sortSubtrees();
    enumerateFactors();
    labelFactorSubtrees();

    findForceTriangulateLVID();
    collectGlobalNodes();

    if(level>0) std::cout << desc_factor() << std::endl ;
    if(level>0) std::cout << desc_lvid() << std::endl ;

#ifdef STREE_CAREFUL
    if(ssys::getenvbool(stree__populate_prim_nidx))
    {
        populate_prim_nidx();
    }
    else if(ssys::getenvbool(stree__populate_nidx_prim))
    {
        populate_prim_nidx();
        populate_nidx_prim();
        check_nidx_prim();
    }
#else
    populate_prim_nidx();
    populate_nidx_prim();
    check_nidx_prim();
#endif

    if(level>0) std::cout << "] stree::factorize (" << level << ")" << std::endl ;
}


inline int stree::get_num_factor() const
{
    return factor.size();
}


inline sfactor& stree::get_factor_(unsigned idx)
{
    assert( idx < factor.size() );
    return factor[idx] ;
}
inline const sfactor& stree::get_factor(unsigned idx) const
{
    assert( idx < factor.size() );
    return factor[idx] ;
}

inline int stree::get_factor_subtree(unsigned idx) const
{
    const sfactor& fac = get_factor(idx);
    return fac.subtree ;
}
inline int stree::get_factor_olvid(unsigned idx) const
{
    const sfactor& fac = get_factor(idx);
    return fac.olvid ;
}



inline int stree::get_remainder_subtree() const
{
    return rem.size() ;
}
inline int stree::get_triangulate_subtree() const
{
    return tri.size() ;
}

inline int stree::get_remainder_olvid() const
{
    if(rem.size() == 0 ) return -1 ;
    const snode& out = rem[0] ;
    return out.lvid ;
}
inline int stree::get_triangulate_olvid() const
{
    if(tri.size() == 0 ) return -1 ;
    const snode& out = tri[0] ;
    return out.lvid ;
}


inline int stree::get_ridx_subtree(unsigned ridx) const
{
    char ridx_type = get_ridx_type(ridx) ;
    int num_rem = get_num_remainder();
    assert( num_rem == 1 );

    int _subtree = -1 ;
    switch(ridx_type)
    {
        case 'R': _subtree = get_remainder_subtree()             ; break ;
        case 'F': _subtree = get_factor_subtree(ridx - num_rem)  ; break ;
        case 'T': _subtree = get_triangulate_subtree()           ; break ;
    }
    return _subtree ;
}
inline int stree::get_ridx_olvid(unsigned ridx) const
{
    char ridx_type = get_ridx_type(ridx) ;
    int num_rem = get_num_remainder();
    assert( num_rem == 1 );

    int _olvid = -1 ;
    switch(ridx_type)
    {
        case 'R': _olvid = get_remainder_olvid()             ; break ;
        case 'F': _olvid = get_factor_olvid(ridx - num_rem)  ; break ;
        case 'T': _olvid = get_triangulate_olvid()           ; break ;
    }
    return _olvid ;
}

inline int stree::get_num_ridx() const
{
    return get_num_remainder() + get_num_factor() + get_num_triangulated() ;
}

/**
stree::get_num_remainder
-------------------------

Currently always returns 1, as while OptiX geometry might be made to
work with purely instanced compound solids such geometries
are impossible from Geant4 conversions as the world volume would
never be instanced.

Also lots of other places assume always have this

**/

inline int stree::get_num_remainder() const   // to be more precise analytic_global_remainder
{
    //return rem.size() > 0 ? 1 : 0 ;
    return 1 ;
}
inline int stree::get_num_triangulated() const  // to be more precise global_triangulated
{
    return tri.size() > 0 ? 1 : 0 ;
}

inline int stree::get_num_ridx_(char ridx_type) const
{
    int num = -1 ;
    switch(ridx_type)
    {
        case 'R': num = get_num_remainder()     ; break ;
        case 'F': num = get_num_factor()        ; break ;
        case 'T': num = get_num_triangulated()  ; break ;
    }
    return num ;
}





/**
stree::get_ridx_type
---------------------

The compound solids are assumed to be ordered in the below manner with
the R solid(s) followed by the instanced F solids and then the T solid::

    RFFFFT


Expectation for compound solids:

+-----+-------------------------------+----------------------------------------------------------------------------+
|     | solid type                    |  note                                                                      |
+=====+===============================+============================================================================+
|  R  |  global non-instanced         |   1 solid formed from the many *rem* nodes                                 |
+-----+-------------------------------+----------------------------------------------------------------------------+
|  F  |  factor/instanced             |  0...~10 solids with a few nodes each                                      |
+-----+-------------------------------+----------------------------------------------------------------------------+
|  T  |  triangulated non-instanced   |  0 or 1 solid formed from any *tri* nodes depending on stree envvar config |
+-----+-------------------------------+----------------------------------------------------------------------------+
|  Q  |  triangulated instanced       | NOT YET IMPLEMENTED  : MAY NEED FOR COMPLEX STRUTS                         |
+-----+-------------------------------+----------------------------------------------------------------------------+


Indices of ranges of the 3 types of compound solids:

+---+--------------------------------------------+--------------------------------------------------------+
|   |   lowest ridx                              |  highest ridx                                          |
+===+============================================+========================================================+
| R |   0                                        | num_remainder - 1                                      |
+---+--------------------------------------------+--------------------------------------------------------+
| F | num_remainder + 0                          | num_remainder + num_factor -1                          |
+---+--------------------------------------------+--------------------------------------------------------+
| T | num_remainder + num_factor + 0             | num_remainder + num_factor + num_triangulate - 1       |
+---+--------------------------------------------+--------------------------------------------------------+


**/


inline char stree::get_ridx_type(int ridx) const
{
    [[maybe_unused]] int num_ridx = get_num_ridx();
    int num_rem = get_num_remainder();
    int num_fac = get_num_factor();
    int num_tri = get_num_triangulated();

    assert( num_ridx == num_rem + num_fac + num_tri );
    assert( ridx < num_ridx );

    int R[2] = { 0,                     num_rem - 1 } ;
    int F[2] = { num_rem + 0,           num_rem + num_fac - 1 } ;
    int T[2] = { num_rem + num_fac + 0, num_rem + num_fac + num_tri - 1 };

    char type = '?' ;
    if(      ridx >= R[0] && ridx <= R[1] ) type = 'R' ;
    else if( ridx >= F[0] && ridx <= F[1] ) type = 'F' ;
    else if( ridx >= T[0] && ridx <= T[1] ) type = 'T' ;
    return type ;
}


inline void stree::get_global_nodes(std::vector<snode>& gn) const
{
    size_t num_nd = nds.size();
    for(size_t i=0 ; i < num_nd ; i++)
    {
        const snode& node = nds[i];
        if(node.repeat_index == 0) gn.push_back(node);
    }
}




/**
stree::get_factor_nodes : collect outer volume node indices of *idx* factor (0-based)
--------------------------------------------------------------------------------------

Q: Is factor idx 0 the global remainder OR is it the first instance factor ?
A: First instance (judging by get_num_ridx, get_ridx_olvid) the remainder
   is treated separately from the factors.

Used by U4Tree::identifySensitiveInstances

1. lookup the subtree digest for factor idx
2. get nodes that match that substree digest

As the factor digests are from the outer volume nodes
this provides node indices of the outer volumes of
the idx factor.

**/

inline void stree::get_factor_nodes(std::vector<int>& nodes, unsigned idx) const
{
    assert( idx < factor.size() );
    const sfactor& fac = factor[idx];
    std::string sub = fac.get_sub();

    get_nodes(nodes, sub.c_str() );

    bool consistent = int(nodes.size()) == fac.freq ;
    if(!consistent) std::cerr
        << "stree::get_factor_nodes INCONSISTENCY"
        << " nodes.size " << nodes.size()
        << " fac.freq " << fac.freq
        << std::endl
        ;
    assert(consistent );
}

inline std::string stree::desc_factor_nodes(unsigned idx) const
{
    std::vector<int> nodes ;
    get_factor_nodes(nodes, idx);

    int num_nodes = nodes.size();
    std::stringstream ss ;
    ss << "stree::desc_factor_nodes idx " << idx << " num_nodes " << num_nodes << std::endl  ;
    std::string str = ss.str();
    return str ;
}



inline std::string stree::desc_factor() const
{
    std::stringstream ss ;
    ss << "stree::desc_factor" << std::endl << sfactor::Desc(factor) ;
    std::string str = ss.str();
    return str ;
}




/**
stree::get_repeat_field
-------------------------

::

    In [9]: snode.Label(6,11), f.nds[f.nds[:,ri] == 1 ]
    Out[9]:
    ('           ix      dp      sx      pt      nc      fc      sx      lv      cp      se      sx      ri      bd',
     array([[194249,      6,  20675,  67846,      2, 194250, 194254,    122, 300000,     -1,     -1,      1,     26],
            [194250,      7,      0, 194249,      2, 194251, 194253,    120,      0,     -1,     -1,      1,     29],
            [194251,      8,      0, 194250,      0,     -1, 194252,    118,      0,     -1,     -1,      1,     36],
            [194252,      8,      1, 194250,      0,     -1,     -1,    119,      0,     -1,     -1,      1,     37],
            [194253,      7,      1, 194249,      0,     -1,     -1,    121,      0,     -1,     -1,      1,     24],

            [194254,      6,  20676,  67846,      2, 194255, 194259,    122, 300001,     -1,     -1,      1,     26],
            [194255,      7,      0, 194254,      2, 194256, 194258,    120,      0,     -1,     -1,      1,     29],
            [194256,      8,      0, 194255,      0,     -1, 194257,    118,      0,     -1,     -1,      1,     36],
            [194257,      8,      1, 194255,      0,     -1,     -1,    119,      0,     -1,     -1,      1,     37],
            [194258,      7,      1, 194254,      0,     -1,     -1,    121,      0,     -1,     -1,      1,     24],

            [194259,      6,  20677,  67846,      2, 194260, 194264,    122, 300002,     -1,     -1,      1,     26],
            [194260,      7,      0, 194259,      2, 194261, 194263,    120,      0,     -1,     -1,      1,     29],
            ...


ADDED ro:repeat_ordinal to snode.h for convenient selecting of the repeats::

    In [27]: snode.Label(5,10), f.nds[np.logical_and(f.nds[:,ri] == 2,f.nds[:,ro] == 0)]
    Out[27]:
    ('          ix     dp     sx     pt     nc     fc     sx     lv     cp     se     sx     ri     ro     bd',
     array([[70979,     6,  3065, 67846,     3, 70980, 70986,   117,     2,    -1,    -1,     2,     0,    26],
            [70980,     7,     0, 70979,     0,    -1, 70981,   111,     0,    -1,    -1,     2,     0,    27],
            [70981,     7,     1, 70979,     0,    -1, 70982,   112,     0,    -1,    -1,     2,     0,    33],
            [70982,     7,     2, 70979,     1, 70983,    -1,   116,     0,    -1,    -1,     2,     0,    29],
            [70983,     8,     0, 70982,     2, 70984,    -1,   115,     0,    -1,    -1,     2,     0,    30],
            [70984,     9,     0, 70983,     0,    -1, 70985,   113,     0,    -1,    -1,     2,     0,    34],
            [70985,     9,     1, 70983,     0,    -1,    -1,   114,     0,    -1,    -1,     2,     0,    35]], dtype=int32))



**/


inline bool stree::SelectNode( const snode& nd, int q_repeat_index, int q_repeat_ordinal ) // static
{
    bool all_ordinal = q_repeat_ordinal == -2 ;
    bool select = all_ordinal ?
                                nd.repeat_index == q_repeat_index
                              :
                                nd.repeat_index == q_repeat_index && nd.repeat_ordinal == q_repeat_ordinal
                              ;

    return select ;
}


/**
stree::get_repeat_field
-------------------------

Iterates over all structural *snode* (aka physical volumes "PV"
collecting field values for selected *snode* where the
selection uses (q_repeat_index, q_repeat_ordinal).)

Supported fields:

  +---------+--------------+-------------------+
  | q_field |  result      |                   |
  +=========+==============+===================+
  |  'I'    |  nd.index    |  get_repeat_nidx  |
  +---------+--------------+-------------------+
  |  'L'    |  nd.lvid     |  get_repeat_lvid  |
  +---------+--------------+-------------------+


Q: triangulated ridx is tacked on the end, does this work for those ?


**/

inline void stree::get_repeat_field(std::vector<int>& result, char q_field , int q_repeat_index, int q_repeat_ordinal ) const
{
    int num_nd = nds.size() ;

    int nidx_mismatch = 0 ;

    for(int nidx=0 ; nidx < num_nd ; nidx++)
    {
        const snode& nd = nds[nidx] ;

        if(nd.index != nidx)
        {
            std::cerr
               << "stree::get_repeat_field"
               << " ERROR : NIDX MISMATCH : "
               << " nidx " << nidx
               << " nd.index " << nd.index
               << " num_nd " << num_nd
               << std::endl
               ;
            nidx_mismatch += 1 ;
        }

        if(SelectNode(nd, q_repeat_index, q_repeat_ordinal))
        {
            int field = -3 ;
            switch(q_field)
            {
                case 'I': field = nd.index ; break ;
                case 'L': field = nd.lvid  ; break ;
            }
            result.push_back(field) ;
        }
    }

    if( nidx_mismatch > 0 )
    {
        std::cerr
            << "stree::get_repeat_field"
            << " FATAL : NIDX MISMATCH : "
            << " nidx_mismatch " << nidx_mismatch
            << " num_nd " << num_nd
            << " q_field " << q_field
            << " q_repeat_index " << q_repeat_index
            << " q_repeat_ordinal " << q_repeat_ordinal
            << std::endl
            ;
    }
    assert( nidx_mismatch == 0 );
}


inline void stree::get_repeat_lvid(std::vector<int>& lvids, int q_repeat_index, int q_repeat_ordinal ) const // ordinal default of -2 means all ordinal
{
    get_repeat_field(lvids, 'L', q_repeat_index, q_repeat_ordinal );
}
inline void stree::get_repeat_nidx(std::vector<int>& nidxs, int q_repeat_index, int q_repeat_ordinal ) const // ordinal default of -2 means all ordinal
{
    get_repeat_field(nidxs, 'I', q_repeat_index, q_repeat_ordinal );
}
inline void stree::get_remainder_nidx(std::vector<int>& nodes ) const
{
    int q_repeat_index = 0 ;
    int q_repeat_ordinal = -2 ;
    get_repeat_nidx(nodes, q_repeat_index, q_repeat_ordinal);
}


/**
stree::get_repeat_node
-----------------------

Collect all snode (structual/volumes) selected by (q_repeat_index, q_repeat_ordinal)

Observed this to give zero nodes for the first and last ridx, ie it does
not handle the rem and tri nodes.

::

   TEST=desc_repeat_nodes ~/o/sysrap/tests/stree_load_test.sh

   TEST=desc_repeat_node RIDX=1 RORD=10 ~/o/sysrap/tests/stree_load_test.sh run

   TEST=desc_repeat_node RIDX=9 RORD=0 ~/o/sysrap/tests/stree_load_test.sh run

**/

inline void stree::get_repeat_node(std::vector<snode>& nodes, int q_repeat_index, int q_repeat_ordinal ) const
{
    for(int nidx=0 ; nidx < int(nds.size()) ; nidx++)
    {
        const snode& nd = nds[nidx] ;
        assert( nd.index == nidx );
        if(SelectNode(nd, q_repeat_index, q_repeat_ordinal)) nodes.push_back(nd);
    }
}

/**
stree::desc_repeat_node
------------------------

Dump structural volumes (snode) of the ordinal-th occurrence of q_repeat_index (aka ridx),
collecting unique lvid from all nodes. Then for each unique lvid dump the csg nodes (sn).
This enables for example the CSG shapes within a particular compound solid to be checked.::

    TEST=desc_repeat_node RIDX=9 ~/o/sysrap/tests/stree_load_test.sh

**/

inline std::string stree::desc_repeat_node(int q_repeat_index, int q_repeat_ordinal) const
{
    std::vector<snode> nodes ;
    get_repeat_node(nodes, q_repeat_index, q_repeat_ordinal);
    int num_node = nodes.size() ;

    std::stringstream ss ;
    ss << "stree::desc_repeat_node"
       << " q_repeat_index " << q_repeat_index
       << " q_repeat_ordinal " << q_repeat_ordinal
       << " num_node " << num_node
       << std::endl
       ;


    std::set<int> ulvid ;

    for(int i=0 ; i < num_node ; i++ )
    {
        const snode& n = nodes[i] ;
        const std::string& lvn = get_lvid_soname_( n.lvid ) ;
        ss << n.desc() << " " << lvn << "\n" ;
        ulvid.insert(n.lvid) ;
    }

    typedef std::set<int>::const_iterator IT ;
    ss << "ulvid {" ;
    for(IT it=ulvid.begin() ; it != ulvid.end() ; it++) ss << *it << "," ;
    ss << "}\n" ;

    for(IT it=ulvid.begin() ; it != ulvid.end() ; it++)
    {
        int lvid = *it ;
        ss << desc_solid(lvid) << "\n" ;
    }

    std::string str = ss.str();
    return str ;
}


/**
stree::desc_repeat_nodes
-------------------------

Observe the tacked on triangulated 'T' ridx reporting zero nodes.
That reflects that those really comes from ridx:0 (global nodes)
which are artificially promoted up to the last ridx for convenience.

::

    stree::desc_repeat_nodes num_remainder 1 num_factor 11 num_triangulated 1 num_ridx 13
     q_ridx   0 ridx_type R num_nodes     3474
     q_ridx   1 ridx_type F num_nodes   128000
     q_ridx   2 ridx_type F num_nodes   113913
     q_ridx   3 ridx_type F num_nodes    59268
     q_ridx   4 ridx_type F num_nodes     9596
     q_ridx   5 ridx_type F num_nodes     2400
     q_ridx   6 ridx_type F num_nodes      590
     q_ridx   7 ridx_type F num_nodes      590
     q_ridx   8 ridx_type F num_nodes     1770
     q_ridx   9 ridx_type F num_nodes    64480
     q_ridx  10 ridx_type F num_nodes      370
     q_ridx  11 ridx_type F num_nodes     2118
     q_ridx  12 ridx_type T num_nodes        0
                        total       386569
                        remainder     3474
                total - remainder   383095


**/


inline std::string stree::desc_repeat_nodes() const
{
    int num_remainder = get_num_remainder();
    int num_factor = get_num_factor();
    int num_triangulated = get_num_triangulated();
    int num_ridx = get_num_ridx();

    std::stringstream ss ;
    ss << "stree::desc_repeat_nodes"
       << " num_remainder " << num_remainder
       << " num_factor " << num_factor
       << " num_triangulated " << num_triangulated
       << " num_ridx " << num_ridx
       << std::endl
       ;

    int total = 0 ;
    int remainder = 0 ;

    for(int i=0 ; i < num_ridx ; i++)   // NB num_factor+1 : remainder in i=0
    {
        int q_ridx = i ;
        std::vector<int> nidxs ;
        get_repeat_nidx(nidxs, q_ridx );

        int num_nodes = nidxs.size() ;
        if(q_ridx == 0) remainder = num_nodes ;

        char ridx_type = get_ridx_type(q_ridx);

        total += num_nodes ;
        ss
            << " q_ridx " << std::setw(3) << q_ridx
            << " ridx_type " << std::setw(1) << ridx_type
            << " num_nodes " << std::setw(8) << num_nodes
            << std::endl
            ;
    }

    ss
        << std::setw(30) << " total     "
        << std::setw(8)  << total
        << std::endl
        << std::setw(30) << " remainder "
        << std::setw(8)  << remainder
        << std::endl
        << std::setw(30) << " total - remainder "
        << std::setw(8)  << (total - remainder)
        << std::endl
        ;

    std::string str = ss.str();
    return str ;
}


/**
desc_NRT
---------

Provides intelligible dumping of the lvid solids from nds/rem/tri snode vectors
in a way that is useful even with many thousands of nodes. This works by
creating a presenting a unique lvid table using s_unique.h functionality.

**/

inline std::string stree::desc_NRT() const
{
    std::stringstream ss ;
    ss << desc_nds();
    ss << desc_rem();
    ss << desc_tri();
    std::string str = ss.str();
    return str ;
}

inline std::string stree::desc_nds() const { return desc_NRT('N'); }
inline std::string stree::desc_rem() const { return desc_NRT('R'); }
inline std::string stree::desc_tri() const { return desc_NRT('T'); }

inline std::string stree::desc_NRT(char NRT) const
{
    const std::vector<snode>* vec = get_node_vector(NRT);
    const char* nam               = get_node_vector_name(NRT);

    // collect lvid from the snode vector
    std::vector<int> vec_lvid ;
    for(int i=0 ; i < int(vec->size()) ; i++) vec_lvid.push_back( (*vec)[i].lvid );

    std::stringstream ss ;
    ss
        << "[stree::desc_NRT." << NRT << " " << ( nam ? nam : "-" ) << "\n"
        << " vec.size " << vec->size() << "\n"
        << desc_lvid_unique(vec_lvid)
        << "]stree::desc_NRT." << NRT << " " << ( nam ? nam : "-" ) << "\n"
        ;
    std::string str = ss.str();
    return str ;
}





inline void stree::count_repeat_index( std::map<size_t,size_t>& m, char NRT ) const
{
    const std::vector<snode>* vec = get_node_vector(NRT);
    for(size_t i=0 ; i < vec->size() ; i++)
    {
        const snode& node = (*vec)[i];
        m[node.repeat_index] += 1 ;
    }
}

inline std::string stree::desc_repeat_index() const
{
    size_t N0_0 = get_repeat_index_zero_count();

    size_t N_tot(0);
    size_t R_tot(0);
    size_t T_tot(0);

    size_t N0(0);
    size_t R0(0);
    size_t T0(0);

    std::stringstream ss ;
    ss << "[stree::desc_repeat_index (NB total snode counts, often more than instance counts for each ridx)\n" ;
    ss << desc_repeat_index('N', &N_tot, &N0) ;
    ss << desc_repeat_index('R', &R_tot, &R0) ;
    ss << desc_repeat_index('T', &T_tot, &T0) ;

    bool R0_expect = R_tot == R0 ;
    bool T0_expect = T_tot == T0 ;
    bool N0_expect = R_tot + T_tot == N0 ;
    bool N0_0_expect = N0 == N0_0 ;

    ss
       << " N_tot " << std::setw(10) << N_tot
       << " N0 " << std::setw(10) << N0
       << " N0_0 " << std::setw(10) << N0_0
       << " (R_tot + T_tot) " << std::setw(10) << (R_tot + T_tot)
       << " N0_expect " << ( N0_expect ? "YES" : "NO " )
       << " N0_0_expect " << ( N0_0_expect ? "YES" : "NO " )
       << "\n"
       << " R_tot " << std::setw(10) << R_tot
       << " R0 " << std::setw(10) << R0
       << " R0_expect " << ( R0_expect ? "YES" : "NO " )
       << "\n"
       << " T_tot " << std::setw(10) << T_tot
       << " T0 " << std::setw(10) << T0
       << " T0_expect " << ( T0_expect ? "YES" : "NO " )
       << "\n"
       ;

    ss << "]stree::desc_repeat_index\n" ;
    std::string str = ss.str();
    return str ;
}
inline std::string stree::desc_repeat_index(char NRT, size_t* _tot, size_t* _num0 ) const
{
    std::map<size_t,size_t> m = {} ;
    count_repeat_index(m, NRT);
    const char* nam  = get_node_vector_name(NRT);

    std::stringstream ss ;
    ss << "[stree::desc_repeat_index " << NRT << "[" << nam << "]\n" ;
    size_t tot = 0 ;
    for (auto const& [key, val] : m)
    {
        ss << std::setw(4) << key << " : "  << std::setw(10) << val << "\n" ;
        tot += val ;
        if(key == 0 && _num0 ) *_num0 = val ;
    }
    ss << std::setw(4) << "TOT:" << " : " << std::setw(10) <<  tot << "\n" ;
    ss << "]stree::desc_repeat_index " << NRT << "[" << nam << "]\n" ;
    std::string str = ss.str();

    if(_tot) *_tot = tot ;
    return str ;
}


inline size_t stree::get_repeat_index_zero_count() const
{
    size_t count = 0 ;
    for(size_t i=0 ; i < nds.size() ; i++) if(nds[i].repeat_index == 0) count += 1 ;
    return count ;
}

inline NPFold* stree::get_global_aabb() const
{
    std::vector<snode> gn ;
    get_global_nodes(gn);

    size_t num_gn = gn.size();

    enum { bb_nj = 6 };
    NP* bb = NP::Make<double>(num_gn,bb_nj) ;
    NP* ii = NP::Make<int>(   num_gn,snode::NV ) ;

    double* bb0 = bb->values<double>();
    int*    ii0 = ii->values<int>();

    for(size_t i=0 ; i < num_gn ; i++)
    {
        const snode& node = gn[i];
        const int* nn = node.cdata();
        get_prim_aabb( &bb0[bb_nj*i] , node, nullptr, nullptr );
        for(int k=0 ; k < snode::NV ; k++ ) ii0[snode::NV*i + k ] = nn[k] ;
    }

    NPFold* f = new NPFold ;
    f->add("bb", bb);
    f->add("ii", ii);
    return f ;
}

/**
stree::get_global_aabb_sibling_overlaps
-----------------------------------------

TEST=get_global_aabb_sibling_overlaps ~/o/sysrap/tests/stree_load_test.sh
TEST=get_global_aabb_sibling_overlaps ~/o/sysrap/tests/stree_load_test.sh pdb

**/


inline NPFold* stree::get_global_aabb_sibling_overlaps() const
{
    VND gnd ;
    get_global_nodes(gnd);
    size_t num_gnd = gnd.size();

    VBB gbb ;
    get_prim_aabb(gbb, gnd);
    [[maybe_unused]] size_t num_gbb = gbb.size();
    assert( num_gbb == num_gnd );

    std::cout << "[stree::get_global_aabb_sibling_overlaps num_gnd " << num_gnd << "\n" ;

    VBB vbb ;
    VND vnd ;

    size_t check = 0 ;

    for( size_t i = 0 ; i < num_gnd ; i++ )
    {
        const snode& a = gnd[i];
        BB& _a = gbb[i] ;

        for( size_t j = 0 ; j < num_gnd ; j++ )
        {
            if( j >= i ) continue ;

            const snode& b = gnd[j];

            bool same_parent = a.parent == b.parent ;
            if(!same_parent) continue ;

            [[maybe_unused]] bool same_depth = a.depth == b.depth ;
            assert(same_depth);

            check += 1 ;

            BB& _b = gbb[j] ;

            bool has_overlap = s_bb::HasOverlap<double>( _a.data(), _b.data() );

            if(has_overlap)
            {
                vnd.push_back(a);
                vnd.push_back(b);

                vbb.push_back(_a);
                vbb.push_back(_b);
            }
        }
    }

    std::cout << " check " << check << "\n" ;
    std::cout << " vnd " << vnd.size() << "\n" ;
    std::cout << " vbb " << vbb.size() << "\n" ;

    NPFold* f = new NPFold ;

    f->add("bb", NPX::ArrayFromVec<double,BB>(vbb, 6 ) );
    f->add("nn", NPX::ArrayFromVec<int,snode>(vnd, snode::NV) );

    f->add("gbb", NPX::ArrayFromVec<double,BB>(gbb, 6 ) );
    f->add("gnd", NPX::ArrayFromVec<int,snode>(gnd, snode::NV) );

    std::cout << "]stree::get_global_aabb_sibling_overlaps num_gnd " << num_gnd << "\n" ;

    return f ;
}



/**
stree::desc_node_ELVID
------------------------

Dump snode that have lvid solids with index listed in the ELVID comma delimited envvar, eg::

    TEST=desc_node_elvid ELVID=43,44,45,46,47,48 ~/o/sysrap/tests/stree_load_test.sh

**/

inline std::string stree::desc_node_ELVID() const {   return desc_node_elist("ELVID", nullptr); }
inline std::string stree::desc_node_ECOPYNO() const { return desc_node_elist("ECOPYNO", nullptr); }
inline std::string stree::desc_node_EBOUNDARY() const { return desc_node_elist("EBOUNDARY", nullptr); }

inline std::string stree::desc_node_elist(const char* etag, const char* fallback) const
{
    std::vector<int64_t>* elist = ssys::getenv_ParseInt64SpecList(etag, fallback) ;

    char NRT = 'N' ;
    const std::vector<snode>* vec = get_node_vector(NRT);
    const char* nam               = get_node_vector_name(NRT);

    const char* tag = etag && etag[0] == 'E' ? etag + 1 : nullptr ; // eg ELVID -> LVID
    int field_idx = snode_field::Idx(tag) ;

    std::stringstream ss ;

    ss << "[stree::desc_node_elist\n" ;
    ss << " etag " << ( etag ? etag : "-" ) << "\n" ;
    ss << " tag " << ( tag ? tag : "-" ) << "\n" ;
    ss << " field_idx " << field_idx << "\n" ;
    ss << " nam " << ( nam ? nam : "-" ) << "\n" ;
    ss << " elist " << ( elist ? "YES" : "NO " ) << "\n" ;

    int count = 0 ;
    if(elist && field_idx > -1)
    {

        for(int i=0 ; i < int(vec->size()) ; i++)
        {
            const snode& n = (*vec)[i] ;
            int64_t attrib = n.get_attrib(field_idx);
            bool listed = std::find(elist->begin(), elist->end(), attrib ) != elist->end() ;
            if(!listed) continue ;
            count += 1 ;
            ss << std::setw(7) << i << " : " << n.desc() << " tag " << ( tag ? tag : "-" ) << " listed " << ( listed ? "YES" : "NO " ) << "\n" ;
        }
    }
    ss << " count " << count << "\n" ;
    ss << "]stree::desc_node_elist\n" ;

    std::string str = ss.str();
    return str ;
}





/**
stree::add_inst
----------------

Canonically invoked from U4Tree::Create

1. lookup snode from nidx
2. encode snode identity info into transform fourth columns
3. collect transforms into inst, iinst vectors and nidx into inst_nidx

* NB restrict to 32 bit of identity info, so it survives narrowing

**/

inline void stree::add_inst(
    glm::tmat4x4<double>& tr_m2w,
    glm::tmat4x4<double>& tr_w2m,
    int gas_idx,
    int nidx )
{
    assert( nidx > -1 && nidx < int(nds.size()) );
    const snode& nd = nds[nidx];    // structural volume node

    int ins_idx = int(inst.size()); // 0-based index follow sqat4.h::setIdentity

    glm::tvec4<int64_t> col3 ;   // formerly uint64_t

    col3.x = ins_idx ;            // formerly  +1
    col3.y = gas_idx ;            // formerly  +1
    col3.z = nd.sensor_id ;       // formerly ias_idx + 1 (which was always 1)
    col3.w = nd.sensor_index ;

    strid::Encode(tr_m2w, col3 );
    strid::Encode(tr_w2m, col3 );

    inst.push_back(tr_m2w);
    iinst.push_back(tr_w2m);

    inst_nidx.push_back(nidx);
}

inline void stree::add_inst_identity( int gas_idx, int nidx )
{
    glm::tmat4x4<double> tr_m2w(1.) ;
    glm::tmat4x4<double> tr_w2m(1.) ;

    add_inst(tr_m2w, tr_w2m, gas_idx, nidx );
}


/**
stree::add_inst
------------------

Canonically invoked from U4Tree::Create after stree::factorize


::

    In [7]: f.inst_f4[:,:,3].view(np.int32)
    Out[7]:
    array([[     0,      0,     -1,     -1],
           [     1,      1, 300000,  18116],
           [     2,      1, 300001,  18117],
           [     3,      1, 300002,  18118],
           [     4,      1, 300003,  18119],
           ...
           [ 48472,      9,      3,    499],
           [ 48473,      9,      0,    500],
           [ 48474,      9,      1,    501],
           [ 48475,      9,      2,    502],
           [ 48476,      9,      3,    503]], dtype=int32)

          # ins_idx, gas_idx,  sid    six

    In [8]: f.inst_f4.shape
    Out[8]: (48477, 4, 4)

    In [10]: f.inst_nidx
    Out[10]:
    array([     0, 279688, 279693, 279698, 279703, 279708, 279713, 279718, 279723, 279728, 279733, 279738, 279743, 279748, 279753, 279758, ...,  63638,  63768,  63898,  64028,  64159,  64289,  64419,
            64549,  64681,  64811,  64941,  65071,  65202,  65332,  65462,  65592], dtype=int32)

    In [11]: f.inst_nidx.shape
    Out[11]: (48477,)


Note that the inst gas are gauranteed to be
in contiguous tranches, so can just have instcount
and offsets to reference to relevant transforms.

::

    g = i[:,1,3].view(np.int64)

    In [27]: np.where( g == 0 )[0]
    Out[27]: array([0])

    In [28]: np.where( g == 1 )[0]
    Out[28]: array([    1,     2,     3, ..., 25598, 25599, 25600])

    In [29]: np.where( g == 2 )[0]
    Out[29]: array([25601, 25602, 25603, ..., 38213, 38214, 38215])

    In [30]: np.where( g == 3 )[0]
    Out[30]: array([38216, 38217, 38218, ..., 43210, 43211, 43212])

    In [31]: np.where( g == 4 )[0]
    Out[31]: array([43213, 43214, 43215, ..., 45610, 45611, 45612])


**/

inline void stree::add_inst()
{
    int ridx = 0 ;
    int nidx = 0 ;
    int num_inst = 1 ;
    int tot_inst = 0 ;

    add_inst_identity(ridx, nidx );   // global instance with identity transforms

    inst_info.push_back( {ridx,num_inst,tot_inst,0} );
    tot_inst += num_inst  ;


    glm::tmat4x4<double> tr_m2w(1.) ;
    glm::tmat4x4<double> tr_w2m(1.) ;

    unsigned num_factor = get_num_factor();
    for(int i=0 ; i < int(num_factor) ; i++)
    {
        std::vector<int> nodes ;
        get_factor_nodes(nodes, i);

        num_inst = nodes.size();
        ridx = i + 1 ;       // 0 is the global instance, so need this + 1

        if(level > 1) std::cout
            << "stree::add_inst.num_factor "
            << " i " << std::setw(3) << i
            << " ridx(gas_idx) " << std::setw(3) << ridx
            << " num_inst " << std::setw(7) << num_inst
            << std::endl
            ;

        inst_info.push_back( {ridx,num_inst,tot_inst,0} );
        tot_inst += num_inst ;

        for(int j=0 ; j < num_inst ; j++)
        {
            nidx = nodes[j];

            bool local = false ;
            bool reverse = false ;
            std::ostream* out = nullptr ;
            VTR* t_stack = nullptr ;

            get_node_product( tr_m2w, tr_w2m, nidx, local, reverse, out, t_stack  );

            add_inst(tr_m2w, tr_w2m, ridx, nidx );
        }
    }



    int num_tri = get_num_triangulated();
    assert( num_tri == 0 || num_tri == 1 );

    if(level > 1 ) std::cout
        << "stree::add_inst.num_tri "
        << " num_tri " << std::setw(7) << num_tri
        << std::endl
        ;

    if( num_tri == 1  )
    {
        const snode& tri0 = tri[0] ;

        ridx += 1 ;
        num_inst = 1 ;
        nidx = tri0.index  ; // ? node index of first of the triangulated volumes
        add_inst_identity( ridx, nidx );

        inst_info.push_back( {ridx,num_inst,tot_inst,0} );
        tot_inst += num_inst ;
    }

    narrow_inst();
}





inline void stree::narrow_inst()
{
    strid::Narrow( inst_f4,   inst );
    strid::Narrow( iinst_f4, iinst );
}

inline void stree::clear_inst()
{
    inst.clear();
    iinst.clear();
    inst_f4.clear();
    iinst_f4.clear();
}

inline std::string stree::desc_inst() const
{
    std::stringstream ss ;
    ss << "stree::desc_inst"
       << " inst " << inst.size()
       << " iinst " << iinst.size()
       << " inst_f4 " << inst_f4.size()
       << " iinst_f4 " << iinst_f4.size()
       ;
    std::string s = ss.str();
    return s ;
}


inline std::string stree::desc_inst_info() const
{
    std::stringstream ss ;
    ss << "[stree::desc_inst_info {ridx, inst_count, inst_offset, 0} " << std::endl ;
    int num_inst_info = inst_info.size();

    int tot_inst = 0 ;
    for(int i=0 ; i < num_inst_info ; i++)
    {
        const int4& info = inst_info[i] ;
        ss
           << "{"
           << std::setw(3) << info.x
           << ","
           << std::setw(7) << info.y
           << ","
           << std::setw(7) << info.z
           << ","
           << std::setw(3) << info.w
           << "}"
           << std::endl
           ;
        tot_inst += info.y ;
    }
    ss << "]stree::desc_inst_info tot_inst " <<  tot_inst << std::endl ;
    std::string str = ss.str();
    return str ;
}

inline std::string stree::desc_inst_info_check() const
{
    int num_gas  = inst_info.size();
    [[maybe_unused]] int num_inst = inst.size();
    int tot = 0 ;
    int tot_count = 0 ;
    for(int i=0 ; i < num_gas ; i++)
    {
        const int4&  _inst_info = inst_info[i] ;
        [[maybe_unused]] int ridx = _inst_info.x ;
        int count = _inst_info.y ;
        int offset = _inst_info.z ;

        tot_count += count ;

        assert( ridx == i );
        for(int j=0 ; j < count ; j++)
        {
            [[maybe_unused]] int idx = offset + j ;
            assert( idx < num_inst );
            assert( idx == tot );
            tot += 1 ;
        }
    }

    std::stringstream ss ;
    ss << "stree::desc_inst_info_check"
       << " tot_count " <<  tot_count
       << std::endl
       << " tot " << tot
       ;
    std::string str = ss.str();
    return str ;
}


/**
stree::find_inst_gas
----------------------

Uses inst_info to provide the instance index of the ordinal-th
instance for the gas_idx

**/

inline int stree::find_inst_gas( int q_gas_idx, int q_gas_ordinal ) const
{
    int num_gas  = inst_info.size();
    bool valid = q_gas_idx < num_gas ;
    if(!valid) return -2 ;

    const int4& _inst_info = inst_info[q_gas_idx] ;

    [[maybe_unused]] int ridx = _inst_info.x ;
    int count = _inst_info.y ;
    int offset = _inst_info.z ;

    assert( ridx == q_gas_idx );

    if( q_gas_ordinal < 0 ) q_gas_ordinal += count ;
    int inst_idx = q_gas_ordinal < count ? offset + q_gas_ordinal : -1 ;
    int num_inst = inst.size();
    return inst_idx < num_inst ? inst_idx : -3  ;
}

inline int stree::find_inst_gas_slowly( int q_gas_idx, int q_gas_ordinal ) const
{
    std::vector<int> v_inst_idx ;
    find_inst_gas_slowly_( v_inst_idx, q_gas_idx );
    int num = v_inst_idx.size() ;
    if( q_gas_ordinal < 0 ) q_gas_ordinal += num ;
    int inst_idx = q_gas_ordinal > -1 && q_gas_ordinal < num ? v_inst_idx[q_gas_ordinal] : -1 ;

    bool dump = false ;
    if(dump && q_gas_idx == 0 ) std::cout
        << "stree::find_inst_gas_slowly"
        << " q_gas_idx " << q_gas_idx
        << " q_gas_ordinal " << q_gas_ordinal
        << " v_inst_idx.size " << v_inst_idx.size()
        << " inst_idx " << inst_idx
        << std::endl
        ;

    return inst_idx ;
}

inline void stree::find_inst_gas_slowly_( std::vector<int>& v_inst_idx , int q_gas_idx ) const
{
    int num_inst = inst.size();
    glm::tvec4<int64_t> col3 ;
    for(int i=0 ; i < num_inst ; i++)
    {
        const glm::tmat4x4<double>& tr_m2w = inst[i] ;
        strid::Decode(tr_m2w, col3 );
        int inst_idx = col3.x ;
        int gas_idx = col3.y ;
        assert( inst_idx == i );
        if( gas_idx == q_gas_idx ) v_inst_idx.push_back(inst_idx) ;
    }
}




inline int stree::get_inst_identity( glm::tvec4<int64_t>& col3, int ii ) const
{
    const glm::tmat4x4<double>* tr = get_inst(ii) ;
    if(!tr) return 1 ;
    strid::Decode( *tr, col3 );
    return 0 ;
}
inline int stree::get_inst_identity( int& inst_idx, int& gas_idx, int& sensor_identifier, int& sensor_index, int ii ) const
{
    glm::tvec4<int64_t> col3 = {} ;
    int rc = get_inst_identity( col3, ii );
    inst_idx = col3.x ;
    gas_idx = col3.y ;
    sensor_identifier = col3.z ;
    sensor_index = col3.w ;
    return rc ;
}


inline const glm::tmat4x4<double>* stree::get_inst(int idx) const
{
    return idx > -1 && idx < int(inst.size()) ? &inst[idx] : nullptr ;
}
inline const glm::tmat4x4<double>* stree::get_iinst(int idx) const
{
    return idx > -1 && idx < int(iinst.size()) ? &iinst[idx] : nullptr ;
}

inline const glm::tmat4x4<float>* stree::get_inst_f4(int idx) const
{
    return idx > -1 && idx < int(inst_f4.size()) ? &inst_f4[idx] : nullptr ;
}
inline const glm::tmat4x4<float>* stree::get_iinst_f4(int idx) const
{
    return idx > -1 && idx < int(iinst_f4.size()) ? &iinst_f4[idx] : nullptr ;
}



/**
stree::get_mtindex_range
--------------------------

As the 0-based G4Material index is a creation index and not all
created G4Material may be be in active use there can
be gaps in the range of this origin material index.

**/

inline void stree::get_mtindex_range(int& mn, int& mx ) const
{
    mn = std::numeric_limits<int>::max() ;
    mx = 0 ;
    for(unsigned i=0 ; i < mtindex.size() ; i++)
    {
        int mtidx = mtindex[i] ;
        if(mtidx > mx) mx = mtidx ;
        if(mtidx < mn) mn = mtidx ;
    }
}

inline std::string stree::desc_mt() const
{
    int mn, mx ;
    get_mtindex_range( mn, mx);
    std::stringstream ss ;
    ss << "stree::desc_mt"
       << " mtname " << mtname.size()
       << " mtname_no_rindex " << mtname_no_rindex.size()
       << " mtindex " << mtindex.size()
       << " mtline " << mtline.size()
       << " mtindex.mn " << mn
       << " mtindex.mx " << mx
       << std::endl
       ;

    // populate mtline with SBnd::FillMaterialLine after have bndnames

    bool with_mtline = mtline.size() > 0 ;
    assert( mtname.size() == mtindex.size() );
    unsigned num_mt = mtname.size();

    if(with_mtline) assert( mtline.size() == num_mt );

    for(unsigned i=0 ; i < num_mt ; i++)
    {
        const char* mtn = mtname[i].c_str();
        int         mtidx = mtindex[i];
        int         mtlin = with_mtline ? mtline[i] : -1 ;
        ss
            << " i " << std::setw(3) << i
            << " mtindex " << std::setw(3) << mtidx
            << " mtline " << std::setw(3)  << mtlin
            << " mtname " << mtn
            << std::endl
            ;
    }

    std::string str = ss.str();
    return str ;
}

/**
stree::desc_bd
----------------

**/

inline std::string stree::desc_bd() const
{
    std::stringstream ss ;
    ss << "stree::desc_bd"
       << " vbd.size " << vbd.size()
       << " bdname.size " << bdname.size()
       << std::endl
       ;

    assert( vbd.size() == bdname.size() );

    int num_bd = vbd.size() ;
    for(int i=0 ; i < num_bd ; i++)
    {
        const std::string& bdn = bdname[i] ;
        const int4& bd_ = vbd[i] ;
        ss << std::setw(4) << i
           << "("
           << std::setw(3) << bd_.x
           << " "
           << std::setw(3) << bd_.y
           << " "
           << std::setw(3) << bd_.z
           << " "
           << std::setw(3) << bd_.w
           << ") "
           << bdn
           << std::endl
           ;
    }
    std::string str = ss.str();
    return str ;
}





/**
stree::add_material
----------------------

Canonically called from U4Tree::initMaterials_r/U4Tree::initMaterial

g4index is the Geant4 creation index obtained from G4Material::GetIndex

Note that not all G4Material are added, only G4Material that are
referenced from G4LogicalVolume are added,
so the g4index might not match the idx from mtname.

**/

inline int stree::add_material( const char* name, unsigned g4index )
{
    int idx = mtname.size() ;
    mtname.push_back(name);
    mtindex.push_back(g4index);
    // assert( idx == g4index );   NOT FULFILLED
    return idx ;
}
inline int stree::num_material() const
{
    return mtname.size();
}

/**
stree::add_extra_surface
-------------------------

If the name is already present in the suname list
just returns the 0-based index otherwise add to suname
and return the new index.

**/

inline int stree::add_extra_surface( const char* name )
{
    int idx = -1 ;
    int prior = stree::GetValueIndex<std::string>( suname, name ) ;
    if(prior > -1)
    {
        idx = prior ;
    }
    else   // new surface name
    {
        idx = suname.size() ;
        suname.push_back(name) ;
        //suindex.push_back(idx);
        int idx2 = stree::GetValueIndex<std::string>( suname, name ) ;
        bool idx_expect = idx2 == idx ;
        assert( idx_expect );
        if(!idx_expect) std::raise(SIGINT);
    }
    return idx ;
}


inline int stree::add_extra_surface(const std::vector<std::string>& names  )
{
    int idx = -1 ;
    for(unsigned i=0 ; i < names.size() ; i++)
    {
        const char* surname = names[i].c_str() ;
        idx = add_extra_surface( surname );
    }
    return idx ;
}


inline int stree::get_surface( const char* name ) const
{
    return stree::GetValueIndex<std::string>(suname, name ) ;
}
inline int stree::num_surface() const
{
    return suname.size();
}




/**
stree::add_surface_implicit
----------------------------

Used from U4TreeBorder::get_implicit_idx

THIS FORMERLY RETURNED THE IMPLICIT_IDX,
NOW RETURNING THE STANDARD SURFACE IDX

**/


inline int stree::add_surface_implicit( const char* name )
{
    int idx = add_extra_surface(name);

    int implicit_idx = stree::GetValueIndex<std::string>( implicit, name ) ;
    if(implicit_idx == -1)  // new implicit
    {
        implicit.push_back(name) ;
        implicit_idx = stree::GetValueIndex<std::string>( implicit, name ) ;
        assert( implicit_idx > -1 );
        assert( idx == num_surface_standard() + implicit_idx ) ;
    }

    return idx ;
}


inline int stree::get_surface_implicit( const char* name ) const
{
    return stree::GetValueIndex<std::string>(implicit, name ) ;
}
inline int stree::num_surface_implicit() const
{
    return implicit.size();
}
inline int stree::num_surface_standard() const
{
    return num_surface() - num_surface_implicit() ;
}







inline int stree::add_boundary( const int4& bd_ )
{
    int boundary = GetValueIndex<int4>( vbd, bd_ ) ;
    if(boundary == -1)  // new boundary
    {
        int num_bd_check = vbd.size();
        std::string bdn = get_boundary_name(bd_,'/') ;
        vbd.push_back(bd_) ;
        bdname.push_back(bdn.c_str()) ;
        boundary = GetValueIndex<int4>( vbd, bd_ ) ;
        bool boundary_expect = num_bd_check == boundary ;
        assert( boundary_expect );
        if(!boundary_expect) std::raise(SIGINT);
    }
    return boundary ;
}


inline const char* stree::get_material_name( int idx ) const
{
    return snam::get(mtname, idx) ;
}
inline const char* stree::get_surface_name( int idx ) const
{
    return snam::get(suname, idx) ;
}
inline std::string stree::get_boundary_name( const int4& bd_, char delim ) const
{
    const char* omat = get_material_name( bd_.x );
    const char* osur = get_surface_name(  bd_.y );
    const char* isur = get_surface_name(  bd_.z );
    const char* imat = get_material_name( bd_.w );

    assert( omat );
    assert( imat );

    std::stringstream ss ;
    ss
       << omat
       << delim
       << ( osur ? osur : "" )
       << delim
       << ( isur ? isur : "" )
       << delim
       << imat
       ;

    std::string str = ss.str();
    return str ;
}



/**
stree::get_surface_subfold
---------------------------

Note that implicit and perfect names will be found
in the suname vector but there is no corresponding
subfold for them, hence no metadata.

**/
inline NPFold* stree::get_surface_subfold(int idx) const
{
    const char* sn = get_surface_name(idx);
    assert(sn) ;
    NPFold* sub = surface->get_subfold(sn) ;
    return sub ;
}

/**
stree::initStandard
----------------------

Called from U4Tree::initStandard after most of
the conversion is done with mat and sur arrays prepared.

**/

inline void stree::initStandard()
{
    standard->deferred_init( vbd, bdname, suname, surface );

    init_material_mapping() ;
}


/**
stree::init_material_mapping
-------------------------------

Formerly similar to this was done by stree::import_bnd
but need the material map for live geometry running,
so repositioned to being invoked from stree::initStandard

**/


inline void stree::init_material_mapping()
{
    assert( mtline.size() == 0 );
    assert( mtname.size() == mtindex.size() );

    // for each mtname use bnd->names to fill the mtline vector
    SBnd::FillMaterialLine( mtline, mtindex, mtname, bdname );

    // fill (int,int) map from the mtline and mtindex vectors
    init_mtindex_to_mtline() ;

    if(ssys::getenvbool(_init_material_mapping_DUMP)) std::cerr
        << "stree::init_material_mapping"
        << " [" << _init_material_mapping_DUMP <<  "] "
        << " desc_mt "
        << std::endl
        << desc_mt()
        << std::endl
        ;
}





/**
stree::import_bnd
-------------------

Moved from SSim::import_bnd

The mtname and mtindex are populated by stree::add_material,
beyond those just need the bnd names to determine the
mtline and the map.


inline void stree::import_bnd(const NP* bnd)
{
    assert(bnd) ;
    const std::vector<std::string>& bnames = bnd->names ;

    assert( mtline.size() == 0 );
    assert( mtname.size() == mtindex.size() );

    // for each mtname use bnd->names to fill the mtline vector
    SBnd::FillMaterialLine( mtline, mtindex, mtname, bnames );

    // fill (int,int) map from the mtline and mtindex vectors
    init_mtindex_to_mtline() ;

    if( level > 1 ) std::cerr
        << "stree::import_bnd"
        << " level > 1 [" << level << "]"
        << " bnd " << bnd->sstr()
        << " desc_mt "
        << std::endl
        << desc_mt()
        << std::endl
        ;
}

**/




/**
stree::init_mtindex_to_mtline
------------------------------

SUSPECT THIS IS ONLY CALLED ON LOADING : NOT
ON CREATION : CAUSING CERENKOV MTLINE ISSUE

Canonically invoked from SSim::import_bnd/SBnd::FillMaterialLine following
live creation or from stree::load_ when loading a persisted stree.

TODO: suspect this complication can be avoided using NPX.h load/save of maps ?
**/

inline void stree::init_mtindex_to_mtline()
{
    bool consistent = mtindex.size() == mtline.size() ;
    if(!consistent) std::cerr
        << "stree::init_mtindex_to_mtline"
        << " mtindex.size " << mtindex.size()
        << " mtline.size " << mtline.size()
        << " : must use SBnd::FillMaterialLine once have bnd specs"
        << std::endl
        ;

    assert(consistent);
    for(unsigned i=0 ; i < mtindex.size() ; i++) mtindex_to_mtline[mtindex[i]] = mtline[i] ;
}

inline int stree::lookup_mtline( int mtindex ) const
{
    return mtindex_to_mtline.count(mtindex) == 0 ? -1 :  mtindex_to_mtline.at(mtindex) ;
}


/**
stree::populate_prim_nidx
----------------------------

nidx
   index into the full flattened tree of volumes, for JUNO 0->~400k

prim
   index into CSGPrim array (aka globalPrimIdx), for JUNO 0->~4k
   which is greatly reduced compared to the full tree due to the factorization
   that avoids repetition of same shape volumes

prim_nidx
   array of *nidx* indices for each implicit *prim* index of that array.
   This *prim* indices to be converted into *nidx*.
   For instanced volumes the first *nidx* is returned, for global volumes
   the relationship is 1:1 making prim_nidx more useful


How are stree.h/nidx related to CSGFoundry/globalPrimIdx
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This method used a "faux_import" technique to arrive at the "globalPrimIdx" using
a stripped down form of CSGImport::importSolid within stree that establish
the correspondence between nidx and globalPrimIdx
Every nidx will have a single globalPrimIdx but the relationship is not 1:1
multiple nidx will have the same globalPrimIdx due to instancing.

HMM this approach provides way to go from globalPrimIdx to nidx,
but not the general case of the reverse for instanced nodes.
That might not matter as the main usefulness of globalPrimIdx
is for the global geometry. Instanced geometry is best
identified with the instance index.


globalPrimIdx
~~~~~~~~~~~~~~~

cx/cxt_min.py simtrace intersect point clouds are labelled with globalPrimIdx::

    277     _ii = ust[:,3,3].view(np.int32)   ## instanceIndex
    278     _gp_bn = ust[:,2,3].view(np.int32)    ## simtrace intersect boundary indices
    279     _gp = _gp_bn >> 16      ## globalPrimIdx
    280     _bn = _gp_bn & 0xffff   ## boundary

that ust[:,2,3] is written GPU side by sevent::add_simtrace pulling from (quad2)prd::

     a.q2.u.w = prd->globalPrimIdx_boundary() ;

The globalPrimIdx is pulled from the geometry on intersection CSGOptiX7.cu::

    882     HitGroupData* hg  = (HitGroupData*)optixGetSbtDataPointer();
    883     int nodeOffset = hg->prim.nodeOffset ;
    884     int globalPrimIdx = hg->prim.globalPrimIdx ;

Geometry is labelled with the globalPrimIdx by SBT from the CSGPrim::

    1198 void SBT::setPrimData( CustomPrim& cp, const CSGPrim* prim )
    1199 {
    1200     cp.numNode = prim->numNode();
    1201     cp.nodeOffset = prim->nodeOffset();
    1202     cp.globalPrimIdx = prim->globalPrimIdx();
    1203 }

The globalPrimIdx is minted by the addition of CSGPrim to the geometry with the below making it a
0-based idx of CSGPrim creation done compound-solid by compound solid::

    2220 CSGPrim* CSGFoundry::addPrim(int num_node, int nodeOffset_ )
    2221 {
    2222     LOG_IF(fatal, !last_added_solid) << "must addSolid prior to addPrim" ;
    2223     assert( last_added_solid );
    2224
    2225     unsigned primOffset = last_added_solid->primOffset ;
    2226     unsigned numPrim    = last_added_solid->numPrim ;
    2227
    2228     unsigned globalPrimIdx = prim.size();


**/

inline void stree::populate_prim_nidx()
{
    if(level > 0) std::cout << "[stree::populate_prim_nidx\n" ;
    faux_importSolid();
    if(level > 0) std::cout << "]stree::populate_prim_nidx\n" ;
}

inline void stree::faux_importSolid()
{
    // follow the pattern of CSGImport::importSolid
    int num_ridx = get_num_ridx() ;
    for(int ridx=0 ; ridx < num_ridx ; ridx++)
    {
        char ridx_type = get_ridx_type(ridx) ;
        switch(ridx_type)
        {
            case 'R': faux_importSolidGlobal( ridx, ridx_type ) ; break ;   // remainder
            case 'T': faux_importSolidGlobal( ridx, ridx_type ) ; break ;   // triangulate
            case 'F': faux_importSolidFactor( ridx, ridx_type ) ; break ;   // factor
        }
    }
}
inline void stree::faux_importSolidGlobal(int ridx, char ridx_type )
{
    assert( ridx_type == 'R' || ridx_type == 'T' );  // remainder or triangulate
    const std::vector<snode>* src = get_node_vector(ridx_type) ;
    assert( src );
    int num_src = src->size() ;

    for(int i=0 ; i < num_src ; i++)
    {
        int primIdx = i ;  // primIdx within the CSGSolid
        const snode& node = (*src)[primIdx] ;
        [[maybe_unused]] int globalPrimIdx = faux_importPrim( primIdx, node ) ;
        assert( globalPrimIdx >= 0 );
    }
}


inline void stree::faux_importSolidFactor(int ridx, char ridx_type )
{
    assert( ridx > 0 );
    assert( ridx_type == 'F' );

    int  num_rem = get_num_remainder() ;
    assert( num_rem == 1 ) ;  // YEP: always one

    int num_factor = factor.size() ;
    assert( ridx - num_rem < num_factor );

    const sfactor& sf = factor[ridx-num_rem] ;
    int subtree = sf.subtree ;  // number of prim within the compound solid


    int q_repeat_index = ridx ;
    int q_repeat_ordinal = 0 ;   // just first repeat

    std::vector<snode> nodes ;
    get_repeat_node(nodes, q_repeat_index, q_repeat_ordinal) ;

    if(level > 1) std::cout
        << " stree::faux_importSolidFactor "
        << " ridx " << ridx
        << " ridx_type " << ridx_type
        << " num_rem " << num_rem
        << " num_factor " << num_factor
        << " nodes.size " << nodes.size()
        << " subtree " << subtree
        << "\n"
        ;

    assert( subtree == int(nodes.size()) );

    for(int i=0 ; i < subtree ; i++)
    {
        int primIdx = i ;  // primIdx within the CSGSolid
        const snode& node = nodes[primIdx] ;   // structural node
        [[maybe_unused]] int globalPrimIdx = faux_importPrim( primIdx, node );
        assert( globalPrimIdx >= 0 );
    }
}

inline int stree::faux_importPrim(int primIdx, const snode& node )
{
    int globalPrimIdx = prim_nidx.size();
    int nidx = node.index ;
    const char* prn = soname[node.lvid].c_str();

    if(level > 2) std::cout
        << "stree::faux_importPrim"
        << " primIdx " << std::setw(4) << primIdx
        << " globalPrimIdx " << std::setw(6) << globalPrimIdx
        << " nidx " << std::setw(8) << nidx
        << " prn(=soname[node.lvid]) " << prn
        << "\n"
        ;

    prim_nidx.push_back(nidx);
    prname.push_back(prn);
    return globalPrimIdx ;
}


inline const char* stree::get_prname(int globalPrimIdx) const
{
    return globalPrimIdx < int(prname.size()) ? prname[globalPrimIdx].c_str() : nullptr ;
}


/**
stree::search_prim_for_nidx_first
---------------------------------

Only expected to give globalPrimIdx for global or first instance nidx,
for the rest of the repeated nidx will give -1

**/

inline int stree::search_prim_for_nidx_first(int nidx) const
{
    size_t gpi = std::distance( prim_nidx.begin(), std::find(prim_nidx.begin(), prim_nidx.end(), nidx ));
    return gpi < prim_nidx.size() ? int(gpi) : -1  ;
}


/**
stree::populate_nidx_prim  WIP : needs shakedown on full geometry
-------------------------------------------------------------------

Needs to be called after populate_prim_nidx

* For every tree node *nidx* find the prim idx
* implicit assumption that the same prim type does not
  occur across multiple ridx : that allows simple modulo approach


For each ridx:

1. get first nodes with q_repeat_index
2. get all nodes with q_repeat_index


::

    In [4]: np.where( f.nidx_prim == -1 )
    Out[4]: (array([], dtype=int64), array([], dtype=int64))

    In [5]: f.nidx_prim
    Out[5]:
    array([[   0],
           [   1],
           [   2],
           [   3],
           [   4],
           ...,
           [3103],
           [3100],
           [3101],
           [3102],
           [3103]], shape=(386577, 1), dtype=int32)

    In [7]: tab = np.c_[np.unique(f.nidx_prim, return_counts=True)]

    In [9]: tab[tab[:,1]>500]
    Out[9]:
    array([[ 3070, 25600],
           [ 3071, 25600],
           [ 3072, 25600],
           [ 3073, 25600],
           [ 3074, 25600],
           [ 3075, 12657],

**/


inline void stree::populate_nidx_prim()
{
    if(level > 0) std::cout << "[stree::populate_nidx_prim\n" ;

    int num_nd = nds.size();
    nidx_prim.resize(num_nd);
    std::fill( nidx_prim.begin(), nidx_prim.end(), -1 );

    int num_ridx = get_num_ridx() ;
    for(int ridx=0 ; ridx < num_ridx ; ridx++)
    {
        //char ridx_type = get_ridx_type(ridx) ;
        int q_repeat_index = ridx ;

        std::vector<snode> nodes_first ;
        std::vector<snode> nodes_all ;

        get_repeat_node(nodes_first, q_repeat_index,  0) ; //  0:first
        get_repeat_node(nodes_all,   q_repeat_index, -2) ; // -2:all

        int num_nodes_first = nodes_first.size();
        int num_nodes_all = nodes_all.size();

        // first repeat nodes should all have corresponding prim
        std::vector<int> gpi_first(num_nodes_first);
        for(int i=0 ; i < num_nodes_first ; i++)
        {
            int gpi = search_prim_for_nidx_first(nodes_first[i].index);
            assert( gpi > -1 );
            gpi_first[i] = gpi ;
        }

        int num_repeat = num_nodes_first > 0 ? num_nodes_all/num_nodes_first : 0  ;
        int all_modulo_first =  num_nodes_first > 0 ? num_nodes_all % num_nodes_first : -1 ;

        // hmm can getting the nodes in regular pattern be relied on
        // if so can use that pattern to pass the prim
        // from the first to all the repeats

        if(level > 1) std::cout
            << "-stree::populate_nidx_prim"
            << " ridx " << std::setw(2) << ridx
            << " num_nodes_first " << std::setw(8) << num_nodes_first
            << " num_nodes_all " << std::setw(8) << num_nodes_all
            << " num_repeat " << std::setw(6) << num_repeat
            << " all_modulo_first " << std::setw(5) << all_modulo_first
            << "\n"
            ;

        if(num_nodes_first == 0)
        {
            for(int i=0 ; i < num_nodes_all ; i++)
            {
                int nidx = nodes_all[i].index ;
                int gpi = search_prim_for_nidx_first(nidx);
                nidx_prim[nidx] = gpi ;
            }
        }
        else if(num_nodes_first > 0)
        {
            for(int j=0 ; j < num_nodes_all ; j++)
            {
                int i = j % num_nodes_first ;  // maybe ?
                int gpi0 = gpi_first[i] ;
                int nidx = nodes_all[j].index ;
                nidx_prim[nidx] = gpi0 ;
            }
        }
    }
    if(level > 0) std::cout << "]stree::populate_nidx_prim\n" ;
}


inline void stree::check_nidx_prim() const
{
    if(level > 0) std::cout << "[stree::check_nidx_prim\n" ;
    int num_nd = nds.size();
    [[maybe_unused]] int num_nidx_prim = nidx_prim.size();
    assert( num_nd == num_nidx_prim );

    for(int nidx=0 ; nidx < num_nd ; nidx++)
    {
        int gpi = nidx_prim[nidx] ;
        bool dump = level > 2 || gpi < 0 ;
        if(dump) std::cout
            << "-stree::check_nidx_prim"
            << " nidx " << std::setw(8) << nidx
            << " gpi(=nidx_prim[nidx]) " << std::setw(5) << gpi
            << "\n"
           ;
        assert(gpi > -1);
    }
    if(level > 0) std::cout << "]stree::check_nidx_prim\n" ;
}


/**
stree::get_prim_for_nidx
---------------------------------

Expected to give globalPrimIdx for all nidx,
never giving -1 for valid nidx.

**/

inline int stree::get_prim_for_nidx(int nidx) const
{
    return nidx < int(nidx_prim.size()) ? nidx_prim[nidx] : -1 ;
}

/**
stree::get_nidx_for_prim
-------------------------

Expected to give nidx for all prim (aka globalPrimIdx)
never giving -1 for valid prim.

BUT: for nodes that are instanced many nidx share the same prim
so this will provide the first nidx with the query prim.

For global volumes the relationship between nidx and prim is 1:1
for some prim and not for others.


**/

inline int stree::get_nidx_for_prim(int prim) const
{
    return prim < int(prim_nidx.size()) ? prim_nidx[prim] : -1 ;
}






inline std::string stree::desc_prim() const
{
    int num_pr = prim_nidx.size();
    std::stringstream ss ;
    ss << "[stree::desc_prim num_pr " << num_pr << "\n" ;
    for(int prim=0 ; prim < num_pr ; prim++) ss << desc_prim(prim) << "\n" ;
    ss << "]stree::desc_prim num_pr " << num_pr << "\n" ;
    std::string str = ss.str() ;
    return str ;
}

inline std::string stree::desc_prim(int prim) const
{
    int nidx = get_nidx_for_prim(prim);
    const snode* nd = get_node( nidx );
    assert( nd );

    std::stringstream ss ;
    ss
         << " pr " << std::setw(5) << prim
         << " nx " << std::setw(7) << nidx
         << " nd [" << nd->desc() << "]"
         ;

    std::string str = ss.str() ;
    return str ;
}




/**
stree::localize_photon_inplace
--------------------------------

Argument photon is assumed to be a copy of a global frame photon.
This method transforms pos, mom, pol according to the transform
looked up from the iindex.

similar to SEvt::getLocalHit

**/


inline void stree::localize_photon_inplace( sphoton& p ) const
{
    unsigned iindex   = p.iindex() ;
    assert( iindex != 0xffffffffu );
    const glm::tmat4x4<double>* tr = get_iinst(iindex) ;
    assert( tr );

    bool normalize = true ;
    p.transform( *tr, normalize );   // inplace transforms l (pos, mom, pol) into local frame

#ifdef NDEBUG
#else
    unsigned sensor_identifier = p.pmtid() ;

    glm::tvec4<int64_t> col3 = {} ;
    strid::Decode( *tr, col3 );

    sphit ht = {};
    ht.iindex            = col3[0] ;
    ht.sensor_identifier = col3[2] ;
    ht.sensor_index      = col3[3] ;

    assert( ht.iindex == iindex );
    assert( ht.sensor_identifier == sensor_identifier );
#endif

}






/**
stree::localize_photon  (formerly localize_hit, but its more general than that)
---------------------------------------------------------------------------------

Canonically invoked from SEvt::save only when "hitlocal" save component is
configured via see SEventConfig::HitComp

Using the sphoton::iindex which should always be present for any real
simulation (missed intersects have no iindex, but that should not happen
with real geometry) lookup the transform allowing global coordinate pos, mom, pol
to be inplace transformed into the local frame of the geometry
of the part of the gometry that the photon last intersected.

Note that the corresponding strid::Encode into the transform
is done by the above stree::add_inst


TODO : multiple-photon localization optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

GPU hit merging increases the usefulness of grouped localization
as the hits will arrive sorted by (pmtid, timebucket) so in big events
there will be many contiguous hits that all need the same transform

sphoton::transform uses  Tran<double>::ApplyToFloat with count = 1, stride = 4*4
arguments suggesting it may be quite straightforward to implement more efficient
transformation just by finding the indices of transitions between pmtid

**/

inline NP* stree::localize_photon(const NP* photon, bool consistency_check ) const
{
    if(!photon) return nullptr ;
    assert( photon->has_shape( -1, 4, 4 ) );
    size_t num = photon->shape[0] ;

    NP* local_photon = photon->copy();
    sphoton* ll = (sphoton*)local_photon->bytes() ;

    for(size_t i=0 ; i < num ; i++)
    {
        sphoton& l = ll[i] ; // start with global frame fields
        localize_photon_inplace(l);
#ifdef NDEBUG
#else
        if(consistency_check) transform_consistency_check(l);
#endif
    }
    return local_photon ;
}

inline void stree::transform_consistency_check( const sphoton& l ) const
{
    unsigned iindex   = l.iindex() ;
    const glm::tmat4x4<double>* tr = get_iinst(iindex) ;
    unsigned identity = l.get_identity();
    bool not_a_sensor = identity == 0 ;
    unsigned sensor_identifier = identity - 1 ;

    glm::tvec4<int64_t> col3 = {} ;
    strid::Decode( *tr, col3 );

    sphit ht = {} ;
    ht.iindex            = col3[0] ;
    ht.sensor_identifier = col3[2] ;
    ht.sensor_index      = col3[3] ;

    bool match_iindex = ht.iindex == iindex ;
    bool match_ident = ht.sensor_identifier == sensor_identifier ;

    if(!match_iindex) std::cerr
        << "stree::transform_consistency_check"
        << " ht.iindex " << ht.iindex
        << " iindex " << iindex
        << " match_iindex " << ( match_iindex ? "YES" : "NO " )
        << "\n"
        ;

    if(!match_ident) std::cerr
        << "stree::transform_consistency_check"
        << " ht.sensor_identifier " << ht.sensor_identifier
        << " sensor_identifier " << sensor_identifier
        << " match_ident " << ( match_ident ? "YES" : "NO " )
        << " identity " << identity
        << " not_a_sensor " << ( not_a_sensor ? "YES" : "NO " )
        << "\n"
        ;

    assert( match_iindex );
    assert( match_ident  );
}



inline void stree::create_photonlite_from_photon( sphotonlite& lite, const sphoton& p ) const
{
    sphoton locp = p ;             // copy global frame input photon
    localize_photon_inplace(locp); // transform it to local frame using iindex

    lite.set_lpos( locp.get_cost(), locp.get_fphi() );
    lite.time = p.time ;
    lite.flagmask = p.flagmask ;
    lite.set_hitcount_identity( p.hitcount(), p.get_identity() );
}

inline NP* stree::create_photonlite_from_photon( const NP* photon ) const
{
    if(photon == nullptr) return nullptr ;

    size_t ni = photon->num_items();
    assert( photon->has_shape( ni, 4, 4));
    sphoton* pp = (sphoton*)photon->bytes();

    NP* photonlite = sphotonlite::zeros(ni);
    assert( photonlite->has_shape(ni, 4) );
    sphotonlite* ll = (sphotonlite*)photonlite->bytes();

    for(size_t i=0 ; i < ni ; i++)
    {
       const sphoton& p = pp[i];
       sphotonlite& l = ll[i];
       create_photonlite_from_photon( l, p );
    }
    return photonlite ;
}



