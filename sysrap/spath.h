#pragma once
/**
spath.h
=========

Q: Whats the difference between spath::ResolvePath and spath::Resolve ?
A: ResolvePath accepts only a single string element whereas Resolve accepts
   from 1 to 4 elements. Also ResolvePath is private, the public interface is Resolve

**/

#include <cassert>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sstream>
#include <fstream>
#include <vector>
#include <iostream>
#include <unistd.h>


#include "sproc.h"
#include "sdirectory.h"
#include "sstamp.h"

struct spath
{
    friend struct spath_test ;
    static constexpr const bool VERBOSE = false ;
    static constexpr const bool DUMP = false ;

private:
    static std::string _ResolvePath(const char* spec);
    static std::string _ResolvePathGeneralized(const char* spec_);


    static char* ResolvePath(const char* spec);
    static char* ResolvePathGeneralized(const char* spec);

    static char* DefaultTMP();
    static constexpr const char* _DefaultOutputDir = "$TMP/GEOM/$GEOM/$ExecutableName" ;

public:
    static char* DefaultOutputDir();
    static std::string DefaultOutputName(const char* stem, int index, const char* ext);
    static const char* DefaultOutputPath(const char* stem, int index, const char* ext, bool unique);


private:
    static char* ResolveToken(const char* token);
    static char* _ResolveToken(const char* token);
    static bool  IsTokenWithFallback(const char* token);
    static bool  IsToken(const char* token);
    static char* _ResolveTokenWithFallback(const char* token);

    template<typename ... Args>
    static std::string _Resolve(Args ... args );

public:
    template<typename ... Args>
    static const char* Resolve(Args ... args );


    static bool LooksUnresolved(  const char* path , const char* _path );
    static bool LooksUnresolved0( const char* path , const char* _path );
    static const char* ResolveTopLevel( const char* spec );
    static const char* ResolveWithSuffix( const char* spec, const char* suffix );
    static const char* ResolveWithSuffix( const char* spec, const char* extra, const char* suffix );


    static bool StartsWith( const char* s, const char* q);
    static bool EndsWith( const char* path, const char* q);
    static int SplitExt0(std::string& dir, std::string& stem, std::string& ext, const char* path );
    static int SplitExt(std::string& dir, std::string& stem, std::string& ext, const char* path );

private:
    template<typename ... Args>
    static std::string _Join( Args ... args_  );

    template<typename ... Args>
    static std::string _Check( char method, Args ... args_  );

    template<typename ... Args>
    static std::string _Name( Args ... args_  );

public:
    template<typename ... Args>
    static const char* Join( Args ... args );

    template<typename ... Args>
    static const char* Name( Args ... args );

    template<typename ... Args>
    static char* Name_( Args ... args );




    template<typename ... Args>
    static bool Exists( Args ... args );


    static bool LooksLikePath(const char* arg);
    static const char* Dirname(const char* path);
    static const char* Basename(const char* path);

    static int Remove(const char* path_);

    static const char* SearchDirUpTreeWithFile( const char* startdir, const char* relf );

    static bool Read( std::string& str , const char* path );
    static bool Read( std::vector<char>&, const char* path );


    static bool Write(const char* txt, const char* base, const char* name );
    static bool Write(const char* txt, const char* path );
private:
    static bool Write_( const char* str , const char* path );
public:
    static void MakeDirsForFile(const char* path);

    static long Filesize(const char* dir, const char* name);
    static long Filesize(const char* path);

    static char* CWD();

    // WIP: replacing SOpticksResource
    static const char* GEOM(const char* _geom=nullptr);
    static const char* GEOM_Aux(const char* geom, const char* aux);
    static const char* GEOMSub(const char* _geom=nullptr);
    static const char* GEOMWrap(const char* _geom=nullptr);
    static const char* GEOMList(const char* _geom=nullptr);


    static char* CFBaseFromGEOM(const char* _geom=nullptr);
    static std::string desc_CFBaseFromGEOM(const char* _geom=nullptr);

    static bool  has_CFBaseFromGEOM(const char* _geom=nullptr);

    static char* GDMLPathFromGEOM(const char* _geom=nullptr);
    static bool  has_GDMLPathFromGEOM(const char* _geom=nullptr);

    static bool is_readable(const char* base, const char* name);
    static bool is_readable(const char* path );

    static int64_t last_write_time(const char* path, bool dump=false);
    static int     mtime(const char* path);


};


/**
spath::_ResolvePath
----------------------

This works with multiple tokens, eg::

    $HOME/.opticks/GEOM/$GEOM/CSGFoundry/meshname.txt

But not yet with fallback paths, see _ResolvePathGeneralized

**/

inline std::string spath::_ResolvePath(const char* spec_)
{
    if(spec_ == nullptr) return "" ;
    char* spec = strdup(spec_);

    std::stringstream ss ;
    int speclen = int(strlen(spec)) ;
    char* end = strchr(spec, '\0' );
    int i = 0 ;

    if(VERBOSE) std::cout << " spec " << spec << " speclen " << speclen << std::endl ;

    while( i < speclen )
    {
        if(VERBOSE) std::cout << " i " << i << " spec[i] " << spec[i] << std::endl ;
        if( spec[i] == '$' )
        {
            char* p = spec + i ;
            char* sep = strchr( p, '/' ) ; // first slash after $ : HMM too simple with fallback paths
            bool tok_plus =  sep && end && sep != end ;
            if(tok_plus) *sep = '\0' ;           // replace slash with null termination
            char* val = ResolveToken(p+1) ;  // skip '$'
            int toklen = int(strlen(p)) ;  // strlen("TOKEN")  no need for +1 as already at '$'
            if(VERBOSE) std::cout << " toklen " << toklen << std::endl ;
            if(val == nullptr)
            {
                std::cerr
                    << "spath::_ResolvePath token ["
                    << p+1
                    << "] does not resolve "
                    << std::endl
                    ;
                ss << "UNRESOLVED_TOKEN_" << (p+1) ;
            }
            else
            {
                ss << val ;
            }
            if(tok_plus) *sep = '/' ;  // put back the slash
            i += toklen ;              // skip over the token
        }
        else
        {
           ss << spec[i] ;
           i += 1 ;
        }
    }
    std::string str = ss.str();
    return str ;
}

/**
spath::_ResolvePathGeneralized
---------------------------------

Simple paths with tokens::

    $HOME/.opticks/GEOM/$GEOM/CSGFoundry/meshname.txt

More generalized paths with curlies and fallback paths::

    ${GEOM}Hello
    ${RNGDir:-$HOME/.opticks/rngcache/RNG}

**/

inline std::string spath::_ResolvePathGeneralized(const char* spec_)
{
    if(spec_ == nullptr) return "" ;
    char* spec = strdup(spec_);

    std::stringstream ss ;
    int speclen = int(strlen(spec)) ;
    int speclen1 = speclen - 1 ;
    char* end = strchr(spec, '\0' );
    int i = 0 ;

    while( i < speclen  )
    {
        char* p = spec + i ;
        if( i < speclen1 && *p == '$' && *(p+1) != '{' )
        {
            char* sep = strchr( p, '/' ) ;       // first slash after $ : HMM too simple with fallback paths
            bool tok_plus =  sep && end && sep != end ;
            if(tok_plus) *sep = '\0' ;           // replace slash with null termination
            char* val = ResolveToken(p+1) ;      // skip '$'
            int toklen = int(strlen(p)) ;        // strlen("TOKEN")  no need for +1 as already at '$'
            ss << ( val ? val : p+1 )  ;
            if(tok_plus) *sep = '/' ;            // put back the slash
            i += toklen ;                        // skip over the token
        }
        else if( i < speclen1 && *p == '$' && *(p+1) == '{' )
        {
            char* sep = strchr(p, '}' ) + 1 ;   // one char beyond the first } after the $
            char keep = *sep ;
            bool tok_plus = sep && end && sep != end ;
            if(tok_plus) *sep = '\0' ;           // replace one beyond char with null termination
            char* val = ResolveToken(p+1) ;      // skip '$'
            int toklen = int(strlen(p)) ;        // strlen("TOKEN")  no need for +1 as already at '$'
            ss << ( val ? val : p+1 )  ;
            if(tok_plus) *sep = keep ;            // put back the changed char (could be '\0' )
            i += toklen ;                        // skip over the token
        }
        else
        {
           ss << *p ;
           i += 1 ;
        }
    }
    std::string str = ss.str();
    return str ;
}




inline char* spath::ResolvePath(const char* spec_)
{
    std::string path = _ResolvePath(spec_) ;
    return strdup(path.c_str()) ;
}
inline char* spath::ResolvePathGeneralized(const char* spec_)
{
    std::string path = _ResolvePathGeneralized(spec_) ;
    return strdup(path.c_str()) ;
}




inline char* spath::DefaultTMP()
{
    char* user = getenv("USER") ;
    std::stringstream ss ;
    ss << "/tmp/" << ( user ? user : "MISSING_USER" ) << "/" << "opticks" ;
    std::string str = ss.str();
    return strdup(str.c_str());
}

inline char* spath::DefaultOutputDir()
{
    return (char*)_DefaultOutputDir ;
}


/**
spath::DefaultOutputName
---------------------------

  +--------+-----------+
  | arg    |  example  |
  +========+===========+
  |  stem  |   hello_  |
  +--------+-----------+
  | index  |     0     |
  +--------+-----------+
  |  ext   |  .jpg     |
  +--------+-----------+

Result : hello_00000.jpg

**/



inline std::string spath::DefaultOutputName(const char* _stem, int index, const char* ext)
{
    std::string stem = sstamp::FormatTimeStem(_stem, 0, false) ;
    std::stringstream ss ;
    ss << stem << std::setfill('0') << std::setw(5) << index << ext ;
    std::string str = ss.str();
    return str ;
}

inline const char* spath::DefaultOutputPath(const char* stem, int index, const char* ext, bool unique)
{
    const char* outfold = DefaultOutputDir();
    std::string outname = DefaultOutputName(stem, index, ext);
    const char* outpath = Resolve(outfold, outname );
    if(unique)
    {
        // increment until find non-existing path
        int offset = 0 ;
        while( Exists(outpath) && offset < 100 )
        {
            offset += 1 ;
            outname = DefaultOutputName(stem, index+offset, ext);
            outpath = Resolve( outfold, outname.c_str() );
        }
    }
    return outpath ;
}



inline char* spath::ResolveToken(const char* token)
{
    bool is_twf = IsTokenWithFallback(token) ;

    char* result0 = is_twf
                 ?
                    _ResolveTokenWithFallback(token)
                 :
                    _ResolveToken(token)
                 ;

    bool is_still_token = IsToken(result0) && strcmp(token, result0) != 0 ;
    char* result1 = is_still_token ? ResolvePath(result0) : result0  ;

    if(DUMP) std::cout
        << "spath::ResolveToken.DUMP" << std::endl
        << " token  [" << ( token ? token : "-" ) << "]"
        << " is_twf " << ( is_twf ? "YES" : "NO " )
        << " result0 [" << ( result0 ? result0 : "-" ) << "]"
        << " result1 [" << ( result1 ? result1 : "-" ) << "]"
        << std::endl
        ;

    return result1 ;
}

/**
spath::_ResolveToken
----------------------

Resolution of the below tokens are special cased when there
is no corresponding envvar.

+-------------------+-------------------------------------+---------------------------------------------------------------+
|  token            |  resolves as                        | note                                                          |
+===================+=====================================+===============================================================+
|  TMP              | /tmp/$USER/opticks                  | USER resolved in 2nd pass                                     |
+-------------------+-------------------------------------+---------------------------------------------------------------+
|  ExecutableName   | result of sproc::ExecutableName()   | "python.." can be replaced by value of OPTICKS_SCRIPT envvar  |
+-------------------+-------------------------------------+---------------------------------------------------------------+
|  DefaultOutputDir | result of spath::DefaultOutputDir() | $TMP/GEOM/$GEOM/$ExecutableName                               |
+-------------------+-------------------------------------+---------------------------------------------------------------+
|  CFBaseFromGEOM   | result of spath::CFBaseFromGEOM()   | depends on two envvars : GEOM and ${GEOM}_CFBaseFromGEOM      |
+-------------------+-------------------------------------+---------------------------------------------------------------+

**/


inline char* spath::_ResolveToken(const char* token)
{
    char* tok = strdup(token) ;

    if( tok && strlen(tok) > 0 && tok[0] == '$') tok += 1 ;  // advance past leading '$'
    if( tok && strlen(tok) > 0 && tok[0] == '{' && tok[strlen(tok)-1] == '}') // trim leading and trailing { }
    {
        tok += 1 ;
        tok[strlen(tok)-1] = '\0' ;
    }

    char* val = getenv(tok) ;
    if( val == nullptr && strcmp(tok, "TMP") == 0)              val = DefaultTMP() ;
    if( val == nullptr && strcmp(tok, "ExecutableName")   == 0) val = sproc::ExecutableName() ;
    if( val == nullptr && strcmp(tok, "DefaultOutputDir") == 0) val = DefaultOutputDir() ;
    if( val == nullptr && strcmp(tok, "CFBaseFromGEOM") == 0)   val = CFBaseFromGEOM() ;
    return val ;
}

/**
spath::IsTokenWithFallback
---------------------------

Bash style tokens with fallback::

   ${VERSION:-0}
   ${U4Debug_SaveDir:-$TMP}   # original
   {U4Debug_SaveDir:-$TMP}    # when arrives here from ResolveToken


**/

inline bool spath::IsTokenWithFallback(const char* token)
{
    return token && strlen(token) > 0 && token[0] == '{' && token[strlen(token)-1] == '}' && strstr(token,":-") != nullptr  ;
}
inline bool spath::IsToken(const char* token)
{
    return token && strlen(token) > 0 && strstr(token,"$") != nullptr  ;
}


/**
spath::_ResolveTokenWithFallback
----------------------------------

Currently only simple fallback token are supported::

    ${FIRST:-$SECOND}

TODO handle::

    ${VERSION:-0}

**/

inline char* spath::_ResolveTokenWithFallback(const char* token_)
{
    char* token = strdup(token_);
    if(token && strlen(token) > 0 && token[0] == '$') token += 1 ;

    bool is_twf = IsTokenWithFallback(token) ;
    if(!is_twf) std::cerr << "spath::_ResolveTokenWithFallback"
         << " ERROR NOT-IsTokenWithFallback "
         << " token_ [" << ( token_ ? token_ : "-" ) << "]"
         << " token [" << ( token ? token : "-" ) << "]"
         << std::endl
         ;
    assert(is_twf);

    token[strlen(token)-1] = '\0' ;  // overwrite the trailing '}'

    const char* delim = ":-" ;
    char* split = strstr(token, delim) ;

    bool dump = false ;

    if(dump) std::cout
       << "spath::ResolveTokenWithFallback"
       << std::endl
       << " token " << ( token ? token : "-" )
       << std::endl
       << " split " << ( split ? split : "-" )
       << std::endl
       ;

    assert( split );
    char* tok1 = split + strlen(delim)  ;

    split[0] = '\0' ;
    char* tok0 = token + 1 ;

    if(dump) std::cout
       << "spath::ResolveTokenWithFallback"
       << std::endl
       << " tok0 " << ( tok0 ? tok0 : "-" )
       << std::endl
       << " tok1 " << ( tok1 ? tok1 : "-" )
       << std::endl
       ;

    char* val = _ResolveToken(tok0) ;
    if(val == nullptr) val = ResolvePath(tok1) ;
    return val ;
}




template<typename ... Args>
inline std::string spath::_Resolve( Args ... args  )  // static
{
    std::string spec = _Join(std::forward<Args>(args)... );
    return _ResolvePath(spec.c_str());
}

template std::string spath::_Resolve( const char* );
template std::string spath::_Resolve( const char*, const char* );
template std::string spath::_Resolve( const char*, const char*, const char* );
template std::string spath::_Resolve( const char*, const char*, const char*, const char* );


/**
spath::Resolve
----------------

All provided path elements must be non-nullptr
otherwise get an assert when trying to convert the
nullptr into a std::string.

Although this could be avoided by ignoring such
elements it is safer to require everything defined.
Safety is important as the returned paths can be used
for directory deletions.

**/

template<typename ... Args>
inline const char* spath::Resolve( Args ... args  )  // static
{
    std::string spec = _Join(std::forward<Args>(args)... );

    //std::string path = _ResolvePath(spec.c_str());
    std::string path = _ResolvePathGeneralized(spec.c_str());

    return strdup(path.c_str()) ;
}

template const char* spath::Resolve( const char* );
template const char* spath::Resolve( const char*, const char* );
template const char* spath::Resolve( const char*, const char*, const char* );
template const char* spath::Resolve( const char*, const char*, const char*, const char* );



/**
spath::LooksUnresolved
------------------------

An example of a path that starts with a TOKEN
and the unresolved version of that::

    $TOKEN/rest/of/the/path
    TOKEN/rest/of/the/path

Another example where the first path is a folder and the
second an absolute path::

    $TOKEN/rest/of/the/path
    TOKEN/rest/of/the/path/record.npy

**/

inline bool spath::LooksUnresolved( const char* path , const char* _path )
{
    bool _path_starts_with_dollar = _path && strlen(_path) > 1 && _path[0] == '$'  ;
    if(!_path_starts_with_dollar) return false ;
    return StartsWith( path, _path + 1 );
}


inline bool spath::LooksUnresolved0( const char* path , const char* _path )
{
    bool _path_starts_with_dollar = _path && strlen(_path) > 1 && _path[0] == '$'  ;
    bool path_is_same_without_dollar = path && strlen(path) > 1 && strcmp(_path+1, path) == 0  ;
    return _path_starts_with_dollar && path_is_same_without_dollar ;
}



/**
spath::ResolveTopLevel
-----------------------

spath::ResolveTopLevel checks the path returned by spath::Resolve for
tokens that failed to resolve and returns nullptr and emits error messages
in that case. This is typically appropriate for resolution of top level
directories that must be resolved.

**/

inline const char* spath::ResolveTopLevel( const char* spec )
{
    if(!spec) return nullptr ;
    const char* path = spath::Resolve(spec) ;
    bool path_unresolved = spath::LooksUnresolved(path, spec);
    if(path_unresolved)
    {
        std::cout
            << "spath::ResolveTopLevel"
            << " ABORT as missing envvars path, see for example spath::CFBaseFromGEOM \n"
            << " spec [" << ( spec ? spec : "-" ) << "]\n"
            << " path [" << ( path ? path : "-" ) << "]\n"
            ;
    }
    return path_unresolved ? nullptr : path ;
}


inline const char* spath::ResolveWithSuffix( const char* spec, const char* suffix )
{
    std::stringstream ss ;
    ss << spec ;
    if(suffix) ss << suffix ;
    std::string spec_suffix = ss.str();
    return ResolveTopLevel(spec_suffix.c_str());
}

inline const char* spath::ResolveWithSuffix( const char* spec, const char* extra, const char* suffix )
{
    std::stringstream ss ;
    ss << spec ;
    if(extra)  ss << extra  ;
    if(suffix) ss << suffix ;
    std::string spec_extra_suffix = ss.str();
    return ResolveTopLevel(spec_extra_suffix.c_str());
}





/**
spath::StartsWith
--------------------

Returns true when the test string *s* starts with the
same chars as the query string *q*, eg::

    s : abcdefg
    q : abcd

**/


inline bool spath::StartsWith( const char* s, const char* q)
{
    return s && q && strlen(q) <= strlen(s) && strncmp(s, q, strlen(q)) == 0 ;
}




inline bool spath::EndsWith( const char* path, const char* q)
{
    const char* s = Resolve(path);
    int pos = strlen(s) - strlen(q) ;
    return pos > 0 && strncmp(s + pos, q, strlen(q)) == 0 ;
}

inline int spath::SplitExt0(std::string& dir, std::string& stem, std::string& ext, const char* _path )
{
    std::string path = _path ;
    std::size_t pos0 = path.find_last_of("/");
    std::string name = pos0 == std::string::npos ? path : path.substr(pos0+1) ;
    dir = pos0 == std::string::npos ? "" : path.substr(0, pos0) ;

    std::size_t pos1 = name.find_last_of(".");
    ext = pos1 == std::string::npos ? "" : name.substr(pos1) ;
    stem = pos1 == std::string::npos ? name : name.substr(0, pos1) ;

    bool ok = strlen(dir.c_str())>0 && strlen(stem.c_str()) > 0 && strlen(ext.c_str()) > 0 ;
    return ok ? 0 : 1 ;
}



/**
spath::SplitExt
----------------

Currently this uses std::filesystem which requires c++17 (as opposed to c++11)

::

    TEST=SplitExt ~/o/sysrap/tests/spath_test.sh

**/

#if __cplusplus < 201703
inline int spath::SplitExt(std::string& dir, std::string& stem, std::string& ext, const char* _path )
{
    return SplitExt0(dir, stem, ext, _path );
}
#else
#include <filesystem>
inline int spath::SplitExt(std::string& dir, std::string& stem, std::string& ext, const char* _path )
{
    std::filesystem::path path(_path);
    dir = path.parent_path().string() ;
    stem = path.stem().string() ;
    ext = path.extension().string() ;
    bool ok = strlen(dir.c_str())>0 && strlen(stem.c_str()) > 0 && strlen(ext.c_str()) > 0 ;
    return ok ? 0 : 1 ;
}
#endif




template<typename ... Args>
inline std::string spath::_Join( Args ... args_  )  // static
{
    std::vector<std::string> args = {args_...};
    std::vector<std::string> elem ;

    for(unsigned i=0 ; i < args.size() ; i++)
    {
        const std::string& arg = args[i] ;
        if(!arg.empty()) elem.push_back(arg);
    }

    unsigned num_elem = elem.size() ;
    std::stringstream ss ;
    for(unsigned i=0 ; i < num_elem ; i++)
    {
        const std::string& ele = elem[i] ;
        ss << ele << ( i < num_elem - 1 ? "/" : "" ) ;
    }
    std::string s = ss.str();
    return s ;
}

template std::string spath::_Join( const char* );
template std::string spath::_Join( const char*, const char* );
template std::string spath::_Join( const char*, const char*, const char* );
template std::string spath::_Join( const char*, const char*, const char*, const char* );

template<typename ... Args>
inline const char* spath::Join( Args ... args )  // static
{
    std::string s = _Join(std::forward<Args>(args)...)  ;
    return strdup(s.c_str()) ;
}

template const char* spath::Join( const char* );
template const char* spath::Join( const char*, const char* );
template const char* spath::Join( const char*, const char*, const char* );
template const char* spath::Join( const char*, const char*, const char*, const char* );




template<typename ... Args>
inline std::string spath::_Check( char method, Args ... args_  )  // static
{
    std::vector<std::string> args = {args_...};
    std::stringstream ss ;
    ss << method << ":" ;

    for(int i=0 ; i < int(args.size()) ; i++)
    {
        const std::string& arg = args[i] ;
        if(arg.empty()) continue ;
        ss << arg << " " ;
    }
    std::string str = ss.str();
    return str ;
}


template std::string spath::_Check( char, const char* );
template std::string spath::_Check( char, const char*, const char* );
template std::string spath::_Check( char, const char*, const char*, const char* );
template std::string spath::_Check( char, const char*, const char*, const char*, const char* );





template<typename ... Args>
inline std::string spath::_Name( Args ... args_  )  // static
{
    std::vector<std::string> args = {args_...};
    std::vector<std::string> elem ;

    for(unsigned i=0 ; i < args.size() ; i++)
    {
        const std::string& arg = args[i] ;
        if(!arg.empty()) elem.push_back(arg);
    }

    const char* delim = "" ;

    unsigned num_elem = elem.size() ;
    std::stringstream ss ;
    for(unsigned i=0 ; i < num_elem ; i++)
    {
        const std::string& ele = elem[i] ;
        ss << ele << ( i < num_elem - 1 ? delim : "" ) ;
    }
    std::string s = ss.str();
    return s ;
}

template std::string spath::_Name( const char* );
template std::string spath::_Name( const char*, const char* );
template std::string spath::_Name( const char*, const char*, const char* );
template std::string spath::_Name( const char*, const char*, const char*, const char* );

template std::string spath::_Name( char* );
template std::string spath::_Name( char*, char* );
template std::string spath::_Name( char*, char*, char* );
template std::string spath::_Name( char*, char*, char*, char* );




template<typename ... Args>
inline const char* spath::Name( Args ... args )  // static
{
    std::string s = _Name(std::forward<Args>(args)...)  ;
    return strdup(s.c_str()) ;
}

template const char* spath::Name( const char* );
template const char* spath::Name( const char*, const char* );
template const char* spath::Name( const char*, const char*, const char* );
template const char* spath::Name( const char*, const char*, const char*, const char* );



template<typename ... Args>
inline char* spath::Name_( Args ... args )  // static
{
    std::string s = _Name(std::forward<Args>(args)...)  ;
    return strdup(s.c_str()) ;
}

template char* spath::Name_( char* );
template char* spath::Name_( char*, char* );
template char* spath::Name_( char*, char*, char* );
template char* spath::Name_( char*, char*, char*, char* );



















template<typename ... Args>
inline bool spath::Exists(Args ... args)
{
    std::string path = _Resolve(std::forward<Args>(args)...) ;
    std::ifstream fp(path.c_str(), std::ios::in|std::ios::binary);
    return fp.fail() ? false : true ;
}

template bool spath::Exists( const char* );
template bool spath::Exists( const char*, const char* );
template bool spath::Exists( const char*, const char*, const char* );
template bool spath::Exists( const char*, const char*, const char*, const char* );







inline bool spath::LooksLikePath(const char* arg)
{
    if(!arg) return false ;
    if(strlen(arg) < 2) return false ;
    return arg[0] == '/' || arg[0] == '$' ;
}


inline const char* spath::Dirname(const char* path)
{
    std::string p = path ;
    std::size_t pos = p.find_last_of("/");
    std::string fold = pos == std::string::npos ? "" : p.substr(0, pos) ;  // not pos-1 as counting from zero
    return strdup( fold.c_str() ) ;
}

inline const char* spath::Basename(const char* path)
{
    std::string p = path ;
    std::size_t pos = p.find_last_of("/");
    std::string base = pos == std::string::npos ? p : p.substr(pos+1) ;
    return strdup( base.c_str() ) ;
}


inline int spath::Remove(const char* path_)
{
    const char* path = spath::Resolve(path_);
    assert( strlen(path) > 2 );
    return remove(path);
}


/**
spath::SearchDirUpTreeWithFile
-------------------------------

Search up the directory tree starting from *startdir* for
a directory that contains an existing relative filepath *relf*

**/

inline const char* spath::SearchDirUpTreeWithFile( const char* startdir, const char* relf )
{
    if(startdir == nullptr || relf == nullptr) return nullptr ;
    char* dir = strdup(startdir) ;
    while(dir && strlen(dir) > 1)
    {
        if(spath::Exists(dir, relf)) break ;
        char* last = strrchr(dir, '/');
        *last = '\0' ;  // move the null termination inwards from right, going up directory by directory
    }
    return ( dir && strlen(dir) > 1 ) ? strdup(dir) : nullptr ;
}


inline bool spath::Read( std::string& str , const char* path_ )  // static
{
    const char* path = Resolve(path_);
    std::ifstream fp(path);
    bool good = fp.good() ;
    if( good )
    {
        std::stringstream content ;
        content << fp.rdbuf();
        str = content.str();
    }
    return good ;
}

inline bool spath::Read( std::vector<char>& data, const char* path_ ) // static
{
    const char* path = Resolve(path_);
    std::ifstream fp(path, std::ios::binary);
    bool good = fp.good() ;
    if( good )
    {
        fp.seekg(0, fp.end);
        std::streamsize size = fp.tellg();
        fp.seekg(0, fp.beg);

        if(size <= 0 ) std::cerr << "spath::Read ERROR stream size " << size << " for path " << ( path ? path : "-" )  << "\n" ;
        if(size <= 0) return false ;

        data.resize(size + 1);
        if(fp.read(data.data(), size ))
        {
            data[size] = '\0' ;    // safety null termination (not needed for optixir but could be for ptx)
            data.resize(size);     // keep vector size same as file size
        }
        else
        {
            good = false ;
            std::cerr << "spath::Read ERROR failed to read size " << size << " bytes from path " << ( path ? path : "-" ) << "\n" ;
        }
    }
    return good ;
}


inline bool spath::Write( const char* str , const char* base, const char* name )  // static
{
    const char* path = base == nullptr ? Resolve(name) : Resolve(base, name);
    return Write_(str, path );
}
inline bool spath::Write( const char* str , const char* path_ )  // static
{
    const char* path = Resolve(path_);
    return Write_(str, path );
}
inline bool spath::Write_( const char* str , const char* path )  // static
{
    sdirectory::MakeDirsForFile(path) ;
    std::ofstream fp(path);
    bool good = fp.good() ;
    if( good ) fp << str ;
    return good ;
}

inline void spath::MakeDirsForFile(const char* path)
{
    sdirectory::MakeDirsForFile(path) ;
}


inline long spath::Filesize(const char* dir, const char* name)
{
    const char* path = Resolve(dir, name);
    return Filesize(path);
}

inline long spath::Filesize(const char* path)
{
    FILE *fp = fopen(path,"rb");

    bool failed = fp == nullptr ;
    if(failed) std::cerr << "spath::Filesize unable to open file [" << path << "]\n" ;
    assert(!failed);

    fseek(fp, 0L, SEEK_END);
    long file_size = ftell(fp);
    rewind(fp);
    fclose(fp);

    return file_size ;
}

inline char* spath::CWD()  // static
{
    char path[256] ;
    char* ret = getcwd(path, 256);
    return ret == nullptr ? nullptr : strdup(path);
}














inline const char* spath::GEOM(const char* _geom){  return _geom ? _geom : getenv("GEOM") ; }
inline const char* spath::GEOM_Aux(const char* _geom, const char* aux)
{
    const char* geom = _geom ? _geom : GEOM() ;
    const char* name = spath::Name(geom, aux) ;
    return geom == nullptr ? nullptr : getenv(name) ;
}

inline const char* spath::GEOMSub( const char* _geom){  return GEOM_Aux( _geom, "_GEOMSub"  ); }
inline const char* spath::GEOMWrap(const char* _geom){  return GEOM_Aux( _geom, "_GEOMWrap" ); }
inline const char* spath::GEOMList(const char* _geom){  return GEOM_Aux( _geom, "_GEOMList" ); }



/**
spath::CFBaseFromGEOM
----------------------

This relies on a geom argument OR GEOM envvar plus
a second envvar with key ${geom}_CFBaseFromGEOM
that points to the CFBase directory. Specifically:

1. get "geom" from argument if provided or GEOM envvar if not
2. form ekey "${geom}_CFBaseFromGEOM"
3. obtain path (of CFBase directory) from getenv(ekey)

This functionality was formerly provided by SOpticksResource
**/

inline char* spath::CFBaseFromGEOM(const char* _geom)
{
    const char* geom = GEOM(_geom);
    char* ekey = spath::Name_(geom ? geom : "MISSING_GEOM", "_CFBaseFromGEOM") ;
    char* eval = geom == nullptr ? nullptr : getenv(ekey) ;

    if(VERBOSE) std::cout
       << "[spath::CFBaseFromGEOM\n"
       << " _geom                         : " << ( _geom ? _geom : "-" ) << "\n"
       << " geom (GEOM)                   : " << ( geom ? geom : "-" ) << "\n"
       << " ekey (${GEOM}_CFBaseFromGEOM) : " << ( ekey ? ekey : "-" ) << "\n"
       << " eval (getenv(ekey))           : : " << ( eval ? eval : "-" ) << "\n"
       << "]spath::CFBaseFromGEOM\n"
       ;

    return eval  ;
}

inline std::string spath::desc_CFBaseFromGEOM(const char* _geom)
{
    const char* geom = GEOM(_geom);
    char* ekey = spath::Name_(geom ? geom : "MISSING_GEOM", "_CFBaseFromGEOM") ;
    char* eval = geom == nullptr ? nullptr : getenv(ekey) ;

    std::stringstream ss;
    ss
       << "[spath::desc_CFBaseFromGEOM\n"
       << " _geom                         : " << ( _geom ? _geom : "-" ) << "\n"
       << " geom (GEOM)                   : " << ( geom ? geom : "-" ) << "\n"
       << " ekey (${GEOM}_CFBaseFromGEOM) : " << ( ekey ? ekey : "-" ) << "\n"
       << " eval (getenv(ekey))           : " << ( eval ? eval : "-" ) << "\n"
       << "]spath::desc_CFBaseFromGEOM\n"
       ;

    std::string str = ss.str();
    return str ;
}




inline bool spath::has_CFBaseFromGEOM(const char* _geom)
{
    char* cfb = CFBaseFromGEOM(_geom);
    return cfb != nullptr ;
}


/**
inline char* spath::GDMLPathFromGEOM(const char* _geom)
{
    char* cfb = CFBaseFromGEOM(_geom);
    return cfb ? spath::Name_(cfb, "/origin.gdml") : nullptr ;
}
**/

inline char* spath::GDMLPathFromGEOM(const char* _geom)
{
    const char* geom = GEOM(_geom);
    char* name = spath::Name_(geom ? geom : "MISSING_GEOM", "_GDMLPathFromGEOM") ;
    char* path = geom == nullptr ? nullptr : getenv(name) ;

    if(VERBOSE) std::cout
        << "spath::GDMLPathFromGEOM"
        << " geom " << ( geom ? geom : "-" )
        << " name " << ( name ? name : "-" )
        << " path " << ( path ? path : "-" )
        << "\n"
        ;
    return path  ;
}


inline bool spath::has_GDMLPathFromGEOM(const char* _geom)
{
    char* gdmlpath = GDMLPathFromGEOM(_geom);
    return gdmlpath != nullptr ;
}



inline bool spath::is_readable(const char* base, const char* name)  // static
{
    std::stringstream ss ;
    if( base && name )
    {
        ss << base << "/" << name ;
    }
    else if( name )
    {
        ss << name ;
    }
    std::string s = ss.str();
    return is_readable(s.c_str());
}
inline bool spath::is_readable(const char* path_)  // static
{
    const char* path = path_ ? spath::Resolve(path_) : nullptr ;
    if( path == nullptr ) return false ;
    std::ifstream fp(path, std::ios::in|std::ios::binary);
    bool readable = !fp.fail();
    fp.close();
    return readable ;
}




/**
spath::last_write_time
-----------------------

Returns microseconds since the unix epoch of the mtime of the file,
or zero if it does not exist.

https://www.cppstories.com/2024/file-time-cpp20/

**/

inline int64_t spath::last_write_time(const char* path, bool dump)
{
    int64_t lwt = 0 ;

#ifdef WITH_FILESYSTEM_NOT_WORKING
    std::filesystem::path p(path);
    std::filesystem::file_time_type ftt = std::filesystem::last_write_time(p);
    //std::time_t cft = std::chrono::system_clock::to_time_t(ftt);
    //std::cout << "  cft:  " << std::ctime(&cft) << '\n';

    //std::time_t tt = decltype(ftt)::clock::to_time_t(ftt);
    //  ‘to_time_t’ is not a member of ‘std::chrono::time_point<std::filesystem::__file_clock>::clock’

    using namespace std::chrono;
    auto sys_now = system_clock::now();
    auto fil_now = decltype(ftt)::clock::now();

    int64_t t_sys = duration_cast<microseconds>(sys_now.time_since_epoch()).count() ;
    int64_t t_fil = duration_cast<microseconds>(fil_now.time_since_epoch()).count() ;
    int64_t t_ftt = duration_cast<microseconds>(ftt.time_since_epoch()).count() ;

    //const auto sct = std::chrono::clock_cast<std::chrono::system_clock>(ftt);
    //int64_t t = std::chrono::duration_cast<std::chrono::microseconds >(sct.time_since_epoch()).count() ;

    std::cout
        << " t_sys       [" << t_sys  << "]\n"
        << " t_fil       [" << t_fil << "]\n"
        << " t_ftt       [" << t_fil << "]\n"
        ;
#else

    struct stat fs;
    int rc = stat(path, &fs) ;
    std::time_t mtime = rc == 0 ? fs.st_mtime : 0 ;

    if(dump)
    {
        char* str = std::asctime(std::localtime(&mtime));
        std::cout << "spath::last_write_time str [" << str << "]\n" ;
    }

    using namespace std::chrono;
    const auto from = system_clock::from_time_t(mtime);
    lwt = duration_cast<microseconds>(from.time_since_epoch()).count();
#endif
    return lwt ;
}


inline int spath::mtime(const char* path)
{
     struct stat st;
     int ierr = stat(path, &st );
     int mtime = st.st_mtime;
     return ierr == 0 ? mtime : 0 ;
}


