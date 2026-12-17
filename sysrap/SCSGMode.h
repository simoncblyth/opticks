#pragma once
/**
SCSGMode.h
============

**/

enum { CSGMode_OLD, CSGMode_CBT, CSGMode_RPN }; 

#include <cstring>
struct SCSGMode
{
    static const char* Name(int csgmode);
    static int         Type(const char* name);

    static constexpr const char* OLD_ = "OLD" ;
    static constexpr const char* CBT_ = "CBT" ;
    static constexpr const char* RPN_ = "RPN" ;

    static bool IsOLD_or_CBT(int csgmode);
    static bool IsOLD(int csgmode);
    static bool IsCBT(int csgmode);
    static bool IsRPN(int csgmode);
};

inline const char* SCSGMode::Name(int csgmode)
{
    const char* s = nullptr ;
    switch(csgmode)
    {
        case CSGMode_OLD  :   s = OLD_     ; break ;
        case CSGMode_CBT  :   s = CBT_     ; break ;
        case CSGMode_RPN  :   s = RPN_     ; break ;
    }
    return s ; 
}
inline int SCSGMode::Type(const char* name)
{
    int type = CSGMode_OLD ;
    if(strcmp(name,OLD_) == 0 ) type = CSGMode_OLD ;
    if(strcmp(name,CBT_) == 0 ) type = CSGMode_CBT ;
    if(strcmp(name,RPN_) == 0 ) type = CSGMode_RPN ;
    return type ;
}

inline bool SCSGMode::IsOLD_or_CBT(int csgmode){  return csgmode == CSGMode_OLD || csgmode == CSGMode_CBT ; }
inline bool SCSGMode::IsOLD(int csgmode){  return csgmode == CSGMode_OLD ; }
inline bool SCSGMode::IsCBT(int csgmode){  return csgmode == CSGMode_CBT ; }
inline bool SCSGMode::IsRPN(int csgmode){  return csgmode == CSGMode_RPN ; }


