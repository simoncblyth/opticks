#pragma once
/**
spri.h
========

Used from s_RPN.h:add_pri

**/

#include <string>
#include <sstream>
#include <iomanip>

struct spri
{
    int priIdx ;
    int numNode ;
    int nodeOffset ;

    std::string desc() const ;
};


inline std::string spri::desc() const
{
    std::stringstream ss ;
    ss << "[spri"
       << " priIdx " << std::setw(5) << priIdx
       << " numNode " << std::setw(2) << numNode
       << " nodeOffset " << std::setw(6) << nodeOffset
       << "]"
       ;
    std::string str = ss.str() ;
    return str ;
}

