#pragma once
/**
sprim.h
========

Analogous to CSGPrim for CPU use only - used by csg_intersect_rpn_test.sh

**/

#include <array>
#include <string>
#include <sstream>
#include <iomanip>

struct sprim
{
    int lvid ;
    int numNode ;
    int nodeOffset ;
    std::string soname ;

    std::array<double,6> bbox ;

    std::string desc() const ;
};


inline std::string sprim::desc() const
{
    std::stringstream ss ;
    ss << "[sprim "
       << " soname:[" << soname << "]"
       << " lvid:" << std::setw(3) << lvid
       << " numNode:" << std::setw(3) << numNode
       << " nodeOffset:" << std::setw(5) << nodeOffset
       << " bbox ("
       << std::setw(10) << std::fixed << std::setprecision(3) << bbox[0]
       << std::setw(10) << std::fixed << std::setprecision(3) << bbox[1]
       << std::setw(10) << std::fixed << std::setprecision(3) << bbox[2]
       << std::setw(10) << std::fixed << std::setprecision(3) << bbox[3]
       << std::setw(10) << std::fixed << std::setprecision(3) << bbox[4]
       << std::setw(10) << std::fixed << std::setprecision(3) << bbox[5]
       << " )]"
       ;
    std::string str = ss.str() ;
    return str ;
}







