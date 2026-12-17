#pragma once
/**
sbbox_rays.h
==============

Populates rays with ni*nj entries shooting into bbox from all directions.
For nj > 1 the ray is duplicated, eg for compartisons of different
intersect implementations.

**/


#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "scuda.h"
#include "squad.h"
#include "NPFold.h"


struct sbbox_rays
{
    static float3 make_f3(double x, double y, double z);
    static float3 normalize_f3(float3 v);

    template<typename T>
    sbbox_rays( const T* bbox, long ni, long nj,  float t_min = 0.0f, double shell_padding = 1.25, unsigned int seed = 42u );

    long ni ;
    long nj ;
    std::vector<quad4> rays ;

    NPFold* serialize() const ;
    void save(const char* fold);
    void save(const char* fold, const char* relp);

    std::string desc() const ;
};



template<typename T>
inline sbbox_rays::sbbox_rays(
    const T* bbox,
    long ni_,
    long nj_,
    float t_min,
    double shell_padding,
    unsigned int seed
    )
    :
    ni(ni_),
    nj(nj_)
{
    rays.clear();
    rays.reserve(ni*nj);

    const double cx = 0.5 * (bbox[0] + bbox[3]);
    const double cy = 0.5 * (bbox[1] + bbox[4]);
    const double cz = 0.5 * (bbox[2] + bbox[5]);

    const double hx = 0.5 * (bbox[3] - bbox[0]);
    const double hy = 0.5 * (bbox[4] - bbox[1]);
    const double hz = 0.5 * (bbox[5] - bbox[2]);

    // Half-diagonal radius ensures origins outside the shell clear the entire bbox
    const double half_diag = std::sqrt(hx * hx + hy * hy + hz * hz);
    const double radius = std::max(half_diag * shell_padding, 1e-3);

    constexpr double kPi = 3.14159265358979323846;
    constexpr double kGoldenAngle = kPi * (3.0 - std::sqrt(5.0));

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

    for (std::size_t i = 0; i < ni; ++i)
    {
        quad4 p;
        p.zero();
        p.q1.f.w = t_min;

        // Uniform direction on unit sphere via Fibonacci lattice
        const double t = (static_cast<double>(i) + 0.5) / static_cast<double>(ni);
        const double y_dir = 1.0 - 2.0 * t; // +1 to -1
        const double r_xz = std::sqrt(std::max(0.0, 1.0 - y_dir * y_dir));
        const double theta = kGoldenAngle * static_cast<double>(i);

        const double dx = std::cos(theta) * r_xz;
        const double dy = y_dir;
        const double dz = std::sin(theta) * r_xz;

        const double ox = cx + radius * dx;
        const double oy = cy + radius * dy;
        const double oz = cz + radius * dz;

        // Target a point inside bbox so rays sweep across the shape rather than only the center
        const double tx = bbox[0] + unit_dist(rng) * (bbox[3] - bbox[0]);
        const double ty = bbox[1] + unit_dist(rng) * (bbox[4] - bbox[1]);
        const double tz = bbox[2] + unit_dist(rng) * (bbox[5] - bbox[2]);

        float3* ray_origin = p.v2();
        float3* ray_direction = p.v3();

        *ray_origin = make_f3(ox, oy, oz);
        *ray_direction = normalize_f3(make_f3(tx - ox, ty - oy, tz - oz));

        for( std::size_t j=0 ; j < nj ; ++j) rays.push_back(p);
    }
}


inline NPFold* sbbox_rays::serialize() const
{
    assert( rays.size() == ni*nj );
    const float* data = reinterpret_cast<const float*>(rays.data());
    NP* simtrace = NPX::ArrayFromData<float>(data, ni, nj, 4, 4);
    NPFold* f = new NPFold ;
    f->add("simtrace",  simtrace );
    return f ;
}

inline void sbbox_rays::save(const char* fold)
{
    NPFold* f = serialize();
    f->save(fold);
}
inline void sbbox_rays::save(const char* fold, const char* relp)
{
    NPFold* f = serialize();
    f->save(fold, relp);
}




inline std::string sbbox_rays::desc() const
{
    std::stringstream ss ;
    ss << "[sbbox_rays"
        << " rays.size " << rays.size()
        << " ni " << ni
        << " nj " << nj
        << " ni*nj " << ni*nj
        << "]" ;
    std::string str = ss.str() ;
    return str ;
}




inline float3 sbbox_rays::make_f3(double x, double y, double z) // static
{
    float3 v;
    v.x = static_cast<float>(x);
    v.y = static_cast<float>(y);
    v.z = static_cast<float>(z);
    return v;
}

inline float3 sbbox_rays::normalize_f3(float3 v)
{
    const double len2 = static_cast<double>(v.x) * v.x +
                        static_cast<double>(v.y) * v.y +
                        static_cast<double>(v.z) * v.z;
    if (len2 <= 0.0)
    {
        return make_f3(0.0, 0.0, -1.0);
    }
    const double inv_len = 1.0 / std::sqrt(len2);
    return make_f3(v.x * inv_len, v.y * inv_len, v.z * inv_len);
}


