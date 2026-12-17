#pragma once
/**
sbbox_axis_rays.h
===================

Populates rays with ni*nj entries shooting orthogonally from the 6 faces
of bbox inward across the box toward the opposite face (or interior).
For nj > 1, each ray is duplicated nj times to compare intersection paths.

**/

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "scuda.h"
#include "squad.h"
#include "NPFold.h"
#include "sbbox_rays.h"


struct sbbox_axis_rays
{
    template<typename T>
    sbbox_axis_rays(
        const T* bbox,
        long ni,
        long nj = 1,
        float t_min = 0.0f,
        double face_padding = 0.05,
        bool across_full_box = true,
        unsigned int seed = 42u
    );

    long ni ;
    long nj ;
    std::vector<quad4> rays ;

    NPFold* serialize() const ;
    void save(const char* fold) const ;
    void save(const char* fold, const char* relp) const ;

    std::string desc() const ;
};


template<typename T>
inline sbbox_axis_rays::sbbox_axis_rays(
    const T* bbox,
    long ni_,
    long nj_,
    float t_min,
    double face_padding,
    bool across_full_box,
    unsigned int seed
    )
    :
    ni(ni_),
    nj(std::max<long>(1, nj_))
{
    rays.clear();
    const std::size_t n_i = static_cast<std::size_t>(std::max<long>(0, ni));
    const std::size_t n_j = static_cast<std::size_t>(nj);
    rays.reserve(n_i * n_j);

    const double xmin = static_cast<double>(bbox[0]);
    const double ymin = static_cast<double>(bbox[1]);
    const double zmin = static_cast<double>(bbox[2]);
    const double xmax = static_cast<double>(bbox[3]);
    const double ymax = static_cast<double>(bbox[4]);
    const double zmax = static_cast<double>(bbox[5]);

    const double dx_span = std::max(xmax - xmin, 1e-6);
    const double dy_span = std::max(ymax - ymin, 1e-6);
    const double dz_span = std::max(zmax - zmin, 1e-6);

    const double pad_x = std::max(dx_span * face_padding, 1e-3);
    const double pad_y = std::max(dy_span * face_padding, 1e-3);
    const double pad_z = std::max(dz_span * face_padding, 1e-3);

    // 6 faces:
    // 0: -X face -> +X   (sweep Y, Z)
    // 1: +X face -> -X   (sweep Y, Z)
    // 2: -Y face -> +Y   (sweep X, Z)
    // 3: +Y face -> -Y   (sweep X, Z)
    // 4: -Z face -> +Z   (sweep X, Y)
    // 5: +Z face -> -Z   (sweep X, Y)
    constexpr std::size_t kNumFaces = 6;
    const std::size_t per_face = std::max<std::size_t>(1, n_i / kNumFaces);
    const std::size_t side = std::max<std::size_t>(
        1,
        static_cast<std::size_t>(std::ceil(std::sqrt(static_cast<double>(per_face))))
    );

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

    for (std::size_t i = 0; i < n_i; ++i)
    {
        const std::size_t face = std::min<std::size_t>(kNumFaces - 1, i / per_face);
        const std::size_t local_idx = i % per_face;

        const std::size_t gx = local_idx % side;
        const std::size_t gy = (local_idx / side) % side;

        const double u = (static_cast<double>(gx) + unit_dist(rng)) / static_cast<double>(side);
        const double v = (static_cast<double>(gy) + unit_dist(rng)) / static_cast<double>(side);

        double ox = 0.0, oy = 0.0, oz = 0.0;
        double dir_x = 0.0, dir_y = 0.0, dir_z = 0.0;

        switch (face)
        {
            case 0: // -X -> +X
                ox = xmin - pad_x;
                oy = ymin + u * dy_span;
                oz = zmin + v * dz_span;
                dir_x = 1.0;
                break;
            case 1: // +X -> -X
                ox = xmax + pad_x;
                oy = ymin + u * dy_span;
                oz = zmin + v * dz_span;
                dir_x = -1.0;
                break;
            case 2: // -Y -> +Y
                ox = xmin + u * dx_span;
                oy = ymin - pad_y;
                oz = zmin + v * dz_span;
                dir_y = 1.0;
                break;
            case 3: // +Y -> -Y
                ox = xmin + u * dx_span;
                oy = ymax + pad_y;
                oz = zmin + v * dz_span;
                dir_y = -1.0;
                break;
            case 4: // -Z -> +Z
                ox = xmin + u * dx_span;
                oy = ymin + v * dy_span;
                oz = zmin - pad_z;
                dir_z = 1.0;
                break;
            case 5: // +Z -> -Z
            default:
                ox = xmin + u * dx_span;
                oy = ymin + v * dy_span;
                oz = zmax + pad_z;
                dir_z = -1.0;
                break;
        }

        if (!across_full_box)
        {
            const double tx = xmin + unit_dist(rng) * dx_span;
            const double ty = ymin + unit_dist(rng) * dy_span;
            const double tz = zmin + unit_dist(rng) * dz_span;
            dir_x = tx - ox;
            dir_y = ty - oy;
            dir_z = tz - oz;
        }

        quad4 p;
        p.zero();
        p.q1.f.w = t_min;

        float3* ray_origin = p.v2();
        float3* ray_direction = p.v3();

        *ray_origin = sbbox_rays::make_f3(ox, oy, oz);
        *ray_direction = sbbox_rays::normalize_f3(sbbox_rays::make_f3(dir_x, dir_y, dir_z));

        // Duplicate identical ray nj times for intersection comparisons
        for (std::size_t j = 0; j < n_j; ++j)
        {
            rays.push_back(p);
        }
    }
}


inline NPFold* sbbox_axis_rays::serialize() const
{
    assert( rays.size() == static_cast<std::size_t>(ni * nj) );
    const float* data = reinterpret_cast<const float*>(rays.data());
    NP* simtrace = NPX::ArrayFromData<float>(data, ni, nj, 4, 4);
    NPFold* f = new NPFold ;
    f->add("simtrace", simtrace );
    return f ;
}

inline void sbbox_axis_rays::save(const char* fold) const
{
    NPFold* f = serialize();
    f->save(fold);
}

inline void sbbox_axis_rays::save(const char* fold, const char* relp) const
{
    NPFold* f = serialize();
    f->save(fold, relp);
}

inline std::string sbbox_axis_rays::desc() const
{
    std::stringstream ss ;
    ss << "[sbbox_axis_rays"
        << " rays.size " << rays.size()
        << " ni " << ni
        << " nj " << nj
        << " ni*nj " << ni*nj
        << "]" ;
    return ss.str() ;
}
