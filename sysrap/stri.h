#pragma once
/**
stri.h (Gemini)
================

simple, low-overhead CPU reference intersection against const NP* tri, const
NP* vtx, and const NP* nrm, loop over all triangles (tri->shape[0]) and test
each triangle with the Möller–Trumbore ray–triangle intersection algorithm,
tracking the closest hit t > t_min and optionally interpolating vertex normals
(nrm) across barycentric coordinates (u, v).


**/


#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "NP.hh"
#include "scuda.h"
#include "squad.h"

struct stri_hit
{
    bool hit = false;
    float t = std::numeric_limits<float>::infinity();
    float u = 0.0f;
    float v = 0.0f;
    int tri_idx = -1;
    float3 pos = make_float3(0.0f, 0.0f, 0.0f);
    float3 nrm = make_float3(0.0f, 0.0f, 0.0f); // Interpolated vertex normal if nrm != nullptr
};

namespace stri_cpu
{

inline double3 to_d3(const float* p)
{
    return make_double3(
        static_cast<double>(p[0]),
        static_cast<double>(p[1]),
        static_cast<double>(p[2])
    );
}

inline float3 to_f3(double3 d)
{
    return make_float3(
        static_cast<float>(d.x),
        static_cast<float>(d.y),
        static_cast<float>(d.z)
    );
}

inline double3 sub_d3(double3 a, double3 b)
{
    return make_double3(a.x - b.x, a.y - b.y, a.z - b.z);
}

inline double3 add_d3(double3 a, double3 b)
{
    return make_double3(a.x + b.x, a.y + b.y, a.z + b.z);
}

inline double3 mul_d3(double3 a, double s)
{
    return make_double3(a.x * s, a.y * s, a.z * s);
}

inline double dot_d3(double3 a, double3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline double3 cross_d3(double3 a, double3 b)
{
    return make_double3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

// Moller-Trumbore ray-triangle test in double precision.
// Back-face culling is disabled (two-sided) by default to match typical CSG/mesh checks.
inline bool intersect_tri_mt(
    double3 orig,
    double3 dir,
    double3 v0,
    double3 v1,
    double3 v2,
    double t_min,
    double t_max,
    double& out_t,
    double& out_u,
    double& out_v,
    bool cull_backface = false
)
{
    constexpr double kEps = 1e-12;

    const double3 e1 = sub_d3(v1, v0);
    const double3 e2 = sub_d3(v2, v0);

    const double3 pvec = cross_d3(dir, e2);
    const double det = dot_d3(e1, pvec);

    if (cull_backface)
    {
        if (det <= kEps) return false;
    }
    else
    {
        if (std::fabs(det) <= kEps) return false;
    }

    const double inv_det = 1.0 / det;
    const double3 tvec = sub_d3(orig, v0);

    const double u = dot_d3(tvec, pvec) * inv_det;
    if (u < -1e-7 || u > 1.0 + 1e-7) return false;

    const double3 qvec = cross_d3(tvec, e1);
    const double v = dot_d3(dir, qvec) * inv_det;
    if (v < -1e-7 || (u + v) > 1.0 + 1e-7) return false;

    const double t = dot_d3(e2, qvec) * inv_det;
    if (t < t_min || t > t_max) return false;

    out_t = t;
    out_u = u;
    out_v = v;
    return true;
}

template<typename TriIdxT = int32_t>
inline stri_hit trace_closest(
    const NP* tri,
    const NP* vtx,
    const NP* nrm,
    float3 orig_f,
    float3 dir_f,
    float t_min = 0.0f,
    float t_max = std::numeric_limits<float>::infinity(),
    bool cull_backface = false
)
{
    stri_hit best;
    if (!tri || !vtx || tri->shape.size() < 2 || vtx->shape.size() < 2)
    {
        return best;
    }

    const std::size_t n_tris = static_cast<std::size_t>(tri->shape[0]);
    const std::size_t n_verts = static_cast<std::size_t>(vtx->shape[0]);

    const TriIdxT* tri_ptr = reinterpret_cast<const TriIdxT*>(tri->bytes());
    const float* vtx_ptr = reinterpret_cast<const float*>(vtx->bytes());
    const float* nrm_ptr = (nrm && nrm->shape.size() >= 2 && static_cast<std::size_t>(nrm->shape[0]) == n_verts)
        ? reinterpret_cast<const float*>(nrm->bytes())
        : nullptr;

    const double3 orig = to_d3(&orig_f.x);
    const double3 dir = to_d3(&dir_f.x);

    double best_t = static_cast<double>(t_max);
    double best_u = 0.0;
    double best_v = 0.0;
    int best_idx = -1;

    for (std::size_t i = 0; i < n_tris; ++i)
    {
        const std::size_t i0 = static_cast<std::size_t>(tri_ptr[3 * i + 0]);
        const std::size_t i1 = static_cast<std::size_t>(tri_ptr[3 * i + 1]);
        const std::size_t i2 = static_cast<std::size_t>(tri_ptr[3 * i + 2]);

        if (i0 >= n_verts || i1 >= n_verts || i2 >= n_verts) continue;

        const double3 v0 = to_d3(vtx_ptr + 3 * i0);
        const double3 v1 = to_d3(vtx_ptr + 3 * i1);
        const double3 v2 = to_d3(vtx_ptr + 3 * i2);

        double hit_t = 0.0, hit_u = 0.0, hit_v = 0.0;
        if (intersect_tri_mt(orig, dir, v0, v1, v2, static_cast<double>(t_min), best_t, hit_t, hit_u, hit_v, cull_backface))
        {
            best_t = hit_t;
            best_u = hit_u;
            best_v = hit_v;
            best_idx = static_cast<int>(i);
        }
    }

    if (best_idx >= 0)
    {
        best.hit = true;
        best.t = static_cast<float>(best_t);
        best.u = static_cast<float>(best_u);
        best.v = static_cast<float>(best_v);
        best.tri_idx = best_idx;

        const double3 hit_pos = add_d3(orig, mul_d3(dir, best_t));
        best.pos = to_f3(hit_pos);

        if (nrm_ptr)
        {
            const std::size_t i0 = static_cast<std::size_t>(tri_ptr[3 * best_idx + 0]);
            const std::size_t i1 = static_cast<std::size_t>(tri_ptr[3 * best_idx + 1]);
            const std::size_t i2 = static_cast<std::size_t>(tri_ptr[3 * best_idx + 2]);

            const double3 n0 = to_d3(nrm_ptr + 3 * i0);
            const double3 n1 = to_d3(nrm_ptr + 3 * i1);
            const double3 n2 = to_d3(nrm_ptr + 3 * i2);

            const double w = 1.0 - best_u - best_v;
            const double3 interp = add_d3(
                add_d3(mul_d3(n0, w), mul_d3(n1, best_u)),
                mul_d3(n2, best_v)
            );
            const double len = std::sqrt(dot_d3(interp, interp));
            best.nrm = (len > 0.0) ? to_f3(mul_d3(interp, 1.0 / len)) : make_float3(0.0f, 0.0f, 0.0f);
        }
    }

    return best;
}

} // namespace stri_cpu



