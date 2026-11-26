#include "render/mesh.hpp"
#include "test.hpp"

using namespace tw;

namespace {

Vec3 vertex(const Mesh& m, u32 i) {
    return {m.px[i], m.py[i], m.pz[i]};
}
Vec3 normal(const Mesh& m, u32 i) {
    return {m.nx[i], m.ny[i], m.nz[i]};
}

// Every non-degenerate triangle must be wound CCW as seen from the side its vertex normals
// point to (the pipeline culls clockwise triangles), and every index must be in range.
bool winding_matches_normals(const Mesh& m) {
    for (u32 t = 0; t < m.triangle_count(); ++t) {
        const u32 a = m.indices[3 * t], b = m.indices[3 * t + 1], c = m.indices[3 * t + 2];
        if (a >= m.vertex_count() || b >= m.vertex_count() || c >= m.vertex_count()) return false;
        const Vec3 g = cross(vertex(m, b) - vertex(m, a), vertex(m, c) - vertex(m, a));
        if (dot(g, g) < 1e-12f) continue;
        if (dot(g, normal(m, a) + normal(m, b) + normal(m, c)) <= 0.0f) return false;
    }
    return true;
}

// Signed volume via the divergence theorem: positive iff a closed mesh is wound outwards.
float signed_volume(const Mesh& m) {
    double v = 0.0;
    for (u32 t = 0; t < m.triangle_count(); ++t) {
        const Vec3 a = vertex(m, m.indices[3 * t]), b = vertex(m, m.indices[3 * t + 1]),
                   c = vertex(m, m.indices[3 * t + 2]);
        v += double(dot(a, cross(b, c))) / 6.0;
    }
    return float(v);
}

} // namespace

TW_TEST(mesh_primitives_wind_outwards) {
    const Mesh sphere = make_uv_sphere(1.0f, 12, 16);
    const Mesh cyl = make_cylinder(1.0f, 0.7f, 2.0f, 16, true);
    const Mesh cone = make_cylinder(1.0f, 0.0f, 2.0f, 16, true);
    const Mesh box = make_box({1.0f, 2.0f, 3.0f});
    const Mesh gem = make_bipyramid(6, 0.5f, 2.0f, 0.5f);
    for (const Mesh* m : {&sphere, &cyl, &cone, &box, &gem}) {
        TW_EXPECT(m->triangle_count() > 0);
        TW_EXPECT(winding_matches_normals(*m));
        TW_EXPECT(signed_volume(*m) > 0.0f);
    }
    TW_EXPECT_NEAR(signed_volume(box), 48.0f, 1e-3f);
    TW_EXPECT_NEAR(signed_volume(sphere), 4.0f / 3.0f * kPi, 0.25f); // faceted: slightly smaller
    TW_EXPECT(winding_matches_normals(make_cylinder(1.0f, 1.0f, 1.0f, 8, false)));
}

TW_TEST(heightfield_follows_function_and_faces_up) {
    const Mesh h = make_heightfield(4.0f, 8, [](float x, float z) { return 0.25f * x + 0.5f * z; });
    TW_EXPECT(winding_matches_normals(h));
    for (u32 i = 0; i < h.vertex_count(); ++i) {
        TW_EXPECT_NEAR(h.py[i], 0.25f * h.px[i] + 0.5f * h.pz[i], 1e-5f);
        TW_EXPECT_NEAR(h.nx[i], -0.25f / std::sqrt(1.3125f), 1e-4f);
    }
}

TW_TEST(append_mesh_transforms_and_offsets_indices) {
    Mesh dst = make_box({1.0f, 1.0f, 1.0f});
    const u32 v0 = dst.vertex_count(), t0 = dst.triangle_count();
    append_mesh(dst, make_box({1.0f, 1.0f, 1.0f}),
                translate({10.0f, 0.0f, 0.0f}) * rotate_y(0.3f) * scale(2.0f));
    TW_EXPECT(dst.vertex_count() == 2 * v0);
    TW_EXPECT(dst.triangle_count() == 2 * t0);
    TW_EXPECT(winding_matches_normals(dst));
    TW_EXPECT_NEAR(signed_volume(dst), 8.0f + 64.0f, 1e-2f);
    for (u32 i = v0; i < dst.vertex_count(); ++i) {
        TW_EXPECT(dst.px[i] > 6.0f);
        TW_EXPECT_NEAR(length(normal(dst, i)), 1.0f, 1e-5f);
    }
}
