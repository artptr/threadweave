#include "math/mat4.hpp"
#include "test.hpp"

using namespace tw;

TW_TEST(mat4_identity_is_neutral) {
    const Mat4 m = rotate_y(0.7f) * translate({1, 2, 3});
    const Mat4 a = Mat4::identity() * m;
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) TW_EXPECT_NEAR(a.m[c][r], m.m[c][r], 0.0);
}

TW_TEST(mat4_translate_then_rotate_order) {
    // Column vectors: (R * T) p rotates the translated point.
    const Vec3 p = transform_point(rotate_z(kPi / 2) * translate({1, 0, 0}), {0, 0, 0});
    TW_EXPECT_NEAR(p.x, 0.0f, 1e-6f);
    TW_EXPECT_NEAR(p.y, 1.0f, 1e-6f);
}

TW_TEST(look_at_maps_target_to_negative_z) {
    const Mat4 v = look_at({3, 4, 5}, {0, 1, 0}, {0, 1, 0});
    const Vec3 t = transform_point(v, {0, 1, 0});
    TW_EXPECT_NEAR(t.x, 0.0f, 1e-5f);
    TW_EXPECT_NEAR(t.y, 0.0f, 1e-5f);
    TW_EXPECT(t.z < 0.0f);
    TW_EXPECT_NEAR(-t.z, length(Vec3{3, 3, 5}), 1e-5f);
}

TW_TEST(reverse_z_projection_range) {
    const float n = 0.1f;
    const Mat4 p = perspective_reverse_z(1.0f, 16.0f / 9.0f, n);
    const Vec4 at_near = p * Vec4{0, 0, -n, 1};
    const Vec4 far = p * Vec4{0, 0, -1000.0f, 1};
    TW_EXPECT_NEAR(at_near.z / at_near.w, 1.0f, 1e-6f);
    TW_EXPECT(far.z / far.w > 0.0f && far.z / far.w < 1e-3f);
    // Points behind the near plane fail the near clip test (z <= w).
    const Vec4 behind = p * Vec4{0, 0, -n * 0.5f, 1};
    TW_EXPECT(behind.z > behind.w);
}
