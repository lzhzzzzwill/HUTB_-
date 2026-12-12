#pragma once
#include <cmath>
#include <array>

// --------------------------------------------------------------------------
// 基础三维数学：Vec3 / Mat4（行主序），透视投影与观察矩阵
// --------------------------------------------------------------------------

struct Vec3 {
    float x = 0, y = 0, z = 0;
    Vec3() {}
    Vec3(float x, float y, float z) : x(x), y(y), z(z) {}

    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator-(void) const { return {-x, -y, -z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
    Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }

    float dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    Vec3 cross(const Vec3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    float length() const { return std::sqrt(x * x + y * y + z * z); }
    Vec3 normalize() const {
        float l = length();
        return l > 1e-8 ? *this / l : Vec3(0, 0, 0);
    }
};

struct Mat4 {
    std::array<float, 16> m{};  // 行主序

    static Mat4 identity() {
        Mat4 r;
        for (int i = 0; i < 4; ++i) r.m[i * 4 + i] = 1.0f;
        return r;
    }

    static Mat4 perspective(float fovDeg, float aspect, float near, float far) {
        float f = 1.0f / std::tan(fovDeg * 3.14159265f / 360.0f);
        Mat4 r;
        r.m[0] = f / aspect;  r.m[5] = f;
        r.m[10] = (far + near) / (near - far);
        r.m[11] = 2.0f * far * near / (near - far);
        r.m[14] = -1.0f;
        return r;
    }

    static Mat4 lookAt(const Vec3& eye, const Vec3& target, const Vec3& up) {
        Vec3 f = (target - eye).normalize();
        Vec3 s = f.cross(up).normalize();
        Vec3 u = s.cross(f);
        Mat4 r;
        r.m[0] = s.x;  r.m[1] = s.y;  r.m[2] = s.z;   r.m[3] = -s.dot(eye);
        r.m[4] = u.x;  r.m[5] = u.y;  r.m[6] = u.z;   r.m[7] = -u.dot(eye);
        r.m[8] = -f.x; r.m[9] = -f.y; r.m[10] = -f.z; r.m[11] = f.dot(eye);
        r.m[15] = 1.0f;
        return r;
    }

    // 列向量 v' = M * v（齐次 w=1）
    Vec3 transform(const Vec3& p) const {
        float x = m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3];
        float y = m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7];
        float z = m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11];
        float w = m[12] * p.x + m[13] * p.y + m[14] * p.z + m[15];
        if (std::fabs(w) > 1e-8) { x /= w; y /= w; z /= w; }
        return {x, y, z};
    }
};

inline float clampf(float v, float a, float b) { return v < a ? a : v > b ? b : v; }
inline float clamp01(float v) { return clampf(v, 0, 1); }
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
inline Vec3 lerp(const Vec3& a, const Vec3& b, float t) {
    return a + (b - a) * t;
}
