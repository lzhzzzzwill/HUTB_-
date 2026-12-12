// common.h — math, scene, env for the Atlas CPU renderer
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <thread>
#include <atomic>

static const float PI = 3.14159265358979f;
static const float INV_PI = 0.318309886183791f;

struct V3 {
    float x = 0, y = 0, z = 0;
    V3() {}
    V3(float a, float b, float c) : x(a), y(b), z(c) {}
    explicit V3(float s) : x(s), y(s), z(s) {}
};
static inline V3 operator+(const V3& a, const V3& b) { return V3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline V3 operator-(const V3& a, const V3& b) { return V3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline V3 operator*(const V3& a, const V3& b) { return V3(a.x * b.x, a.y * b.y, a.z * b.z); }
static inline V3 operator*(const V3& a, float s) { return V3(a.x * s, a.y * s, a.z * s); }
static inline V3 operator*(float s, const V3& a) { return V3(a.x * s, a.y * s, a.z * s); }
static inline V3 operator/(const V3& a, float s) { return V3(a.x / s, a.y / s, a.z / s); }
static inline V3 operator-(const V3& a) { return V3(-a.x, -a.y, -a.z); }
static inline V3& operator+=(V3& a, const V3& b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
static inline V3& operator*=(V3& a, float s) { a.x *= s; a.y *= s; a.z *= s; return a; }
static inline float dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V3 cross(const V3& a, const V3& b) {
    return V3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static inline float length(const V3& a) { return std::sqrt(dot(a, a)); }
static inline V3 normalize(const V3& a) { float l = length(a); return l > 1e-12f ? a / l : V3(0, 1, 0); }
static inline V3 vabs(const V3& a) { return V3(std::fabs(a.x), std::fabs(a.y), std::fabs(a.z)); }
static inline V3 lerp(const V3& a, const V3& b, float t) { return a + (b - a) * t; }
static inline float clampf(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
static inline float sat(float x) { return clampf(x, 0.f, 1.f); }
static inline float smoothstepf(float a, float b, float x) {
    float t = sat((x - a) / (b - a + 1e-20f));
    return t * t * (3.f - 2.f * t);
}
static inline float maxc(const V3& a) { return std::max(a.x, std::max(a.y, a.z)); }
static inline float lum(const V3& a) { return 0.2126f * a.x + 0.7152f * a.y + 0.0722f * a.z; }

// column-major 4x4 (three.js convention): m[col*4 + row]
struct M4 {
    float m[16];
    static M4 identity() { M4 r; memset(r.m, 0, sizeof(r.m)); r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1; return r; }
};
static inline V3 xformPoint(const M4& a, const V3& p, float* w = nullptr) {
    float x = a.m[0] * p.x + a.m[4] * p.y + a.m[8] * p.z + a.m[12];
    float y = a.m[1] * p.x + a.m[5] * p.y + a.m[9] * p.z + a.m[13];
    float z = a.m[2] * p.x + a.m[6] * p.y + a.m[10] * p.z + a.m[14];
    float ww = a.m[3] * p.x + a.m[7] * p.y + a.m[11] * p.z + a.m[15];
    if (w) *w = ww;
    return V3(x, y, z);
}
static inline V3 xformDir(const M4& a, const V3& p) {
    return V3(a.m[0] * p.x + a.m[4] * p.y + a.m[8] * p.z,
              a.m[1] * p.x + a.m[5] * p.y + a.m[9] * p.z,
              a.m[2] * p.x + a.m[6] * p.y + a.m[10] * p.z);
}
static inline M4 mul(const M4& a, const M4& b) {
    M4 r;
    for (int c = 0; c < 4; c++)
        for (int rr = 0; rr < 4; rr++) {
            float s = 0;
            for (int k = 0; k < 4; k++) s += a.m[k * 4 + rr] * b.m[c * 4 + k];
            r.m[c * 4 + rr] = s;
        }
    return r;
}

// ------------------------------------------------------------------ materials
enum MatType { MAT_PBR = 0, MAT_WATER = 1, MAT_EMISSIVE = 2, MAT_BUILDING = 3, MAT_CLOTH = 4, MAT_VINYL = 5 };

struct Material {
    V3 albedo{0.6f, 0.6f, 0.6f};
    V3 emissive{0, 0, 0};
    V3 aux{0, 0, 0};
    float rough = 0.5f;
    float metal = 0.f;
    float opacity = 1.f;
    int type = MAT_PBR;
    int blend = 0;  // 1 = additive pass
};

struct Mesh {
    int vCount = 0, iCount = 0, mat = 0, flags = 0;
    std::vector<V3> pos, nrm;
    std::vector<float> uv;
    std::vector<uint32_t> idx;
};

struct Instance {
    int mesh = 0;
    M4 model = M4::identity();
    bool dynamic = false;
    int dynIndex = -1;
};

struct CameraFrame {
    M4 view = M4::identity();
    M4 proj = M4::identity();
    V3 pos;
    float focus = 10.f, aperture = 0.1f, exposure = 1.f, time = 0.f;
};

struct Scene {
    std::vector<Mesh> meshes;
    std::vector<Material> mats;
    std::vector<Instance> insts;
    std::vector<CameraFrame> cams;
    int dynCount = 0;
    int waterDim = 0;
    float oceanX = 400.f, oceanZ = 400.f;
    std::vector<std::vector<float>> water;  // per frame, dim*dim
    std::vector<std::vector<M4>> dyn;       // [frame][dynIndex]
};

// ---------------------------------------------------------------------- env
struct PLight { V3 pos; V3 color; float intensity = 1.f; float radius = 3.f; };

struct Env {
    std::vector<PLight> lights;
    V3 discC{0, 0.73f, 0};
    V3 discAxis{0, 1, 0};
    float discR = 1.5f;
    V3 sunDir{-0.35f, 0.42f, -0.84f};
    V3 sunColor{1.f, 0.86f, 0.68f};
    float sunIntensity = 6.f;
    V3 zenith{0.10f, 0.20f, 0.42f};
    V3 horizon{0.85f, 0.66f, 0.46f};
    V3 ground{0.10f, 0.09f, 0.08f};
    float ambient = 1.0f;
    float fogDensity = 0.006f;
    float fogHeight = 40.f;
    float fogFalloff = 0.06f;
    float cloudCover = 0.35f;
    float cloudScale = 1.0f;
    V3 cloudColor{0.55f, 0.55f, 0.62f};
    float starIntensity = 0.f;
    float galaxy = 0.f;
    float exposure = 1.0f;
    float sunDisc = 1.0f;
    float waterRough = 0.10f;
    V3 waterDeep{0.012f, 0.035f, 0.05f};
    float caustic = 1.0f;
    float vignette = 0.35f;
    float grain = 0.035f;
    float bloom = 0.55f;
    float dofScale = 1.0f;
    float ao = 0.8f;
    float flare = 0.0f;
    float haze = 0.0f;
    V3 hazeColor{1.0f, 0.72f, 0.42f};
    float godrays = 0.f;
    float rain = 0.f;
    float snow = 0.f;
    float dust = 0.f;
    V3 dustColor{1.f, 0.9f, 0.72f};
    float dustSize = 0.6f;
    V3 particleBox{10, 6, 10};
    V3 particleCenter{0, 0, 0};
    V3 shadowCenter{0, 0, 0};
    float shadowRadius = 0.f;
    float motionBlur = 0.f;
    float chroma = 0.6f;
    V3 lift{0.006f, 0.008f, 0.012f};
    V3 gain{1.02f, 1.0f, 0.98f};
    V3 liftColor{0.0f, 0.02f, 0.05f};
    int debugAO = 0;
    int frameIndex = 0;
    int frameCount = 0;
};
