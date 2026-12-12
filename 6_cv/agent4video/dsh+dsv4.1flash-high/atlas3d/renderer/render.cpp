// render.cpp — multi-threaded CPU deferred renderer for the Cloud Atlas 3D short.
// Pure CPU: tile-parallel rasterisation, deferred PBR shading, shadow maps,
// screen-space AO / god rays / DOF / motion blur / bloom, ACES grade.
#include "common.h"
#include <fstream>
#include <sstream>
#include <chrono>
#include <functional>

// --------------------------------------------------------------------- noise
static inline uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}
static inline float hashf(uint32_t x) { return (hash32(x) & 0xffffff) / 16777216.0f; }
static inline float hashf2(int x, int y) { return hashf((uint32_t)x * 73856093u ^ (uint32_t)y * 19349663u); }
static inline float hashf3(int x, int y, int z) {
    return hashf((uint32_t)x * 73856093u ^ (uint32_t)y * 19349663u ^ (uint32_t)z * 83492791u);
}
static float vnoise2(float x, float y) {
    int xi = (int)floorf(x), yi = (int)floorf(y);
    float xf = x - xi, yf = y - yi;
    float u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
    float a = hashf2(xi, yi), b = hashf2(xi + 1, yi), c = hashf2(xi, yi + 1), d = hashf2(xi + 1, yi + 1);
    return a * (1 - u) * (1 - v) + b * u * (1 - v) + c * (1 - u) * v + d * u * v;
}
static float fbm2(float x, float y, int oct = 5) {
    float s = 0, a = 0.5f, f = 1.f;
    for (int i = 0; i < oct; i++) { s += a * vnoise2(x * f, y * f); f *= 2.03f; a *= 0.5f; }
    return s;
}

// --------------------------------------------------------------------- scene
static bool loadScene(const char* path, Scene& sc) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return false; }
    char magic[8];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "ATLS3D01", 8) != 0) {
        fprintf(stderr, "bad magic in %s\n", path); fclose(f); return false;
    }
    uint32_t meshCount = 0, matCount = 0, instCount = 0, frameCount = 0, dynCount = 0, waterDim = 0;
    float ox = 0, oz = 0;
    auto rd = [&](void* p, size_t n) { if (fread(p, 1, n, f) != n) { fprintf(stderr, "short read\n"); exit(1); } };
    rd(&meshCount, 4); rd(&matCount, 4); rd(&instCount, 4); rd(&frameCount, 4);
    rd(&dynCount, 4); rd(&waterDim, 4); rd(&ox, 4); rd(&oz, 4);
    sc.meshes.resize(meshCount);
    sc.mats.resize(matCount);
    sc.insts.resize(instCount);
    sc.cams.resize(frameCount);
    sc.dynCount = dynCount;
    sc.waterDim = waterDim;
    sc.oceanX = ox; sc.oceanZ = oz;
    for (auto& m : sc.meshes) {
        int32_t vc, ic, mat, flags;
        rd(&vc, 4); rd(&ic, 4); rd(&mat, 4); rd(&flags, 4);
        m.vCount = vc; m.iCount = ic; m.mat = mat; m.flags = flags;
        m.pos.resize(vc); m.nrm.resize(vc); m.uv.resize(vc * 2); m.idx.resize(ic);
        rd(m.pos.data(), sizeof(V3) * vc);
        rd(m.nrm.data(), sizeof(V3) * vc);
        rd(m.uv.data(), sizeof(float) * vc * 2);
        rd(m.idx.data(), sizeof(uint32_t) * ic);
    }
    for (auto& mm : sc.mats) {
        float alb[3], emi[3], aux[3];
        int32_t type, blend;
        rd(alb, 12); rd(&mm.rough, 4); rd(&mm.metal, 4); rd(emi, 12);
        rd(&type, 4); rd(&mm.opacity, 4); rd(aux, 12); rd(&blend, 4);
        mm.albedo = V3(alb[0], alb[1], alb[2]);
        mm.emissive = V3(emi[0], emi[1], emi[2]);
        mm.aux = V3(aux[0], aux[1], aux[2]);
        mm.type = type; mm.blend = blend;
    }
    for (auto& in : sc.insts) {
        int32_t mi, dyn;
        rd(&mi, 4); rd(&dyn, 4); rd(in.model.m, 64);
        in.mesh = mi; in.dynIndex = dyn; in.dynamic = dyn >= 0;
    }
    // dynamic matrices per frame
    if (dynCount) {
        sc.dyn.assign(frameCount, std::vector<M4>(dynCount));
        std::vector<float> tmp(16);
        for (uint32_t fr = 0; fr < frameCount; fr++)
            for (uint32_t d = 0; d < dynCount; d++) {
                rd(tmp.data(), 64);
                memcpy(sc.dyn[fr][d].m, tmp.data(), 64);
            }
    }
    // cameras
    for (auto& c : sc.cams) {
        rd(c.view.m, 64); rd(c.proj.m, 64);
        rd(&c.focus, 4); rd(&c.aperture, 4); rd(&c.exposure, 4); rd(&c.time, 4);
        // camera world position = inverse(view) translation
        const float* m = c.view.m;
        // view is world->cam; cam pos = -R^T * t
        V3 t(m[12], m[13], m[14]);
        c.pos = V3(-(m[0] * t.x + m[1] * t.y + m[2] * t.z),
                   -(m[4] * t.x + m[5] * t.y + m[6] * t.z),
                   -(m[8] * t.x + m[9] * t.y + m[10] * t.z));
    }
    if (waterDim > 0) {
        size_t n = (size_t)waterDim * waterDim;
        sc.water.resize(frameCount);
        std::vector<float> tmp(n);
        for (uint32_t fr = 0; fr < frameCount; fr++) {
            rd(tmp.data(), sizeof(float) * n);
            sc.water[fr] = tmp;
        }
    }
    fclose(f);
    return true;
}

// ----------------------------------------------------------------------- env
static void loadEnv(const char* path, Env& e) {
    std::ifstream in(path);
    if (!in) { fprintf(stderr, "cannot open env %s\n", path); return; }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string k; ss >> k;
        auto f3 = [&](V3& v) { ss >> v.x >> v.y >> v.z; };
        auto f1 = [&](float& v) { ss >> v; };
        auto i1 = [&](float& v) { ss >> v; };
        if (k == "sun") f3(e.sunDir);
        else if (k == "sunColor") f3(e.sunColor);
        else if (k == "sunIntensity") f1(e.sunIntensity);
        else if (k == "zenith") f3(e.zenith);
        else if (k == "horizon") f3(e.horizon);
        else if (k == "ground") f3(e.ground);
        else if (k == "ambient") f1(e.ambient);
        else if (k == "fogDensity") f1(e.fogDensity);
        else if (k == "fogHeight") f1(e.fogHeight);
        else if (k == "fogFalloff") f1(e.fogFalloff);
        else if (k == "cloudCover") f1(e.cloudCover);
        else if (k == "cloudScale") f1(e.cloudScale);
        else if (k == "cloudColor") f3(e.cloudColor);
        else if (k == "starIntensity") f1(e.starIntensity);
        else if (k == "galaxy") f1(e.galaxy);
        else if (k == "exposure") f1(e.exposure);
        else if (k == "sunDisc") f1(e.sunDisc);
        else if (k == "waterRough") f1(e.waterRough);
        else if (k == "waterDeep") f3(e.waterDeep);
        else if (k == "caustic") f1(e.caustic);
        else if (k == "vignette") f1(e.vignette);
        else if (k == "grain") f1(e.grain);
        else if (k == "bloom") f1(e.bloom);
        else if (k == "dofScale") f1(e.dofScale);
        else if (k == "ao") f1(e.ao);
        else if (k == "flare") f1(e.flare);
        else if (k == "haze") f1(e.haze);
        else if (k == "hazeColor") f3(e.hazeColor);
        else if (k == "godrays") f1(e.godrays);
        else if (k == "rain") f1(e.rain);
        else if (k == "snow") f1(e.snow);
        else if (k == "dust") f1(e.dust);
        else if (k == "dustColor") f3(e.dustColor);
        else if (k == "dustSize") f1(e.dustSize);
        else if (k == "particleBox") f3(e.particleBox);
        else if (k == "particleCenter") f3(e.particleCenter);
        else if (k == "motionBlur") f1(e.motionBlur);
        else if (k == "chroma") f1(e.chroma);
        else if (k == "lift") f3(e.lift);
        else if (k == "gain") f3(e.gain);
        else if (k == "liftColor") f3(e.liftColor);
        else if (k == "shadowRadius") f1(e.shadowRadius);
        else if (k == "shadowCenter") f3(e.shadowCenter);
        else if (k == "debugAO") f1(*(float*)&e.debugAO);
        else if (k == "discC") { ss >> e.discC.x >> e.discC.y >> e.discC.z; ss >> e.discR; }
        else if (k == "light") {
            PLight L; ss >> L.pos.x >> L.pos.y >> L.pos.z >> L.color.x >> L.color.y >> L.color.z
                       >> L.intensity >> L.radius;
            if (e.lights.size() < 12) e.lights.push_back(L);
        }
    }
    e.sunDir = normalize(e.sunDir);
}

// add shadow params to Env (declared here to keep common.h lean)
static V3 g_shadowCenter{0, 0, 0};
static float g_shadowRadius = 40.f;

// ------------------------------------------------------------------ sky model
static V3 skyColor(const Env& e, V3 d, int oct = 5) {
    float up = sat(d.y);
    float t = smoothstepf(0.0f, 0.32f, up);
    t = powf(t, 0.85f);
    V3 col = lerp(e.horizon, e.zenith, t);
    if (d.y < 0) col = lerp(e.horizon, e.ground, sat(-d.y * 3.f));
    // sun glow
    float cd = sat(dot(d, normalize(e.sunDir)) * 0.5f + 0.5f);
    col += e.sunColor * (powf(cd, 12.f) * 0.35f + powf(cd, 220.f) * 2.0f) * e.sunIntensity * 0.12f;
    if (e.sunDisc > 0) {
        float ang = dot(d, normalize(e.sunDir));
        col += e.sunColor * smoothstepf(0.99965f, 0.99985f, ang) * e.sunIntensity * 2.4f * e.sunDisc;
    }
    // clouds
    if (e.cloudCover > 0.001f && d.y > 0.01f) {
        float inv = 1.f / std::max(d.y, 0.02f);
        float u = d.x * inv * e.cloudScale;
        float v = d.z * inv * e.cloudScale;
        float n = fbm2(u * 0.35f, v * 0.55f, 6);
        float cov = smoothstepf(1.f - e.cloudCover, 1.05f - e.cloudCover, n);
        float lit = smoothstepf(-0.2f, 0.6f, dot(normalize(V3(d.x, 0.35f, d.z)), normalize(e.sunDir)));
        V3 cc = e.cloudColor * (0.35f + 0.9f * lit);
        cc += e.sunColor * powf(sat(dot(d, normalize(e.sunDir))), 6.f) * 0.8f;
        col = lerp(col, cc, cov * 0.85f * smoothstepf(0.f, 0.12f, d.y));
    }
    // warm haze hugging the horizon
    col = lerp(e.horizon * 1.25f, col, smoothstepf(0.f, 0.10f, d.y));
    // stars + galaxy
    if (e.starIntensity > 0.001f && d.y > -0.2f) {
        float th = atan2(d.z, d.x), ph = asinf(clampf(d.y, -1.f, 1.f));
        float su = th * 300.f, sv = ph * 300.f;
        int ci = (int)floorf(su), cj = (int)floorf(sv);
        float h = hashf3(ci, cj, 7);
        float fx = su - ci - 0.5f, fy = sv - cj - 0.5f;
        float r2 = fx * fx + fy * fy;
        float star = h > 0.9905f ? expf(-r2 * 20.f) * (0.25f + 2.4f * (h - 0.9905f) / 0.0095f) : 0.f;
        star *= smoothstepf(-0.06f, 0.25f, d.y);
        V3 sc = V3(0.85f, 0.9f, 1.0f) * star * e.starIntensity * 1.6f;
        // milky way band
        if (e.galaxy > 0.001f) {
            V3 axis = normalize(V3(0.92f, 0.22f, -0.20f));
            float band = expf(-powf(dot(d, axis) / 0.26f, 2.f));
            float dust = fbm2(su * 0.12f + 3.f, sv * 0.12f, 6);
            float dust2 = fbm2(su * 0.45f, sv * 0.45f + 7.f, 4);
            float g = band * (0.35f + 0.65f * dust) * (0.45f + 0.55f * dust2);
            sc += V3(0.62f, 0.68f, 0.86f) * g * e.galaxy * 0.55f;
            float h2 = hashf3((int)(su * 2.2f), (int)(sv * 2.2f), 3);
            sc += V3(0.8f, 0.86f, 1.0f) * band * (h2 > 0.985f ? 2.2f : 0.f) * e.galaxy * 0.5f;
        }
        col += sc;
    }
    return col;
}

static V3 skyIrr(const Env& e, V3 n) {
    // cheap irradiance: mix of ground/zenith + sun bounce
    float up = sat(n.y * 0.5f + 0.5f);
    V3 amb = lerp(e.ground, e.zenith, up) * 1.1f + e.horizon * 0.18f;
    return amb;
}

// ------------------------------------------------------------------ shadowmap
struct ShadowMap {
    int N = 2048;
    std::vector<float> depth;
    M4 viewProj = M4::identity();
    void init(int n) { N = n; depth.assign((size_t)n * n, 1e30f); }
};

static V3 sunSpacePoint(const M4& vp, const V3& p) { return xformPoint(vp, p); }

// rasterise depth for shadow map
static void renderShadow(ShadowMap& sm, Scene& sc, Env& e, const M4* dynModel, int frameIdx) {
    std::fill(sm.depth.begin(), sm.depth.end(), 1e30f);
    const int N = sm.N;
    for (auto& in : sc.insts) {
        const Mesh& me = sc.meshes[in.mesh];
        const Material& mm = sc.mats[me.mat];
        if (mm.blend == 1 || mm.type == MAT_EMISSIVE || (me.flags & 1)) continue;
        const M4& model = in.dynamic ? in.model : in.model;
        for (int t = 0; t < me.iCount; t += 3) {
            V3 lp[3];
            for (int k = 0; k < 3; k++) {
                V3 wp = xformPoint(model, me.pos[me.idx[t + k]]);
                lp[k] = xformPoint(sm.viewProj, wp);
            }
            float minx = std::min(lp[0].x, std::min(lp[1].x, lp[2].x));
            float maxx = std::max(lp[0].x, std::max(lp[1].x, lp[2].x));
            float miny = std::min(lp[0].y, std::min(lp[1].y, lp[2].y));
            float maxy = std::max(lp[0].y, std::max(lp[1].y, lp[2].y));
            float minz = std::min(lp[0].z, std::min(lp[1].z, lp[2].z));
            if (maxx < -1 || minx > 1 || maxy < -1 || miny > 1) continue;
            int x0 = (int)((minx * 0.5f + 0.5f) * N), x1 = (int)((maxx * 0.5f + 0.5f) * N) + 1;
            int y0 = (int)((miny * 0.5f + 0.5f) * N), y1 = (int)((maxy * 0.5f + 0.5f) * N) + 1;
            x0 = std::max(0, x0); y0 = std::max(0, y0); x1 = std::min(N - 1, x1); y1 = std::min(N - 1, y1);
            float area = (lp[1].x - lp[0].x) * (lp[2].y - lp[0].y) - (lp[2].x - lp[0].x) * (lp[1].y - lp[0].y);
            if (fabsf(area) < 1e-12f) continue;
            float inva = 1.f / area;
            for (int y = y0; y <= y1; y++) {
                for (int x = x0; x <= x1; x++) {
                    float px = (x + 0.5f) / N * 2.f - 1.f, py = (y + 0.5f) / N * 2.f - 1.f;
                    float w0 = (lp[1].x - px) * (lp[2].y - py) - (lp[2].x - px) * (lp[1].y - py);
                    float w1 = (lp[2].x - px) * (lp[0].y - py) - (lp[0].x - px) * (lp[2].y - py);
                    float w2 = (lp[0].x - px) * (lp[1].y - py) - (lp[1].x - px) * (lp[0].y - py);
                    w0 *= inva; w1 *= inva; w2 *= inva;
                    if (w0 < 0 || w1 < 0 || w2 < 0) continue;
                    float z = w0 * lp[0].z + w1 * lp[1].z + w2 * lp[2].z;
                    float& d = sm.depth[(size_t)y * N + x];
                    if (z < d) d = z;
                }
            }
        }
    }
}

static float shadowAt(const ShadowMap& sm, const V3& wp, float bias) {
    V3 p = xformPoint(sm.viewProj, wp);
    float x = (p.x * 0.5f + 0.5f) * sm.N, y = (p.y * 0.5f + 0.5f) * sm.N;
    if (x < 1 || y < 1 || x > sm.N - 2 || y > sm.N - 2) return 1.f;
    int ix = (int)x, iy = (int)y;
    float acc = 0;
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++) {
            float d = sm.depth[(size_t)(iy + dy) * sm.N + (ix + dx)];
            acc += (p.z - bias <= d) ? 1.f : 0.f;
        }
    return acc / 9.f;
}

// --------------------------------------------------------------------- gbuffer
struct GBuf {
    int W = 0, H = 0;
    std::vector<float> depth;  // view distance (0 = sky)
    std::vector<float> pos, nrm, alb, prm, emi;
    void init(int w, int h) {
        W = w; H = h;
        size_t n = (size_t)w * h;
        depth.assign(n, 0.f);
        pos.resize(n * 3); nrm.resize(n * 3); alb.resize(n * 3); prm.resize(n * 4); emi.resize(n * 3);
    }
};

struct XVert {
    V3 world, nrm;
    float clip[4];
    float invw;
    float sx, sy;
};

// --------------------------------------------------------------------- sRGB
static inline float srgb2lin(float c) { return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f); }
static inline float lin2srgb(float c) { return c <= 0.0031308f ? c * 12.92f : 1.055f * powf(c, 1.f / 2.4f) - 0.055f; }

// ------------------------------------------------------------------- BRDF bits
static inline float D_GGX(float ndh, float a) {
    float a2 = a * a;
    float d = ndh * ndh * (a2 - 1.f) + 1.f;
    return a2 / (PI * d * d + 1e-9f);
}
static inline float V_SmithGGX(float ndv, float ndl, float a) {
    float a2 = a * a;
    float gv = ndl * sqrtf(ndv * ndv * (1 - a2) + a2);
    float gl = ndv * sqrtf(ndl * ndl * (1 - a2) + a2);
    return 0.5f / (gv + gl + 1e-6f);
}
static inline V3 F_Schlick(V3 f0, float u) {
    float f = powf(1.f - u, 5.f);
    return f0 + (V3(1, 1, 1) - f0) * f;
}

// --------------------------------------------------------------------- water
struct WaterField {
    int N = 0;
    float ox = 400, oz = 400;
    const float* h = nullptr;
    float sample(float u, float v) const {  // u,v in [0,1)
        if (!h) return 0.f;
        float x = u * N, y = v * N;
        int x0 = (int)floorf(x), y0 = (int)floorf(y);
        float fx = x - x0, fy = y - y0;
        auto at = [&](int i, int j) {
            i = ((i % N) + N) % N; j = ((j % N) + N) % N;
            return h[(size_t)j * N + i];
        };
        float a = at(x0, y0), b = at(x0 + 1, y0), c = at(x0, y0 + 1), d = at(x0 + 1, y0 + 1);
        return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
    }
};

// clip a triangle against the near plane (clip.w >= eps) -> up to 4 verts
static int W_ = 0, H_ = 0;
static int clipNear(const XVert in[3], XVert out[4], float eps = 0.05f) {
    int n = 0;
    for (int i = 0; i < 3; i++) {
        const XVert& a = in[i];
        const XVert& b = in[(i + 1) % 3];
        bool ina = a.clip[3] >= eps, inb = b.clip[3] >= eps;
        if (ina) out[n++] = a;
        if (ina != inb) {
            float t = (eps - a.clip[3]) / (b.clip[3] - a.clip[3] + 1e-12f);
            XVert v;
            v.world = a.world + (b.world - a.world) * t;
            v.nrm = a.nrm + (b.nrm - a.nrm) * t;
            for (int k = 0; k < 4; k++) v.clip[k] = a.clip[k] + (b.clip[k] - a.clip[k]) * t;
            v.invw = 1.f / std::max(v.clip[3], 1e-6f);
            v.sx = (v.clip[0] * v.invw * 0.5f + 0.5f) * (float)W_;
            v.sy = (1.f - (v.clip[1] * v.invw * 0.5f + 0.5f)) * (float)H_;
            out[n++] = v;
            if (n >= 4) break;
        }
    }
    return n;
}

// --------------------------------------------------------------------- render
struct Renderer {
    Scene* sc = nullptr;
    Env env;
    int W = 0, H = 0;
    GBuf gb;
    std::vector<float> hdr;  // 3 * W * H
    ShadowMap sm;
    std::vector<float> bloomA, bloomB;
    std::vector<uint8_t> out;
    std::vector<float> ao;
    int aoW = 1, aoH = 1;
    int nThreads = 8;

    void init(Scene& s, Env& e, int w, int h) {
        sc = &s; env = e; W = w; H = h; W_ = w; H_ = h;
        gb.init(w, h);
        ao.assign((size_t)w * h, 1.f);
        hdr.assign((size_t)w * h * 3, 0.f);
        sm.init(2048);
        nThreads = (int)std::thread::hardware_concurrency();
        if (nThreads <= 0) nThreads = 8;
    }

    void parallelRows(int y0, int y1, const std::function<void(int, int)>& fn) {
        int total = y1 - y0;
        if (total <= 0) return;
        int n = std::min(nThreads, total);
        std::vector<std::thread> th;
        int chunk = (total + n - 1) / n;
        for (int i = 0; i < n; i++) {
            int a = y0 + i * chunk, b = std::min(y1, a + chunk);
            th.emplace_back([&, a, b]() { fn(a, b); });
        }
        for (auto& t : th) t.join();
    }

    // ---- transform + displace vertices
    void transformMesh(const Mesh& me, const M4& model, const M4& vp, const WaterField& wf,
                       std::vector<XVert>& out, bool shadowPass, const M4& lightVP) {
        out.resize(me.vCount);
        const M4& xf = shadowPass ? lightVP : vp;
        for (int i = 0; i < me.vCount; i++) {
            V3 p = me.pos[i];
            V3 n = me.nrm[i];
            if ((me.flags & 1) && wf.h) {
                float u = me.uv[i * 2], v = me.uv[i * 2 + 1];
                float h = wf.sample(u, v);
                p.y += h;
                float e = 1.5f / wf.N * 400.f;
                float hx = wf.sample(u + 1.5f / wf.N, v) - wf.sample(u - 1.5f / wf.N, v);
                float hz = wf.sample(u, v + 1.5f / wf.N) - wf.sample(u, v - 1.5f / wf.N);
                V3 nn = normalize(V3(-hx / (2.f * e), 1.f, -hz / (2.f * e)));
                n = nn;
            }
            V3 w = xformPoint(model, p);
            out[i].world = w;
            out[i].nrm = normalize(xformDir(model, n));
            float clip[4];
            V3 c = xformPoint(xf, w, &clip[3]);
            clip[0] = c.x; clip[1] = c.y; clip[2] = c.z;
            memcpy(out[i].clip, clip, sizeof(clip));
            float ww = clip[3];
            out[i].invw = 1.f / std::max(ww, 1e-6f);
            out[i].sx = (clip[0] * out[i].invw * 0.5f + 0.5f) * W;
            out[i].sy = (1.f - (clip[1] * out[i].invw * 0.5f + 0.5f)) * H;
        }
    }

    // ---- rasterise into G-buffer (opaque)
    void rasterGBuffer(int frameIdx) {
        WaterField wf;
        if (sc->waterDim > 0 && frameIdx < (int)sc->water.size()) {
            wf.N = sc->waterDim; wf.h = sc->water[frameIdx].data();
            wf.ox = sc->oceanX; wf.oz = sc->oceanZ;
        }
        const CameraFrame& cam = sc->cams[frameIdx];
        M4 viewProj = mul(cam.proj, cam.view);
        // Each thread rasterises a band with its own scratch vertex buffer.
        parallelRows(0, H, [&](int y0, int y1) {
            std::vector<XVert> xv;
            for (auto& in : sc->insts) {
                const Mesh& me = sc->meshes[in.mesh];
                const Material& mm = sc->mats[me.mat];
                if (mm.blend == 1) continue;
                transformMesh(me, in.model, viewProj, wf, xv, false, M4::identity());
                for (int t = 0; t < me.iCount; t += 3) {
                    XVert tri[3] = {xv[me.idx[t]], xv[me.idx[t + 1]], xv[me.idx[t + 2]]};
                    XVert poly[4];
                    int np = clipNear(tri, poly);
                    if (np < 3) continue;
                    for (int sub = 1; sub + 1 < np; sub++) {
                    const XVert& v0 = poly[0]; const XVert& v1 = poly[sub]; const XVert& v2 = poly[sub + 1];
                    float minY = std::min(v0.sy, std::min(v1.sy, v2.sy));
                    float maxY = std::max(v0.sy, std::max(v1.sy, v2.sy));
                    if (maxY < y0 || minY >= y1) continue;
                    float minX = std::min(v0.sx, std::min(v1.sx, v2.sx));
                    float maxX = std::max(v0.sx, std::max(v1.sx, v2.sx));
                    int xa = std::max(0, (int)floorf(minX)), xb = std::min(W - 1, (int)ceilf(maxX));
                    int ya = std::max(y0, (int)floorf(minY)), yb = std::min(y1 - 1, (int)ceilf(maxY));
                    if (xa > xb || ya > yb) continue;
                    float area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v2.sx - v0.sx) * (v1.sy - v0.sy);
                    if (fabsf(area) < 1e-9f) continue;
                    float inva = 1.f / area;
                    for (int y = ya; y <= yb; y++) {
                        float py = y + 0.5f;
                        for (int x = xa; x <= xb; x++) {
                            float px = x + 0.5f;
                            float w0 = (v1.sx - px) * (v2.sy - py) - (v2.sx - px) * (v1.sy - py);
                            float w1 = (v2.sx - px) * (v0.sy - py) - (v0.sx - px) * (v2.sy - py);
                            float w2 = (v0.sx - px) * (v1.sy - py) - (v1.sx - px) * (v0.sy - py);
                            w0 *= inva; w1 *= inva; w2 *= inva;
                            if (w0 < 0 || w1 < 0 || w2 < 0) continue;
                            float invz = w0 * v0.invw + w1 * v1.invw + w2 * v2.invw;
                            if (invz <= 0) continue;
                            float z = 1.f / invz;  // 1/w
                            float wsum = (w0 * v0.invw + w1 * v1.invw + w2 * v2.invw);
                            float b0 = w0 * v0.invw / wsum, b1 = w1 * v1.invw / wsum, b2 = w2 * v2.invw / wsum;
                            size_t pi = (size_t)y * W + x;
                            if (gb.depth[pi] > 0.f && z >= gb.depth[pi]) continue;
                            V3 pos = v0.world * b0 + v1.world * b1 + v2.world * b2;
                            V3 nn = normalize(v0.nrm * b0 + v1.nrm * b1 + v2.nrm * b2);
                            if (mm.blend == 2) { /* alpha-test handled as opaque */ }
                            float ndv = dot(nn, normalize(cam.pos - pos));
                            if (ndv < 0.f && mm.type != MAT_CLOTH) nn = nn * -1.f;
                            gb.depth[pi] = z;
                            gb.pos[pi * 3] = pos.x; gb.pos[pi * 3 + 1] = pos.y; gb.pos[pi * 3 + 2] = pos.z;
                            gb.nrm[pi * 3] = nn.x; gb.nrm[pi * 3 + 1] = nn.y; gb.nrm[pi * 3 + 2] = nn.z;
                            gb.alb[pi * 3] = mm.albedo.x; gb.alb[pi * 3 + 1] = mm.albedo.y; gb.alb[pi * 3 + 2] = mm.albedo.z;
                            gb.prm[pi * 4] = mm.rough; gb.prm[pi * 4 + 1] = mm.metal;
                            gb.prm[pi * 4 + 2] = (float)mm.type; gb.prm[pi * 4 + 3] = mm.aux.x;
                            gb.emi[pi * 3] = mm.emissive.x; gb.emi[pi * 3 + 1] = mm.emissive.y; gb.emi[pi * 3 + 2] = mm.emissive.z;
                        }
                    }
                    }
                }
            }
        });
    }
};


// ------------------------------------------------------------------ light VP
static M4 makeViewZ(const V3& eye, const V3& center, const V3& upHint) {
    V3 z = normalize(eye - center);
    V3 up = upHint;
    if (fabsf(dot(z, up)) > 0.999f) up = V3(1, 0, 0);
    V3 x = normalize(cross(up, z));
    V3 y = cross(z, x);
    M4 m = M4::identity();
    m.m[0] = x.x; m.m[4] = x.y; m.m[8] = x.z;  m.m[12] = -dot(x, eye);
    m.m[1] = y.x; m.m[5] = y.y; m.m[9] = y.z;  m.m[13] = -dot(y, eye);
    m.m[2] = z.x; m.m[6] = z.y; m.m[10] = z.z; m.m[14] = -dot(z, eye);
    return m;
}
static M4 makeOrtho(float l, float r, float b, float t, float n, float f) {
    M4 m = M4::identity();
    m.m[0] = 2.f / (r - l); m.m[5] = 2.f / (t - b); m.m[10] = -2.f / (f - n);
    m.m[12] = -(r + l) / (r - l); m.m[13] = -(t + b) / (t - b); m.m[14] = -(f + n) / (f - n);
    return m;
}

// --------------------------------------------------------------------- post
struct Post {
    int W, H;
    std::vector<float> a, b;  // scratch HDR
};

static void blurSeparable(std::vector<float>& img, int W, int H, float radius, int passes) {
    std::vector<float> tmp(img.size());
    int R = (int)std::ceil(radius);
    std::vector<float> k(2 * R + 1);
    float sum = 0;
    for (int i = -R; i <= R; i++) { k[i + R] = expf(-0.5f * (i * i) / (radius * radius + 1e-6f)); sum += k[i + R]; }
    for (auto& v : k) v /= sum;
    for (int p = 0; p < passes; p++) {
        // horizontal
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                float r = 0, g = 0, bb = 0;
                for (int i = -R; i <= R; i++) {
                    int xx = std::min(W - 1, std::max(0, x + i));
                    size_t j = ((size_t)y * W + xx) * 3;
                    float w = k[i + R];
                    r += img[j] * w; g += img[j + 1] * w; bb += img[j + 2] * w;
                }
                size_t o = ((size_t)y * W + x) * 3;
                tmp[o] = r; tmp[o + 1] = g; tmp[o + 2] = bb;
            }
        }
        // vertical
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                float r = 0, g = 0, bb = 0;
                for (int i = -R; i <= R; i++) {
                    int yy = std::min(H - 1, std::max(0, y + i));
                    size_t j = ((size_t)yy * W + x) * 3;
                    float w = k[i + R];
                    r += tmp[j] * w; g += tmp[j + 1] * w; bb += tmp[j + 2] * w;
                }
                size_t o = ((size_t)y * W + x) * 3;
                img[o] = r; img[o + 1] = g; img[o + 2] = bb;
            }
        }
    }
}

static void downsampleHalf(const std::vector<float>& src, int W, int H, std::vector<float>& dst, int& w2, int& h2) {
    w2 = std::max(1, W / 2); h2 = std::max(1, H / 2);
    dst.assign((size_t)w2 * h2 * 3, 0.f);
    for (int y = 0; y < h2; y++)
        for (int x = 0; x < w2; x++) {
            float r = 0, g = 0, b = 0;
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++) {
                    int sx = std::min(W - 1, x * 2 + dx), sy = std::min(H - 1, y * 2 + dy);
                    size_t j = ((size_t)sy * W + sx) * 3;
                    r += src[j]; g += src[j + 1]; b += src[j + 2];
                }
            size_t o = ((size_t)y * w2 + x) * 3;
            dst[o] = r * 0.25f; dst[o + 1] = g * 0.25f; dst[o + 2] = b * 0.25f;
        }
}

static void upsampleAdd(const std::vector<float>& src, int sw, int sh, std::vector<float>& dst, int W, int H, float k) {
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float fx = (x + 0.5f) * sw / (float)W - 0.5f;
            float fy = (y + 0.5f) * sh / (float)H - 0.5f;
            int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
            float tx = fx - x0, ty = fy - y0;
            int x1 = std::min(sw - 1, std::max(0, x0)), y1 = std::min(sh - 1, std::max(0, y0));
            int x2 = std::min(sw - 1, std::max(0, x0 + 1)), y2 = std::min(sh - 1, std::max(0, y0 + 1));
            size_t i00 = ((size_t)y1 * sw + x1) * 3, i10 = ((size_t)y1 * sw + x2) * 3;
            size_t i01 = ((size_t)y2 * sw + x1) * 3, i11 = ((size_t)y2 * sw + x2) * 3;
            size_t o = ((size_t)y * W + x) * 3;
            for (int c = 0; c < 3; c++) {
                float v = (src[i00 + c] * (1 - tx) + src[i10 + c] * tx) * (1 - ty) +
                          (src[i01 + c] * (1 - tx) + src[i11 + c] * tx) * ty;
                dst[o + c] += v * k;
            }
        }
}

// ---------------------------------------------------------------- shading ---
struct CamBasis {
    V3 right, up, fwd, pos;
    float tanX, tanY;
};

static CamBasis camBasis(const CameraFrame& c) {
    CamBasis b;
    const float* m = c.view.m;
    b.right = V3(m[0], m[4], m[8]);
    b.up = V3(m[1], m[5], m[9]);
    b.fwd = V3(-m[2], -m[6], -m[10]);
    b.pos = c.pos;
    float f = c.proj.m[5], g = c.proj.m[0];
    b.tanY = fabsf(f) > 1e-6f ? 1.f / f : 0.5f;
    b.tanX = fabsf(g) > 1e-6f ? 1.f / g : 0.8f;
    return b;
}

static float ssaoAt(Renderer& R, const V3& p, const V3& n, const M4& viewProj, uint32_t seed) {
    if (R.env.ao <= 0.001f) return 1.f;
    const float r = 0.42f;
    float occ = 0.f;
    const int K = 8;
    V3 t = normalize(cross(n, fabsf(n.y) < 0.9f ? V3(0, 1, 0) : V3(1, 0, 0)));
    V3 b = cross(n, t);
    for (int i = 0; i < K; i++) {
        float u = hashf(seed * 9781u + i * 6271u);
        float v = hashf(seed * 5417u + i * 3313u);
        float a = u * 2.f * PI;
        float rr = sqrtf(v);
        V3 d = normalize(t * (cosf(a) * rr) + b * (sinf(a) * rr) + n * sqrtf(std::max(0.f, 1.f - v)));
        float dist = 0.15f + 0.85f * hashf(seed * 31u + i * 7717u);
        V3 sp = p + d * (r * dist);
        float w;
        V3 clip = xformPoint(viewProj, sp, &w);
        if (w <= 0.05f) continue;
        float sx = (clip.x / w * 0.5f + 0.5f) * R.W;
        float sy = (1.f - (clip.y / w * 0.5f + 0.5f)) * R.H;
        if (sx < 1 || sy < 1 || sx >= R.W - 1 || sy >= R.H - 1) continue;
        int ix = (int)sx, iy = (int)sy;
        float sd = R.gb.depth[(size_t)iy * R.W + ix];
        if (sd <= 0.f) continue;
        if (w > sd + 0.03f) occ += 1.f - dist * 0.35f;
    }
    return sat(1.f - (occ / K) * R.env.ao * 1.4f);
}

static V3 fogApply(const Env& e, const V3& col, const V3& pos, const V3& camPos, const V3& dir) {
    if (e.fogDensity <= 0) return col;
    float dist = length(pos - camPos);
    float midY = (camPos.y + pos.y) * 0.5f;
    float dens = e.fogDensity * expf(-std::max(midY, 0.f) * e.fogFalloff);
    float T = expf(-dens * dist);
    if (T > 0.999f) return col;
    V3 fc = skyColor(e, dir, 3);
    float phase = powf(sat(dot(normalize(pos - camPos), normalize(e.sunDir))), 6.f);
    fc = fc + e.sunColor * phase * 0.55f;
    return lerp(fc, col, T);
}

static inline V3 reflectV(const V3& i, const V3& n) { return i - n * (2.f * dot(i, n)); }

static void computeAO(Renderer& R, int fi, const M4& viewProj) {
    if (R.env.ao <= 0.001f) { std::fill(R.ao.begin(), R.ao.end(), 1.f); return; }
    int aw = (R.W + 1) / 2, ah = (R.H + 1) / 2;
    R.aoW = aw; R.aoH = ah;
    R.ao.assign((size_t)aw * ah, 1.f);
    const float K = 12.f;
    R.parallelRows(0, ah, [&](int y0, int y1) {
        for (int y = y0; y < y1; y++)
            for (int x = 0; x < aw; x++) {
                int fx = std::min(R.W - 1, x * 2), fy = std::min(R.H - 1, y * 2);
                size_t pi = (size_t)fy * R.W + fx;
                if (R.gb.depth[pi] <= 0.f) continue;
                size_t o = pi * 3;
                V3 p(R.gb.pos[o], R.gb.pos[o + 1], R.gb.pos[o + 2]);
                V3 n(R.gb.nrm[o], R.gb.nrm[o + 1], R.gb.nrm[o + 2]);
                // stable per-pixel rotation (no per-pixel white noise)
                float ang0 = hashf((uint32_t)(x * 1973 + y * 9277 + fi * 31)) * 6.283f;
                V3 t = normalize(cross(n, fabsf(n.y) < 0.9f ? V3(0, 1, 0) : V3(1, 0, 0)));
                V3 b = cross(n, t);
                float occ = 0.f;
                for (int i = 0; i < (int)K; i++) {
                    float t0 = (i + 0.5f) / K;
                    float rr = sqrtf(t0);
                    float a = ang0 + i * 2.39996323f;
                    V3 d = normalize(t * (cosf(a) * rr) + b * (sinf(a) * rr) + n * sqrtf(std::max(0.f, 1.f - t0)));
                    float dist = 0.12f + 0.55f * hashf((uint32_t)(i * 7717 + x * 13 + y * 29 + fi));
                    V3 sp = p + d * (0.42f * dist);
                    float w;
                    V3 clip = xformPoint(viewProj, sp, &w);
                    if (w <= 0.05f) continue;
                    float sx = (clip.x / w * 0.5f + 0.5f) * R.W;
                    float sy = (1.f - (clip.y / w * 0.5f + 0.5f)) * R.H;
                    if (sx < 1 || sy < 1 || sx >= R.W - 1 || sy >= R.H - 1) continue;
                    float sd = R.gb.depth[(size_t)(int)sy * R.W + (int)sx];
                    if (sd <= 0.f) continue;
                    float diff = w - sd;
                    if (diff > 0.03f && diff < 0.55f) occ += 1.f - diff / 0.55f * 0.4f;
                }
                R.ao[(size_t)y * aw + x] = sat(1.f - (occ / K) * R.env.ao * 1.35f);
            }
    });
    // blur (9-tap equivalent, two passes at half res)
    std::vector<float> tmp(R.ao.size());
    const float k[5] = {0.08f, 0.22f, 0.40f, 0.22f, 0.08f};
    for (int pass = 0; pass < 2; pass++) {
        for (int y = 0; y < ah; y++)
            for (int x = 0; x < aw; x++) {
                float a = 0;
                for (int i = -2; i <= 2; i++) a += R.ao[(size_t)y * aw + std::min(aw - 1, std::max(0, x + i))] * k[i + 2];
                tmp[(size_t)y * aw + x] = a;
            }
        for (int y = 0; y < ah; y++)
            for (int x = 0; x < aw; x++) {
                float a = 0;
                for (int i = -2; i <= 2; i++) a += tmp[(size_t)std::min(ah - 1, std::max(0, y + i)) * aw + x] * k[i + 2];
                R.ao[(size_t)y * aw + x] = a;
            }
    }
}

static void shadeAll(Renderer& R, int fi, const M4& viewProj) {
    const CameraFrame& cam = R.sc->cams[fi];
    CamBasis cb = camBasis(cam);
    const Env& e = R.env;
    V3 L = normalize(e.sunDir);
    float invZ = 1.f / std::max(g_shadowRadius * 3.f, 1e-3f);
    R.parallelRows(0, R.H, [&](int y0, int y1) {
        for (int y = y0; y < y1; y++) {
            for (int x = 0; x < R.W; x++) {
                size_t pi = (size_t)y * R.W + x;
                float nx = (x + 0.5f) / R.W * 2.f - 1.f;
                float ny = 1.f - (y + 0.5f) / R.H * 2.f;
                V3 dir = normalize(cb.right * (nx * cb.tanX) + cb.up * (ny * cb.tanY) + cb.fwd);
                float dep = R.gb.depth[pi];
                size_t o = pi * 3;
                if (dep <= 0.f) {
                    V3 c = skyColor(e, dir);
                    R.hdr[o] = c.x; R.hdr[o + 1] = c.y; R.hdr[o + 2] = c.z;
                    continue;
                }
                V3 pos(R.gb.pos[o], R.gb.pos[o + 1], R.gb.pos[o + 2]);
                V3 n(R.gb.nrm[o], R.gb.nrm[o + 1], R.gb.nrm[o + 2]);
                V3 alb(R.gb.alb[o], R.gb.alb[o + 1], R.gb.alb[o + 2]);
                V3 emi(R.gb.emi[o], R.gb.emi[o + 1], R.gb.emi[o + 2]);
                float rough = clampf(R.gb.prm[pi * 4], 0.02f, 1.f);
                float metal = R.gb.prm[pi * 4 + 1];
                int mt = (int)(R.gb.prm[pi * 4 + 2] + 0.5f);
                float foam = R.gb.prm[pi * 4 + 3];
                V3 V = normalize(cb.pos - pos);
                float ndv = std::max(sat(dot(n, V)), 1e-3f);

                V3 col(0, 0, 0);
                if (mt == MAT_EMISSIVE) {
                    col = emi;
                    col = fogApply(e, col, pos, cb.pos, dir);
                    R.hdr[o] = col.x; R.hdr[o + 1] = col.y; R.hdr[o + 2] = col.z;
                    continue;
                }
                if (mt == MAT_BUILDING) {
                    float hf = 3.25f;
                    float fy = pos.y / hf;
                    int fl = (int)floorf(fy);
                    float fv = fy - fl;
                    float coord = (fabsf(n.x) > fabsf(n.z)) ? pos.z : pos.x;
                    float uw = coord / 2.45f;
                    int cell = (int)floorf(uw);
                    float uu = uw - cell;
                    bool inWin = (uu > 0.17f && uu < 0.83f) && (fv > 0.24f && fv < 0.84f);
                    float h1 = hashf3(cell, fl, 11);
                    float h2 = hashf3(cell, fl, 29);
                    float lit = h1 > 0.52f ? 1.f : 0.f;
                    if (inWin) {
                        V3 wc = h2 > 0.62f ? V3(1.0f, 0.66f, 0.34f) : V3(0.55f, 0.78f, 1.0f);
                        emi = wc * lit * (0.22f + 0.70f * h2) * 1.45f;
                        alb = V3(0.015f);
                        rough = 0.15f;
                    } else {
                        alb = alb * (0.55f + 0.55f * h1);
                    }
                }

                float ndl = sat(dot(n, L));
                float bias = (0.022f + 0.22f * (1.f - ndl)) * invZ;
                float sh = (mt == MAT_CLOTH) ? 1.f : shadowAt(R.sm, pos + n * 0.035f, bias);
                V3 f0 = lerp(V3(0.04f), alb, metal);
                V3 Hv = normalize(L + V);
                float ndh = sat(dot(n, Hv));
                float a = rough * rough;
                float D = D_GGX(ndh, std::max(a, 0.002f));
                float Vs = V_SmithGGX(ndv, ndl, std::max(a, 0.002f));
                V3 F = F_Schlick(f0, sat(dot(Hv, V)));
                V3 spec = F * (D * Vs) * (e.sunColor * (e.sunIntensity * ndl * sh));
                V3 diff = alb * (1.f - metal) * INV_PI * (e.sunColor * (e.sunIntensity * ndl * sh));
                if (mt == MAT_CLOTH) {
                    float tr = powf(sat(dot(-n, L)), 2.2f);
                    diff = diff + alb * (e.sunColor * (e.sunIntensity * tr * 0.055f)) * V3(1.0f, 0.84f, 0.62f);
                    float rim = powf(1.f - ndv, 4.0f);
                    diff = diff + alb * e.sunColor * (e.sunIntensity * rim * 0.22f);
                }
                col = diff + spec;

                // ambient + env specular
                float axf = x * 0.5f - 0.5f, ayf = y * 0.5f - 0.5f;
                int ax0 = (int)floorf(axf), ay0 = (int)floorf(ayf);
                float atx = axf - ax0, aty = ayf - ay0;
                int ax1 = std::min(R.aoW - 1, std::max(0, ax0)), ay1 = std::min(R.aoH - 1, std::max(0, ay0));
                int ax2 = std::min(R.aoW - 1, std::max(0, ax0 + 1)), ay2 = std::min(R.aoH - 1, std::max(0, ay0 + 1));
                float ao = (R.ao[(size_t)ay1 * R.aoW + ax1] * (1 - atx) + R.ao[(size_t)ay1 * R.aoW + ax2] * atx) * (1 - aty) +
                           (R.ao[(size_t)ay2 * R.aoW + ax1] * (1 - atx) + R.ao[(size_t)ay2 * R.aoW + ax2] * atx) * aty;
                V3 amb = skyIrr(e, n) * e.ambient;
                V3 Rr = reflectV(-V, n);
                V3 envC = skyColor(e, Rr, 2);
                float fres = powf(1.f - ndv, 5.f);
                V3 envSpec = envC * (f0 + (V3(1, 1, 1) - f0) * fres) * (1.f - rough * 0.85f);
                col += alb * (1.f - metal) * amb * ao;
                col += envSpec * ao * (0.85f + 0.15f * rough);

                if (mt == MAT_WATER) {
                    // ripple detail on top of the simulated normals
                    float tt = cam.time;
                    float r1 = fbm2(pos.x * 0.55f + tt * 0.55f, pos.z * 0.72f - tt * 0.45f, 3) - 0.5f;
                    float r2 = fbm2(pos.x * 1.35f - tt * 0.35f + 7.f, pos.z * 1.05f + tt * 0.62f, 3) - 0.5f;
                    V3 nd = normalize(n + V3(r1 * 0.55f, 0.f, r2 * 0.55f));
                    n = nd;
                    float ndvW = std::max(sat(dot(n, V)), 1e-3f);
                    float fresW = 0.02f + 0.98f * powf(1.f - ndvW, 5.f);
                    V3 refl = skyColor(e, reflectV(-V, n), 4);
                    V3 deep = e.waterDeep * (0.55f + 0.45f * sat(n.y));
                    V3 wcol = lerp(deep, refl, sat(fresW * 0.92f));
                    foam = sat((0.30f - n.y) * 6.0f) * 1.4f * (0.4f + 0.6f * foam);
                    float a2 = std::max(e.waterRough * e.waterRough, 0.0008f);
                    V3 Hw = normalize(L + V);
                    float ndhw = sat(dot(n, Hw));
                    float Dw = D_GGX(ndhw, a2);
                    float Vw = V_SmithGGX(ndv, ndl, a2);
                    V3 Fw = F_Schlick(V3(0.02f), sat(dot(Hw, V)));
                    V3 glit = Fw * (Dw * Vw) * (e.sunColor * (e.sunIntensity * ndl * sh)) * 14.f;
                    wcol = wcol + glit;
                    wcol = wcol + V3(0.85f, 0.92f, 0.95f) * foam * (0.35f + 0.65f * ndl) * sh;
                    wcol = lerp(wcol, V3(0.03f, 0.09f, 0.11f), sat(1.f - n.y) * 0.15f);
                    col = wcol;
                }

                if (mt == MAT_VINYL) {
                    float rr = length(V3(pos.x - e.discC.x, 0.f, pos.z - e.discC.z));
                    float groove = sinf(rr * 900.f) * 0.5f + 0.5f;
                    float micro = sinf(rr * 4200.f) * 0.5f + 0.5f;
                    float aa = 0.06f + 0.10f * groove * micro;
                    V3 Hv2 = normalize(L + V);
                    float ndh2 = sat(dot(n, Hv2));
                    float D2 = D_GGX(ndh2, std::max(aa * aa, 0.0015f));
                    float V2 = V_SmithGGX(ndv, sat(dot(n, L)), std::max(aa * aa, 0.0015f));
                    V3 F2 = F_Schlick(V3(0.055f), sat(dot(Hv2, V)));
                    V3 ring = F2 * (D2 * V2) * (e.sunColor * (e.sunIntensity * sat(dot(n, L)) * sh)) * 3.2f;
                    col = col * (0.55f + 0.45f * groove) + ring;
                }
                // point lights (interior practicals)
                for (const PLight& pl : e.lights) {
                    V3 dl = pl.pos - pos;
                    float d2 = dot(dl, dl);
                    float dist = sqrtf(d2) + 1e-4f;
                    V3 l = dl / dist;
                    float att = 1.f / (1.f + d2 / (pl.radius * pl.radius));
                    float nl = sat(dot(n, l));
                    if (nl <= 0.f) continue;
                    V3 hv = normalize(l + V);
                    float ndh3 = sat(dot(n, hv));
                    float a3 = std::max(rough * rough, 0.002f);
                    V3 fs = F_Schlick(f0, sat(dot(hv, V))) * (D_GGX(ndh3, a3) * V_SmithGGX(ndv, nl, a3));
                    col += (alb * (1.f - metal) * INV_PI + fs) * (pl.color * (pl.intensity * att * nl));
                }
                col += emi;
                col = fogApply(e, col, pos, cb.pos, dir);
                R.hdr[o] = col.x; R.hdr[o + 1] = col.y; R.hdr[o + 2] = col.z;
            }
        }
    });
}

// ------------------------------------------------------------ additive pass -
static void addPixel(Renderer& R, int x, int y, float z, V3 c) {
    if (x < 0 || y < 0 || x >= R.W || y >= R.H) return;
    size_t pi = (size_t)y * R.W + x;
    float d = R.gb.depth[pi];
    if (d > 0.f && z > d + 0.02f) return;
    R.hdr[pi * 3] += c.x; R.hdr[pi * 3 + 1] += c.y; R.hdr[pi * 3 + 2] += c.z;
}

static void additivePass(Renderer& R, int fi, const M4& viewProj) {
    const CameraFrame& cam = R.sc->cams[fi];
    CamBasis cb = camBasis(cam);
    WaterField wf;
    if (R.sc->waterDim > 0) { wf.N = R.sc->waterDim; wf.h = R.sc->water[fi].data(); }
    std::vector<XVert> xv;
    for (auto& in : R.sc->insts) {
        const Mesh& me = R.sc->meshes[in.mesh];
        const Material& mm = R.sc->mats[me.mat];
        if (mm.blend != 1) continue;
        R.transformMesh(me, in.model, viewProj, wf, xv, false, M4::identity());
        // backface culling disabled: both sides accumulate (volumetric feel)
        for (int t = 0; t < me.iCount; t += 3) {
            XVert tri[3] = {xv[me.idx[t]], xv[me.idx[t + 1]], xv[me.idx[t + 2]]};
            XVert poly[4];
            int np = clipNear(tri, poly);
            if (np < 3) continue;
            for (int sub = 1; sub + 1 < np; sub++) {
            const XVert& v0 = poly[0]; const XVert& v1 = poly[sub]; const XVert& v2 = poly[sub + 1];
            int xa = std::max(0, (int)floorf(std::min(v0.sx, std::min(v1.sx, v2.sx))));
            int xb = std::min(R.W - 1, (int)ceilf(std::max(v0.sx, std::max(v1.sx, v2.sx))));
            int ya = std::max(0, (int)floorf(std::min(v0.sy, std::min(v1.sy, v2.sy))));
            int yb = std::min(R.H - 1, (int)ceilf(std::max(v0.sy, std::max(v1.sy, v2.sy))));
            if (xa > xb || ya > yb) continue;
            float area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v2.sx - v0.sx) * (v1.sy - v0.sy);
            if (fabsf(area) < 1e-9f) continue;
            float inva = 1.f / area;
            V3 nAvg = normalize((v0.nrm + v1.nrm + v2.nrm) * (1.f / 3.f));
            V3 pAvg = (v0.world + v1.world + v2.world) * (1.f / 3.f);
            V3 Vv = normalize(cb.pos - pAvg);
            float facing = 1.f - fabsf(dot(nAvg, Vv));
            float edge = 0.35f + 0.65f * powf(sat(facing), 0.6f);
            float zAvg = 1.f / std::max(1e-6f, (v0.invw + v1.invw + v2.invw) / 3.f);
            V3 cc = mm.emissive * (mm.opacity * edge);
            for (int y = ya; y <= yb; y++)
                for (int x = xa; x <= xb; x++) {
                    float px = x + 0.5f, py = y + 0.5f;
                    float w0 = (v1.sx - px) * (v2.sy - py) - (v2.sx - px) * (v1.sy - py);
                    float w1 = (v2.sx - px) * (v0.sy - py) - (v0.sx - px) * (v2.sy - py);
                    float w2 = (v0.sx - px) * (v1.sy - py) - (v1.sx - px) * (v0.sy - py);
                    if (w0 * inva < 0 || w1 * inva < 0 || w2 * inva < 0) continue;
                    addPixel(R, x, y, zAvg, cc);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- particles -
static void drawParticles(Renderer& R, int fi) {
    const CameraFrame& cam = R.sc->cams[fi];
    CamBasis cb = camBasis(cam);
    M4 vp = mul(cam.proj, cam.view);
    float time = cam.time;
    auto sprite = [&](V3 wp, float radiusPx, V3 col, float depthBias) {
        float w;
        V3 c = xformPoint(vp, wp, &w);
        if (w <= 0.05f) return;
        float sx = (c.x / w * 0.5f + 0.5f) * R.W;
        float sy = (1.f - (c.y / w * 0.5f + 0.5f)) * R.H;
        if (sx < -radiusPx || sy < -radiusPx || sx > R.W + radiusPx || sy > R.H + radiusPx) return;
        float r = radiusPx;
        int x0 = (int)(sx - r), x1 = (int)(sx + r), y0 = (int)(sy - r), y1 = (int)(sy + r);
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++) {
                float dx = (x + 0.5f - sx) / r, dy = (y + 0.5f - sy) / r;
                float d2 = dx * dx + dy * dy;
                if (d2 > 1.f) continue;
                float a = expf(-d2 * 2.2f);
                addPixel(R, x, y, w - depthBias, col * a);
            }
    };
    // dust motes: bokeh when out of focus
    if (R.env.dust > 0.001f) {
        int n = (int)(R.env.dust * 320);
        for (int i = 0; i < n; i++) {
            float h1 = hashf(i * 3 + 1), h2 = hashf(i * 3 + 2), h3 = hashf(i * 3 + 3);
            V3 box = R.env.particleBox;
            V3 base((h1 - 0.5f) * box.x, (h2 - 0.5f) * box.y, (h3 - 0.5f) * box.z);
            base = base + (length(R.env.particleCenter) > 0.01f ? R.env.particleCenter : cb.pos);
            base.x += sinf(time * 0.35f + h1 * 30.f) * 0.25f;
            base.y += sinf(time * 0.22f + h2 * 30.f) * 0.18f - time * 0.02f;
            base.z += cosf(time * 0.28f + h3 * 30.f) * 0.25f;
            float w;
            V3 c = xformPoint(vp, base, &w);
            if (w <= 0.1f) continue;
            float dist = w;
            float coc = fabsf(dist - cam.focus) / std::max(dist, 0.2f) * cam.aperture * R.H * 0.035f * R.env.dofScale;
            float radius = clampf(coc * 1.2f + R.env.dustSize, 0.8f, 26.f);
            float twinkle = 0.45f + 0.55f * sinf(time * 2.1f + h1 * 60.f);
            float b = R.env.dust * twinkle * (0.5f / (1.f + dist * 0.12f));
            sprite(base, radius, R.env.dustColor * (b * 0.25f), 0.05f);
        }
    }
    // rain streaks
    if (R.env.rain > 0.001f) {
        int n = (int)(R.env.rain * 1400);
        for (int i = 0; i < n; i++) {
            float h1 = hashf(i * 7 + 11), h2 = hashf(i * 7 + 12), h3 = hashf(i * 7 + 13);
            V3 box(22.f, 16.f, 22.f);
            float y = fmodf(h2 * box.y - time * 16.f, box.y);
            V3 base((h1 - 0.5f) * box.x, y - 2.f, (h3 - 0.5f) * box.z);
            base = base + (length(R.env.particleCenter) > 0.01f ? R.env.particleCenter : cb.pos);
            float w;
            V3 c = xformPoint(vp, base, &w);
            if (w <= 0.2f) continue;
            float sx = (c.x / w * 0.5f + 0.5f) * R.W;
            float sy = (1.f - (c.y / w * 0.5f + 0.5f)) * R.H;
            float len = clampf(60.f / w, 4.f, 70.f);
            float bright = R.env.rain * 0.055f * (1.f / (1.f + w * 0.05f));
            for (int k = 0; k < (int)len; k++) {
                int x = (int)(sx + k * 0.06f), yy = (int)(sy + k);
                addPixel(R, x, yy, w, V3(0.72f, 0.82f, 0.95f) * bright);
                addPixel(R, x + 1, yy, w, V3(0.72f, 0.82f, 0.95f) * (bright * 0.5f));
            }
        }
    }
    // snow / ash
    if (R.env.snow > 0.001f) {
        int n = (int)(R.env.snow * 900);
        for (int i = 0; i < n; i++) {
            float h1 = hashf(i * 11 + 5), h2 = hashf(i * 11 + 6), h3 = hashf(i * 11 + 7);
            V3 box(30.f, 20.f, 30.f);
            float y = fmodf(h2 * box.y - time * 1.4f, box.y);
            V3 base((h1 - 0.5f) * box.x, y - 4.f, (h3 - 0.5f) * box.z);
            base = base + (length(R.env.particleCenter) > 0.01f ? R.env.particleCenter : cb.pos);
            base.x += sinf(time * 1.3f + h1 * 20.f) * 0.6f;
            float w;
            V3 c = xformPoint(vp, base, &w);
            if (w <= 0.2f) continue;
            float coc = fabsf(w - cam.focus) / std::max(w, 0.2f) * cam.aperture * R.H * 0.03f;
            float radius = clampf(coc + 1.2f, 1.f, 12.f);
            float b = R.env.snow * 0.10f * (1.f / (1.f + w * 0.25f));
            sprite(base, radius, V3(0.85f, 0.88f, 0.95f) * b, 0.1f);
        }
    }
}

// ---------------------------------------------------------------- final post -
static V3 aces(V3 x) {
    x = x * 0.62f;
    V3 a = x * (x * 2.51f + V3(0.03f));
    V3 b = x * (x * 2.43f + V3(0.59f)) + V3(0.14f);
    return V3(a.x / b.x, a.y / b.y, a.z / b.z);
}

static void postProcess(Renderer& R, int fi, const CameraFrame& cam) {
    const Env& e = R.env;
    const int W = R.W, H = R.H;
    CamBasis cb = camBasis(cam);
    M4 vp = mul(cam.proj, cam.view);

    // ---------------- god rays (quarter res radial blur from the sun)
    if (e.godrays > 0.001f) {
        int w4 = W / 4, h4 = H / 4;
        std::vector<float> mask((size_t)w4 * h4 * 3, 0.f);
        float sunW;
        V3 sc = xformPoint(vp, cb.pos + normalize(e.sunDir) * 5000.f, &sunW);
        if (sunW > 0.1f) {
            float sx = (sc.x / sunW * 0.5f + 0.5f) * W;
            float sy = (1.f - (sc.y / sunW * 0.5f + 0.5f)) * H;
            for (int y = 0; y < h4; y++)
                for (int x = 0; x < w4; x++) {
                    float fx = (x + 0.5f) * 4.f, fy = (y + 0.5f) * 4.f;
                    int ix = std::min(W - 1, (int)fx), iy = std::min(H - 1, (int)fy);
                    if (R.gb.depth[(size_t)iy * W + ix] > 0.f) continue;
                    float nx = fx / W * 2.f - 1.f, ny = 1.f - fy / H * 2.f;
                    V3 dir = normalize(cb.right * (nx * cb.tanX) + cb.up * (ny * cb.tanY) + cb.fwd);
                    float s = powf(sat(dot(dir, normalize(e.sunDir))), 6.f);
                    float l = lum(skyColor(e, dir, 2));
                    size_t o = ((size_t)y * w4 + x) * 3;
                    mask[o] = mask[o + 1] = mask[o + 2] = l * s;
                }
            // radial blur toward the sun
            float csx = sx / 4.f, csy = sy / 4.f;
            std::vector<float> acc((size_t)w4 * h4 * 3, 0.f);
            const int STEPS = 40;
            for (int y = 0; y < h4; y++)
                for (int x = 0; x < w4; x++) {
                    float tot = 0, r = 0, g = 0, b = 0;
                    for (int s = 0; s < STEPS; s++) {
                        float t = (float)s / STEPS * 0.92f;
                        int xa = (int)(x + (csx - x) * t), ya = (int)(y + (csy - y) * t);
                        if (xa < 0 || ya < 0 || xa >= w4 || ya >= h4) continue;
                        size_t o = ((size_t)ya * w4 + xa) * 3;
                        float wgt = 1.f - t * 0.75f;
                        r += mask[o] * wgt; g += mask[o + 1] * wgt; b += mask[o + 2] * wgt;
                        tot += wgt;
                    }
                    if (tot > 0) {
                        size_t o = ((size_t)y * w4 + x) * 3;
                        acc[o] = r / tot; acc[o + 1] = g / tot; acc[o + 2] = b / tot;
                    }
                }
            blurSeparable(acc, w4, h4, 6.f, 2);
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++) {
                    int x4 = std::min(w4 - 1, x / 4), y4 = std::min(h4 - 1, y / 4);
                    size_t o4 = ((size_t)y4 * w4 + x4) * 3;
                    size_t o = ((size_t)y * W + x) * 3;
                    R.hdr[o] += acc[o4] * e.godrays * 0.55f;
                    R.hdr[o + 1] += acc[o4 + 1] * e.godrays * 0.45f;
                    R.hdr[o + 2] += acc[o4 + 2] * e.godrays * 0.35f;
                }
        }
    }

    // ---------------- motion blur (reprojection using previous camera)
    if (e.motionBlur > 0.001f && fi > 0) {
        const CameraFrame& pc = R.sc->cams[fi - 1];
        M4 pvp = mul(pc.proj, pc.view);
        std::vector<float> out(R.hdr.size());
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                size_t pi = (size_t)y * W + x, o = pi * 3;
                float dep = R.gb.depth[pi];
                if (dep <= 0.f) { out[o] = R.hdr[o]; out[o + 1] = R.hdr[o + 1]; out[o + 2] = R.hdr[o + 2]; continue; }
                V3 wp(R.gb.pos[o], R.gb.pos[o + 1], R.gb.pos[o + 2]);
                float w;
                V3 c = xformPoint(pvp, wp, &w);
                if (w <= 0.001f) { out[o] = R.hdr[o]; out[o + 1] = R.hdr[o + 1]; out[o + 2] = R.hdr[o + 2]; continue; }
                float px = (c.x / w * 0.5f + 0.5f) * W, py = (1.f - (c.y / w * 0.5f + 0.5f)) * H;
                float vx = (x - px) * e.motionBlur, vy = (y - py) * e.motionBlur;
                float mlen = sqrtf(vx * vx + vy * vy);
                if (mlen < 0.6f) { out[o] = R.hdr[o]; out[o + 1] = R.hdr[o + 1]; out[o + 2] = R.hdr[o + 2]; continue; }
                int taps = 6;
                float r = 0, g = 0, b = 0;
                for (int t = 0; t < taps; t++) {
                    float f = (t / (float)(taps - 1) - 0.5f);
                    int sx = (int)clampf(x + vx * f, 0, W - 1);
                    int sy = (int)clampf(y + vy * f, 0, H - 1);
                    size_t so = ((size_t)sy * W + sx) * 3;
                    r += R.hdr[so]; g += R.hdr[so + 1]; b += R.hdr[so + 2];
                }
                out[o] = r / taps; out[o + 1] = g / taps; out[o + 2] = b / taps;
            }
        R.hdr.swap(out);
    }

    // ---------------- depth of field
    if (cam.aperture > 0.0005f) {
        std::vector<float> out(R.hdr.size());
        float scale = H / 1088.f;
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                size_t pi = (size_t)y * W + x, o = pi * 3;
                float dep = R.gb.depth[pi];
                if (dep <= 0.f) { out[o] = R.hdr[o]; out[o + 1] = R.hdr[o + 1]; out[o + 2] = R.hdr[o + 2]; continue; }
                float coc = fabsf(dep - cam.focus) / std::max(dep, 0.05f) * cam.aperture * 34.f * scale * e.dofScale;
                coc = clampf(coc, 0.f, 26.f);
                if (coc < 0.35f) { out[o] = R.hdr[o]; out[o + 1] = R.hdr[o + 1]; out[o + 2] = R.hdr[o + 2]; continue; }
                const int TAPS = 18;
                float r = R.hdr[o], g = R.hdr[o + 1], b = R.hdr[o + 2], wsum = 1.f;
                for (int t = 0; t < TAPS; t++) {
                    float ang = t * 2.39996323f;
                    float rad = sqrtf((t + 0.5f) / TAPS) * coc;
                    int sx = (int)clampf(x + cosf(ang) * rad, 0, W - 1);
                    int sy = (int)clampf(y + sinf(ang) * rad, 0, H - 1);
                    size_t so = ((size_t)sy * W + sx) * 3;
                    float sd = R.gb.depth[so / 3];
                    float sc2 = sd > 0.f ? fabsf(sd - cam.focus) / std::max(sd, 0.05f) * cam.aperture * 34.f * scale : coc;
                    float wgt = sat(sc2 / std::max(coc, 0.01f));
                    wgt = 0.25f + 0.75f * wgt;
                    r += R.hdr[so] * wgt; g += R.hdr[so + 1] * wgt; b += R.hdr[so + 2] * wgt; wsum += wgt;
                }
                out[o] = r / wsum; out[o + 1] = g / wsum; out[o + 2] = b / wsum;
            }
        R.hdr.swap(out);
    }

    // ---------------- bloom
    if (e.bloom > 0.001f) {
        std::vector<float> bright((size_t)W * H * 3);
        for (size_t i = 0; i < (size_t)W * H; i++) {
            float l = lum(V3(R.hdr[i * 3], R.hdr[i * 3 + 1], R.hdr[i * 3 + 2]));
            float k = smoothstepf(1.45f, 3.6f, l);
            bright[i * 3] = R.hdr[i * 3] * k;
            bright[i * 3 + 1] = R.hdr[i * 3 + 1] * k;
            bright[i * 3 + 2] = R.hdr[i * 3 + 2] * k;
        }
        int w2, h2;
        std::vector<float> half;
        downsampleHalf(bright, W, H, half, w2, h2);
        blurSeparable(half, w2, h2, 5.f * (H / 1088.f), 3);
        upsampleAdd(half, w2, h2, R.hdr, W, H, e.bloom * 0.9f);
    }

    // ---------------- tonemap + grade + grain + vignette + chroma
    float exposure = cam.exposure * e.exposure;
    std::vector<uint8_t>& out = R.out;
    out.resize((size_t)W * H * 3);
    float cx = W * 0.5f, cy = H * 0.5f;
    float invmax = 1.f / std::sqrt(cx * cx + cy * cy);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            size_t o = ((size_t)y * W + x) * 3;
            float dx = (x - cx) * invmax, dy = (y - cy) * invmax;
            float rr = sqrtf(dx * dx + dy * dy);
            // chromatic aberration
            float ca = e.chroma * 0.0022f * rr * rr;
            int xr = (int)clampf(x + dx * ca * W, 0, W - 1);
            int xb = (int)clampf(x - dx * ca * W, 0, W - 1);
            int yg = (int)clampf(y + dy * ca * H, 0, H - 1);
            V3 c;
            c.x = R.hdr[((size_t)y * W + xr) * 3];
            c.y = R.hdr[((size_t)yg * W + x) * 3 + 1];
            c.z = R.hdr[((size_t)y * W + xb) * 3 + 2];
            c = c * exposure;
            c = aces(c);
            // grade
            c = V3(c.x * e.gain.x, c.y * e.gain.y, c.z * e.gain.z) + e.lift;
            float l = lum(c);
            float sh = sat(1.f - l * 2.2f);
            c = c + e.liftColor * sh * 0.35f;
            c = V3(powf(sat(c.x), 1.f / 2.2f), powf(sat(c.y), 1.f / 2.2f), powf(sat(c.z), 1.f / 2.2f));
            // vignette
            float vig = 1.f - e.vignette * rr * rr * 1.15f;
            c = c * sat(vig);
            // grain
            float gr = (hashf2(x * 7 + (int)(cam.time * 96.f) * 131, y * 13 + 17) - 0.5f);
            float gs = e.grain * (0.35f + 0.65f * (1.f - l));
            c = c + V3(gr * gs);
            out[o] = (uint8_t)clampf(c.x * 255.f, 0.f, 255.f);
            out[o + 1] = (uint8_t)clampf(c.y * 255.f, 0.f, 255.f);
            out[o + 2] = (uint8_t)clampf(c.z * 255.f, 0.f, 255.f);
        }
}

// ---------------------------------------------------------------------- main -
static void writePPM(const char* path, const std::vector<uint8_t>& rgb, int W, int H) {
    FILE* f = fopen(path, "wb");
    if (!f) return;
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    fwrite(rgb.data(), 1, rgb.size(), f);
    fclose(f);
}

int main(int argc, char** argv) {
    const char* scenePath = nullptr;
    const char* envPath = nullptr;
    const char* outRaw = nullptr;
    const char* outPPM = nullptr;
    int startFrame = 0, count = 1, still = -1;
    float scale = 1.f;
    int W = 2560, H = 1088;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { return argv[++i]; };
        if (a == "--scene") scenePath = next();
        else if (a == "--env") envPath = next();
        else if (a == "--out") outRaw = next();
        else if (a == "--ppm") outPPM = next();
        else if (a == "--start") startFrame = atoi(next());
        else if (a == "--count") count = atoi(next());
        else if (a == "--still") still = atoi(next());
        else if (a == "--scale") scale = (float)atof(next());
        else if (a == "--w") W = atoi(next());
        else if (a == "--h") H = atoi(next());
    }
    if (!scenePath) { fprintf(stderr, "need --scene\n"); return 1; }
    Scene sc;
    if (!loadScene(scenePath, sc)) return 1;
    Env env;
    if (envPath) loadEnv(envPath, env);
    g_shadowCenter = env.shadowCenter;
    g_shadowRadius = env.shadowRadius;

    int w = (int)(W * scale), h = (int)(H * scale);
    if (w % 2) w++;
    if (h % 2) h++;

    // auto shadow bounds from non-water geometry
    if (g_shadowRadius <= 0.f) {
        V3 lo(1e9f), hi(-1e9f);
        for (auto& in : sc.insts) {
            const Mesh& me = sc.meshes[in.mesh];
            if (me.flags & 1) continue;
            for (auto& p : me.pos) {
                V3 q = xformPoint(in.model, p);
                lo.x = std::min(lo.x, q.x); lo.y = std::min(lo.y, q.y); lo.z = std::min(lo.z, q.z);
                hi.x = std::max(hi.x, q.x); hi.y = std::max(hi.y, q.y); hi.z = std::max(hi.z, q.z);
            }
        }
        g_shadowCenter = (lo + hi) * 0.5f;
        V3 ext = hi - lo;
        g_shadowRadius = std::max(4.f, std::max(ext.x, std::max(ext.y, ext.z)) * 0.62f);
    }

    Renderer R;
    R.init(sc, env, w, h);
    R.out.resize((size_t)w * h * 3);

    FILE* rawFile = nullptr;
    if (outRaw && still < 0) {
        rawFile = fopen(outRaw, "wb");
        if (!rawFile) { fprintf(stderr, "cannot write %s\n", outRaw); return 1; }
    }

    int f0 = still >= 0 ? still : startFrame;
    int f1 = still >= 0 ? still : startFrame + count;
    auto t0 = std::chrono::steady_clock::now();
    for (int fi = f0; fi <= f1; fi++) {
        if (fi >= (int)sc.cams.size()) break;
        env.frameIndex = fi;
        // update dynamic instance matrices
        for (auto& in : sc.insts)
            if (in.dynamic && fi < (int)sc.dyn.size()) in.model = sc.dyn[fi][in.dynIndex];
        // shadow map
        V3 lightDir = normalize(env.sunDir);
        V3 eye = g_shadowCenter + lightDir * (g_shadowRadius * 3.f);
        M4 lview = makeViewZ(eye, g_shadowCenter, V3(0, 1, 0));
        M4 lproj = makeOrtho(-g_shadowRadius, g_shadowRadius, -g_shadowRadius, g_shadowRadius, 0.05f, g_shadowRadius * 6.f);
        R.sm.viewProj = mul(lproj, lview);
        renderShadow(R.sm, sc, env, nullptr, fi);

        const CameraFrame& cam = sc.cams[fi];
        M4 vp = mul(cam.proj, cam.view);
        std::fill(R.gb.depth.begin(), R.gb.depth.end(), 0.f);
        R.rasterGBuffer(fi);
        computeAO(R, fi, vp);
        if (env.debugAO) {
            R.out.resize((size_t)w * h * 3);
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    int ax = std::min(R.aoW - 1, x / 2), ay = std::min(R.aoH - 1, y / 2);
                    float a = R.ao[(size_t)ay * R.aoW + ax];
                    uint8_t v = (uint8_t)clampf(a * 255.f, 0, 255);
                    size_t o = ((size_t)y * w + x) * 3;
                    R.out[o] = R.out[o + 1] = R.out[o + 2] = v;
                }
            if (outPPM) writePPM(outPPM, R.out, w, h);
            return 0;
        }
        shadeAll(R, fi, vp);
        additivePass(R, fi, vp);
        drawParticles(R, fi);
        postProcess(R, fi, cam);

        if (still >= 0) {
            if (outPPM) writePPM(outPPM, R.out, w, h);
        } else {
            fwrite(R.out.data(), 1, R.out.size(), rawFile);
            fflush(rawFile);
        }
        if ((fi - f0) % 8 == 0) {
            auto t1 = std::chrono::steady_clock::now();
            double el = std::chrono::duration<double>(t1 - t0).count();
            fprintf(stderr, "frame %d/%d  %.2fs  (%.2f fps)\n", fi - f0 + 1, f1 - f0 + 1, el,
                    (fi - f0 + 1) / std::max(el, 1e-6));
        }
    }
    if (rawFile) fclose(rawFile);
    return 0;
}
