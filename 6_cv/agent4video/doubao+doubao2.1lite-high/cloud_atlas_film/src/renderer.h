#pragma once
#include "vecmath.h"
#include <vector>
#include <thread>
#include <atomic>
#include <cstring>
#include <fstream>
#include <iostream>
#include <algorithm>

// --------------------------------------------------------------------------
// 材质 / 网格 / 场景帧描述
// --------------------------------------------------------------------------
struct Material {
    Vec3 albedo;
    float spec = 0.2f;
    float shin = 16.0f;
};

struct Tri {
    int v[3];
    Material mat;
};

struct Mesh {
    std::vector<Vec3> verts;
    std::vector<Vec3> norms;
    std::vector<Tri> tris;
};

struct PointSprite {
    Vec3 pos;
    Vec3 color;
    float size;
};

struct LineSeg {
    Vec3 a, b;
    Vec3 color;
    float width;
};

struct SceneFrame {
    Vec3 bgTop, bgBot;
    std::vector<Mesh> meshes;
    std::vector<PointSprite> points;
    std::vector<LineSeg> lines;
    Vec3 lightDir = Vec3(0.4f, 0.8f, 0.4f).normalize();
    Vec3 lightColor = Vec3(1, 1, 1);
    float ambient = 0.28f;
    float fogDensity = 0.0f;
};

struct Camera {
    Vec3 eye, target, up = Vec3(0, 1, 0);
    float fov = 50.0f;
};

// --------------------------------------------------------------------------
// 帧缓冲 + 软件光栅器
// --------------------------------------------------------------------------
struct Framebuffer {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;
    std::vector<float> depth;

    Framebuffer(int w, int h) : w(w), h(h), rgb(w * h * 3), depth(w * h) {}

    void clear(const Vec3& top, const Vec3& bot) {
        for (int y = 0; y < h; ++y) {
            float t = (float)y / (h - 1);
            Vec3 c = lerp(top, bot, t);
            uint8_t r = (uint8_t)clampf(c.x * 255, 0, 255);
            uint8_t g = (uint8_t)clampf(c.y * 255, 0, 255);
            uint8_t b = (uint8_t)clampf(c.z * 255, 0, 255);
            for (int x = 0; x < w; ++x) {
                int i = (y * w + x) * 3;
                rgb[i] = r; rgb[i + 1] = g; rgb[i + 2] = b;
                depth[y * w + x] = -1e9f;
            }
        }
    }

    inline void put(int x, int y, float z, const Vec3& c) {
        if (x < 0 || y < 0 || x >= w || y >= h) return;
        int idx = y * w + x;
        if (z < depth[idx] - 1e-3f) return;  // 明显更远才跳过；等距共面允许后画覆盖
        depth[idx] = z;
        rgb[idx * 3]     = (uint8_t)clampf(c.x * 255, 0, 255);
        rgb[idx * 3 + 1] = (uint8_t)clampf(c.y * 255, 0, 255);
        rgb[idx * 3 + 2] = (uint8_t)clampf(c.z * 255, 0, 255);
    }
};

// 预处理后的屏幕空间三角形
struct RasterV {
    float sx, sy, depth;  // depth = 视图空间 -vz，近大远小
    float invW;           // 透视矫正：1 / 视图空间 w
    Vec3 normal;
    Vec3 world;
};
struct RasterTri {
    RasterV v[3];
    Material mat;
};

static inline float edge(const Vec3& a, const Vec3& b, float px, float py) {
    return (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x);
}

class Renderer {
public:
    int w, h;
    int threads;
    Framebuffer fb;

    Renderer(int w, int h, int threads)
        : w(w), h(h), threads(threads), fb(w, h) {}

    void render(const SceneFrame& scene, const Camera& cam) {
        setCamEye(cam.eye);
        Mat4 proj = Mat4::perspective(cam.fov, (float)w / h, 0.1f, 200.0f);
        Mat4 view = Mat4::lookAt(cam.eye, cam.target, cam.up);

        fb.clear(scene.bgTop, scene.bgBot);

        // 1) 世界 -> 视图 -> 近平面裁剪 -> 投影 -> 屏幕，生成光栅化三角形
        struct ClipV { Vec3 vp, world, normal; float viewZ, invW; };
        const float nearZ = -0.3f;

        auto intersect = [&](const ClipV& a, const ClipV& b, float zf) {
            float t = (a.vp.z - zf) / (a.vp.z - b.vp.z);
            ClipV r;
            r.vp = a.vp + (b.vp - a.vp) * t;
            r.world = a.world + (b.world - a.world) * t;
            r.normal = (a.normal + (b.normal - a.normal) * t).normalize();
            r.viewZ = a.viewZ + (b.viewZ - a.viewZ) * t;
            r.invW = a.invW + (b.invW - a.invW) * t;
            return r;
        };
        auto toRaster = [&](const ClipV& c) {
            Vec3 cp = proj.transform(c.vp);
            float sx = (cp.x * 0.5f + 0.5f) * w;
            float sy = (1 - (cp.y * 0.5f + 0.5f)) * h;
            return RasterV{sx, sy, c.viewZ, c.invW, c.normal, c.world};
        };

        std::vector<RasterTri> rtris;
        for (const Mesh& mesh : scene.meshes) {
            for (const Tri& tri : mesh.tris) {
                std::vector<ClipV> poly;
                for (int k = 0; k < 3; ++k) {
                    Vec3 wp = mesh.verts[tri.v[k]];
                    ClipV cv;
                    cv.vp = view.transform(wp);
                    cv.world = wp;
                    cv.normal = mesh.norms[tri.v[k]];
                    cv.viewZ = -cv.vp.z;
                    cv.invW = 1.0f / std::max(cv.viewZ, 1e-3f);
                    poly.push_back(cv);
                }
                // 近平面裁剪（Sutherland–Hodgman，视图空间 z<nearZ 为前方）
                std::vector<ClipV> clipped;
                int n = (int)poly.size();
                for (int i = 0; i < n; ++i) {
                    const ClipV& cur = poly[i];
                    const ClipV& prev = poly[(i - 1 + n) % n];
                    bool cin = cur.vp.z < nearZ, pin = prev.vp.z < nearZ;
                    if (cin) {
                        if (!pin) clipped.push_back(intersect(prev, cur, nearZ));
                        clipped.push_back(cur);
                    } else if (pin) {
                        clipped.push_back(intersect(prev, cur, nearZ));
                    }
                }
                if (clipped.size() < 3) continue;
                // fan 三角化
                for (int i = 1; i + 1 < (int)clipped.size(); ++i) {
                    RasterV rv[3] = {toRaster(clipped[0]), toRaster(clipped[i]),
                                     toRaster(clipped[i + 1])};
                    rtris.push_back({{rv[0], rv[1], rv[2]}, tri.mat});
                }
            }
        }
        // 2) 行分区多线程光栅化
        auto worker = [&](int y0, int y1) {
            for (const RasterTri& rt : rtris) {
                rasterTri(rt, y0, y1, scene);
            }
        };

        std::vector<std::thread> pool;
        int rowsPer = h / threads;
        for (int t = 0; t < threads; ++t) {
            int y0 = t * rowsPer;
            int y1 = (t == threads - 1) ? h : (t + 1) * rowsPer;
            pool.emplace_back(worker, y0, y1);
        }
        for (auto& th : pool) th.join();

        // 3) 点精灵与线段（屏幕空间）
        drawPoints(scene, view, proj);
        drawLines(scene, view, proj);
    }

    // ---- 输出 ----
    void dumpBMP(const std::string& path) const {
        int rowSize = (w * 3 + 3) & ~3;
        int imgSize = rowSize * h;
        int fileSize = 54 + imgSize;
        std::ofstream f(path, std::ios::binary);
        uint8_t hdr[54] = {0};
        hdr[0] = 'B'; hdr[1] = 'M';
        *(int*)(hdr + 2) = fileSize;
        *(int*)(hdr + 10) = 54;
        *(int*)(hdr + 14) = 40;
        *(int*)(hdr + 18) = w;
        *(int*)(hdr + 22) = h;
        *(uint16_t*)(hdr + 26) = 1;
        *(uint16_t*)(hdr + 28) = 24;
        *(int*)(hdr + 34) = imgSize;
        f.write((char*)hdr, 54);
        for (int y = h - 1; y >= 0; --y) {
            std::vector<uint8_t> row(rowSize, 0);
            for (int x = 0; x < w; ++x) {
                int i = (y * w + x) * 3;
                row[x * 3] = fb.rgb[i + 2];
                row[x * 3 + 1] = fb.rgb[i + 1];
                row[x * 3 + 2] = fb.rgb[i];
            }
            f.write((char*)row.data(), rowSize);
        }
    }

private:
    void rasterTri(const RasterTri& rt, int y0, int y1, const SceneFrame& scene) {
        RasterV v[3] = {rt.v[0], rt.v[1], rt.v[2]};
        float minX = std::min({v[0].sx, v[1].sx, v[2].sx});
        float maxX = std::max({v[0].sx, v[1].sx, v[2].sx});
        float minY = std::max((float)y0, std::min({v[0].sy, v[1].sy, v[2].sy}));
        float maxY = std::min((float)y1, std::max({v[0].sy, v[1].sy, v[2].sy}));
        int x0 = (int)std::floor(minX), x1 = (int)std::ceil(maxX);
        int yy0 = (int)std::floor(minY), yy1 = (int)std::ceil(maxY);
        if (x1 < 0 || y1 <= 0 || x0 >= w || yy0 >= h) return;

        // 统一环绕方向：逆时针三角形交换前两点，使面积为正
        float area = edge({v[0].sx, v[0].sy, 0}, {v[1].sx, v[1].sy, 0}, v[2].sx, v[2].sy);
        if (area < 0) std::swap(v[0], v[1]);
        area = edge({v[0].sx, v[0].sy, 0}, {v[1].sx, v[1].sy, 0}, v[2].sx, v[2].sy);
        if (std::fabs(area) < 1e-6f) return;

        for (int y = yy0; y <= yy1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                float w0 = edge({v[1].sx, v[1].sy, 0}, {v[2].sx, v[2].sy, 0}, (float)x, (float)y) / area;
                float w1 = edge({v[2].sx, v[2].sy, 0}, {v[0].sx, v[0].sy, 0}, (float)x, (float)y) / area;
                float w2 = 1 - w0 - w1;
                if (w0 < 0 || w1 < 0 || w2 < 0) continue;

                // 透视矫正插值
                float k0 = w0 * v[0].invW, k1 = w1 * v[1].invW, k2 = w2 * v[2].invW;
                float K = k0 + k1 + k2;
                if (K < 1e-8f) continue;
                float l0 = k0 / K, l1 = k1 / K, l2 = k2 / K;
                Vec3 n = (v[0].normal * l0 + v[1].normal * l1 + v[2].normal * l2).normalize();
                Vec3 wp = v[0].world * l0 + v[1].world * l1 + v[2].world * l2;
                // 深度按视线距离（取负使近大远小），区分同一投影内的高低物体
                float depth = -(camEye - wp).length();

                Vec3 L = scene.lightDir;
                if (n.dot(L) < 0) n = -n;  // 双面渲染：背面法线翻转受光
                float diff = std::max(0.0f, n.dot(L));
                Vec3 vdir = (camEye - wp).normalize();
                Vec3 h = (L + vdir).normalize();
                float spec = std::pow(std::max(0.0f, n.dot(h)), rt.mat.shin) * rt.mat.spec;

                Vec3 col = rt.mat.albedo * (scene.ambient + diff) * scene.lightColor
                           + scene.lightColor * spec;

                // 距离雾
                float dist = (camEye - wp).length();
                float fog = 1.0f - std::exp(-dist * scene.fogDensity);
                col = lerp(col, scene.bgBot, clampf(fog, 0, 1));

                fb.put(x, y, depth, col);
            }
        }
    }

    Vec3 camEye;

    void drawPoints(const SceneFrame& scene, const Mat4& view, const Mat4& proj) {
        for (const PointSprite& p : scene.points) {
            Vec3 vp = view.transform(p.pos);
            if (vp.z > -0.1f) continue;
            Vec3 cp = proj.transform(vp);
            float sx = (cp.x * 0.5f + 0.5f) * w;
            float sy = (1 - (cp.y * 0.5f + 0.5f)) * h;
            int r = (int)p.size;
            for (int dy = -r; dy <= r; ++dy)
                for (int dx = -r; dx <= r; ++dx)
                    if (dx * dx + dy * dy <= r * r)
                        fb.put((int)sx + dx, (int)sy + dy, 1e9f, p.color);
        }
    }

    void drawLines(const SceneFrame& scene, const Mat4& view, const Mat4& proj) {
        for (const LineSeg& l : scene.lines) {
            Vec3 va = view.transform(l.a), vb = view.transform(l.b);
            if (va.z > -0.1f || vb.z > -0.1f) continue;
            Vec3 ca = proj.transform(va), cb = proj.transform(vb);
            float ax = (ca.x * 0.5f + 0.5f) * w;
            float ay = (1 - (ca.y * 0.5f + 0.5f)) * h;
            float bx = (cb.x * 0.5f + 0.5f) * w;
            float by = (1 - (cb.y * 0.5f + 0.5f)) * h;
            int steps = (int)std::max(std::abs(bx - ax), std::abs(by - ay)) + 1;
            for (int s = 0; s <= steps; ++s) {
                float t = (float)s / steps;
                fb.put((int)lerpf(ax, bx, t), (int)lerpf(ay, by, t), 1e9f, l.color);
            }
        }
    }

public:
    void setCamEye(const Vec3& e) { camEye = e; }
};
