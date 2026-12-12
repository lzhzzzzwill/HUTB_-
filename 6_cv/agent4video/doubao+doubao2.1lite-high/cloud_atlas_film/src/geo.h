#pragma once
#include "renderer.h"
#include <cmath>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// --------------------------------------------------------------------------
// 程序化几何生成：盒体 / 四边形 / 圆柱 / 圆盘 / 棱柱
// --------------------------------------------------------------------------
struct Geo {
    static Mesh box(const Vec3& c, const Vec3& s, const Material& m) {
        Mesh mesh;
        float x0 = c.x - s.x / 2, x1 = c.x + s.x / 2;
        float y0 = c.y - s.y / 2, y1 = c.y + s.y / 2;
        float z0 = c.z - s.z / 2, z1 = c.z + s.z / 2;
        // 8 顶点
        Vec3 v[8] = {
            {x0, y0, z0}, {x1, y0, z0}, {x1, y1, z0}, {x0, y1, z0},
            {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}};
        int faces[6][4] = {
            {0, 1, 2, 3}, {4, 7, 6, 5}, {0, 4, 5, 1},
            {3, 2, 6, 7}, {1, 5, 6, 2}, {0, 3, 7, 4}};
        Vec3 n[6] = {{0, 0, -1}, {0, 0, 1}, {0, -1, 0},
                     {0, 1, 0}, {1, 0, 0}, {-1, 0, 0}};
        for (int f = 0; f < 6; ++f) {
            int base = (int)mesh.verts.size();
            for (int k = 0; k < 4; ++k) {
                mesh.verts.push_back(v[faces[f][k]]);
                mesh.norms.push_back(n[f]);
            }
            mesh.tris.push_back({{base, base + 1, base + 2}, m});
            mesh.tris.push_back({{base, base + 2, base + 3}, m});
        }
        return mesh;
    }

    static Mesh quad(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d,
                     const Material& m) {
        Mesh mesh;
        Vec3 n = (b - a).cross(d - a).normalize();
        mesh.verts = {a, b, c, d};
        mesh.norms = {n, n, n, n};
        mesh.tris.push_back({{0, 1, 2}, m});
        mesh.tris.push_back({{0, 2, 3}, m});
        return mesh;
    }

    static Mesh cylinder(const Vec3& c, float r, float h, int seg, const Material& m) {
        Mesh mesh;
        float y0 = c.y - h / 2, y1 = c.y + h / 2;
        for (int i = 0; i < seg; ++i) {
            float a0 = 2 * M_PI * i / seg;
            float a1 = 2 * M_PI * (i + 1) / seg;
            Vec3 p0 = {c.x + r * cosf(a0), y0, c.z + r * sinf(a0)};
            Vec3 p1 = {c.x + r * cosf(a1), y0, c.z + r * sinf(a1)};
            Vec3 p2 = {c.x + r * cosf(a1), y1, c.z + r * sinf(a1)};
            Vec3 p3 = {c.x + r * cosf(a0), y1, c.z + r * sinf(a0)};
            Vec3 n0 = {cosf(a0), 0, sinf(a0)};
            Vec3 n1 = {cosf(a1), 0, sinf(a1)};
            int base = (int)mesh.verts.size();
            mesh.verts.push_back(p0); mesh.verts.push_back(p1);
            mesh.verts.push_back(p2); mesh.verts.push_back(p3);
            mesh.norms.push_back(n0); mesh.norms.push_back(n1);
            mesh.norms.push_back(n1); mesh.norms.push_back(n0);
            mesh.tris.push_back({{base, base + 1, base + 2}, m});
            mesh.tris.push_back({{base, base + 2, base + 3}, m});
        }
        return mesh;
    }

    static Mesh disc(const Vec3& c, float r, int seg, const Material& m,
                     bool up = true) {
        Mesh mesh;
        Vec3 n = up ? Vec3(0, 1, 0) : Vec3(0, -1, 0);
        mesh.verts.push_back(c);
        mesh.norms.push_back(n);
        for (int i = 0; i < seg; ++i) {
            float a = 2 * M_PI * i / seg;
            mesh.verts.push_back({c.x + r * cosf(a), c.y, c.z + r * sinf(a)});
            mesh.norms.push_back(n);
        }
        for (int i = 0; i < seg; ++i) {
            int a = 1 + i, b = 1 + (i + 1) % seg;
            if (up) mesh.tris.push_back({{0, a, b}, m});
            else    mesh.tris.push_back({{0, b, a}, m});
        }
        return mesh;
    }

    static Mesh prismColumn(const Vec3& c, float w, float d, float h, const Material& m) {
        return box(c, {w, h, d}, m);
    }
};
