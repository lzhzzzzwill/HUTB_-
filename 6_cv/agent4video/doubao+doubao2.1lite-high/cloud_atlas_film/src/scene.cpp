#include "scene.h"
#include "geo.h"
#include <cmath>
#include <vector>
#include <random>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// --------------------------------------------------------------------------
// 工具
// --------------------------------------------------------------------------
static Vec3 rgb(int r, int g, int b) { return {r / 255.f, g / 255.f, b / 255.f}; }
static Material MAT(const Vec3& a, float s = 0.15f, float sh = 12.f) { return {a, s, sh}; }

static std::mt19937 rng(1234);
static float frand(float a, float b) { return a + (b - a) / (float)rng.max() * rng(); }

// 分镜时间轴：A B C D E F E' D' C' B' A'
static const double SEG[11][2] = {
    {0.0, 5.5}, {5.5, 10.5}, {10.5, 15.0}, {15.0, 19.5}, {19.5, 24.0},
    {24.0, 30.0}, {30.0, 34.0}, {34.0, 38.0}, {38.0, 42.0}, {42.0, 46.0},
    {46.0, 60.0}};

// --------------------------------------------------------------------------
// 幕 A：太平洋帆船
// --------------------------------------------------------------------------
static void buildPacific(SceneFrame& sc, Camera& cam, double lt, double n, int variant) {
    sc.bgTop = rgb(38, 52, 84);
    sc.bgBot = rgb(176, 128, 92);
    sc.fogDensity = 0.008f;
    sc.ambient = 0.36f;
    sc.lightDir = Vec3(0.3, 0.5, -0.6).normalize();

    // 海面大平面（波纹反光由线段层表现，避免细网格远处退化）
    Mesh seaPlane;
    seaPlane.verts = {{-40, 0, 25}, {40, 0, 25}, {40, 0, -40}, {-40, 0, -40}};
    seaPlane.norms = {{0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0}};
    Material sea = MAT(rgb(34, 82, 112), 0.12, 10);
    seaPlane.tris.push_back({{0, 1, 2}, sea});
    seaPlane.tris.push_back({{0, 2, 3}, sea});
    sc.meshes.push_back(seaPlane);

    // 波纹反光线段：远近分层，随时间轻微漂动
    for (int iz = 0; iz < 18; ++iz) {
        float z = 20 - iz * 3.2f;
        float w = 30 - iz * 1.2f;
        float fade = 1.0f - iz * 0.045f;
        for (int k = 0; k < 4; ++k) {
            float x = frand(-w, w);
            float len = frand(0.4f, 1.5f) * fade;
            float drift = 0.15f * sinf(lt * 1.2f + iz + k);
            Vec3 c = (k % 2) ? rgb(70, 120, 140) : rgb(48, 96, 120);
            sc.lines.push_back({{x, 0.02f, z + drift}, {x + len, 0.02f, z + drift}, c, 1});
        }
    }

    // 落日
    PointSprite sun;
    sun.pos = { -6, 5.5, -38 };
    sun.color = rgb(242, 192, 120);
    sun.size = 26;
    sc.points.push_back(sun);

    // 帆船（船心，放大 1.5 倍）
    Vec3 ship(0, 0.6, -10);
    Material wood = MAT(rgb(58, 42, 32), 0.1, 8);
    Material sail = MAT(rgb(238, 230, 210), 0.05, 6);
    sc.meshes.push_back(Geo::box(ship + Vec3(0, 0.1, 0), Vec3(3.4, 0.9, 1.1), wood));
    sc.meshes.push_back(Geo::box(ship + Vec3(0, 2.0, 0), Vec3(0.1, 3.4, 0.1), wood));
    // 主帆 / 前帆
    sc.meshes.push_back(Geo::quad(
        ship + Vec3(0.05, 3.6, 0), ship + Vec3(0.05, 0.5, 0),
        ship + Vec3(2.2, 1.3, 0), ship + Vec3(0.05, 3.6, 0), sail));
    sc.meshes.push_back(Geo::quad(
        ship + Vec3(-0.05, 3.1, 0), ship + Vec3(-0.05, 0.7, 0),
        ship + Vec3(-1.8, 1.4, 0), ship + Vec3(-0.05, 3.1, 0), sail));
    // 索具
    sc.lines.push_back({ship + Vec3(0, 3.7, 0), ship + Vec3(1.8, 0.3, 0), rgb(40, 32, 26), 1});
    sc.lines.push_back({ship + Vec3(0, 3.7, 0), ship + Vec3(-1.8, 0.3, 0), rgb(40, 32, 26), 1});

    // 相机：去程贴海推进；返程侧后高空、长焦
    if (variant == 0) {
        cam.eye = lerp(Vec3(0, 1.3, 16), Vec3(0, 2.2, -3), (float)n);
        cam.target = Vec3(0, 1.6, -10);
        cam.fov = 52;
    } else {
        cam.eye = lerp(Vec3(6, 5, 10), Vec3(9, 7, 2), (float)n);
        cam.target = Vec3(0, 1.2, -10);
        cam.fov = 38;
    }
}

// --------------------------------------------------------------------------
// 幕 B：作曲家的信（钢琴键盘）
// --------------------------------------------------------------------------
static void buildPiano(SceneFrame& sc, Camera& cam, double lt, double n, int variant) {
    sc.bgTop = rgb(74, 56, 44);
    sc.bgBot = rgb(150, 116, 84);
    sc.fogDensity = 0.02f;
    sc.ambient = 0.4f;
    sc.lightDir = Vec3(-0.5, 0.6, 0.4).normalize();

    Material ivory = MAT(rgb(236, 228, 210), 0.1, 10);
    Material ebony = MAT(rgb(28, 24, 22), 0.25, 20);
    int nKeys = 14;
    float keyW = 0.42f;
    for (int i = 0; i < nKeys; ++i) {
        float x = (i - nKeys / 2) * keyW;
        sc.meshes.push_back(Geo::box(Vec3(x, 0, 0), Vec3(keyW * 0.92, 0.12, 1.6), ivory));
        if (i % 7 != 2 && i % 7 != 6 && i < nKeys - 1)
            sc.meshes.push_back(Geo::box(Vec3(x + keyW * 0.5, 0.1, -0.35),
                                         Vec3(keyW * 0.5, 0.14, 0.8), ebony));
    }
    // 琴身
    sc.meshes.push_back(Geo::box(Vec3(0, -0.25, 0), Vec3(nKeys * keyW + 0.6, 0.4, 2.2),
                                 MAT(rgb(52, 36, 28), 0.15, 10)));
    // 窗光光斑
    sc.meshes.push_back(Geo::quad(
        Vec3(-3, 0.07, 0.6), Vec3(3, 0.07, 0.6),
        Vec3(2.4, 0.07, -0.6), Vec3(-2.4, 0.07, -0.6),
        MAT(rgb(240, 200, 130), 0, 1)));
    // 漂浮尘埃
    for (int i = 0; i < 26; ++i) {
        PointSprite p;
        p.pos = {frand(-3, 3), frand(0.2, 1.6), frand(-1.2, 0.8)};
        p.pos.y += 0.1 * sinf(lt + i);
        p.color = rgb(230, 210, 170);
        p.size = 1;
        sc.points.push_back(p);
    }

    if (variant == 0) {
        cam.eye = lerp(Vec3(-1.6, 2.5, 2.6), Vec3(1.6, 2.3, 2.2), (float)n);
        cam.target = Vec3(0, 0, 0);
        cam.fov = 46;
    } else {
        cam.eye = lerp(Vec3(0, 2.8, 3.0), Vec3(-1.6, 2.1, 2.4), (float)n);
        cam.target = Vec3(0, 0, 0);
        cam.fov = 38;
    }
}

// --------------------------------------------------------------------------
// 幕 C：六重奏（黑胶唱机）
// --------------------------------------------------------------------------
static void buildVinyl(SceneFrame& sc, Camera& cam, double lt, double n, int variant) {
    sc.bgTop = rgb(30, 28, 34);
    sc.bgBot = rgb(78, 62, 58);
    sc.fogDensity = 0.02f;
    sc.ambient = 0.32f;
    sc.lightDir = Vec3(0.4, 0.7, 0.3).normalize();

    Material base = MAT(rgb(46, 34, 28), 0.15, 10);
    Material disc = MAT(rgb(20, 20, 24), 0.35, 24);
    sc.meshes.push_back(Geo::box(Vec3(0, 0, 0), Vec3(3.4, 0.08, 3.0), base));

    // 唱片（扁盒体，槽纹用同心线段表现）
    float rot = lt * 1.5f;
    sc.meshes.push_back(Geo::box(Vec3(0, 0.1, 0), Vec3(2.5, 0.08, 2.5), disc));
    for (int r = 3; r <= 11; ++r) {
        float rr = 0.18f * r;
        for (int k = 0; k < 6; ++k) {
            float a0 = rot + k * M_PI / 3;
            float a1 = a0 + 0.5;
            sc.lines.push_back({
                {rr * cosf(a0), 0.15, rr * sinf(a0)},
                {rr * cosf(a1), 0.15, rr * sinf(a1)},
                rgb(120, 120, 130), 1});
        }
    }
    // 中心标签
    sc.meshes.push_back(Geo::box(Vec3(0, 0.18, 0), Vec3(0.55, 0.05, 0.55), MAT(rgb(190, 120, 70), 0.1, 8)));
    // 唱臂 + 唱针
    sc.lines.push_back({{1.5, 0.3, 1.2}, {0.4, 0.18, 0.3}, rgb(180, 180, 185), 2});
    sc.points.push_back({{0.4, 0.16, 0.3}, rgb(220, 220, 225), 3});

    if (variant == 0) {
        cam.eye = lerp(Vec3(0, 3.6, 0.3), Vec3(0.6, 3.0, 0.6), (float)n);
        cam.target = Vec3(0, 0.1, 0);
        cam.fov = 55;
    } else {
        cam.eye = lerp(Vec3(-1.2, 3.0, 0.6), Vec3(-0.5, 2.6, 0.4), (float)n);
        cam.target = Vec3(0, 0.1, 0);
        cam.fov = 42;
    }
}

// --------------------------------------------------------------------------
// 幕 D：失去自由的人（养老院走廊）
// --------------------------------------------------------------------------
static void buildCorridor(SceneFrame& sc, Camera& cam, double lt, double n, int variant) {
    sc.bgTop = rgb(30, 26, 24);
    sc.bgBot = rgb(86, 70, 56);
    sc.fogDensity = 0.03f;
    sc.ambient = 0.3f;
    sc.lightDir = Vec3(0, 0.3, -1).normalize();

    Material wall = MAT(rgb(96, 80, 66), 0.08, 6);
    Material floor = MAT(rgb(64, 50, 40), 0.12, 8);
    // 地板 / 墙 / 天花（近端 z=5 置于相机前方，避免近平面剔除）
    sc.meshes.push_back(Geo::quad(Vec3(-4, 0, 5), Vec3(4, 0, 5), Vec3(4, 0, -12), Vec3(-4, 0, -12), floor));
    sc.meshes.push_back(Geo::quad(Vec3(-4, 0, 5), Vec3(-4, 3, 5), Vec3(-4, 3, -12), Vec3(-4, 0, -12), wall));
    sc.meshes.push_back(Geo::quad(Vec3(4, 0, 5), Vec3(4, 0, -12), Vec3(4, 3, -12), Vec3(4, 3, 5), wall));
    sc.meshes.push_back(Geo::quad(Vec3(-4, 3, 5), Vec3(4, 3, 5), Vec3(4, 3, -12), Vec3(-4, 3, -12), wall));
    // 尽头亮窗
    sc.meshes.push_back(Geo::quad(Vec3(-1.2, 0.6, -11.9), Vec3(1.2, 0.6, -11.9),
                                  Vec3(1.2, 2.6, -11.9), Vec3(-1.2, 2.6, -11.9),
                                  MAT(rgb(220, 200, 160), 0, 1)));
    // 壁灯
    for (int i = 0; i < 3; ++i) {
        float z = 4 - i * 6;
        sc.meshes.push_back(Geo::box(Vec3(-3.9, 2.1, z), Vec3(0.15, 0.3, 0.5), MAT(rgb(180, 140, 90), 0.2, 10)));
        sc.meshes.push_back(Geo::box(Vec3(3.9, 2.1, z), Vec3(0.15, 0.3, 0.5), MAT(rgb(180, 140, 90), 0.2, 10)));
        sc.points.push_back({{-3.6, 2.1, z}, rgb(230, 190, 130), 5});
        sc.points.push_back({{3.6, 2.1, z}, rgb(230, 190, 130), 5});
    }
    // 空轮椅
    Material metal = MAT(rgb(70, 70, 74), 0.3, 20);
    sc.meshes.push_back(Geo::disc(Vec3(2.6, 0.5, 1.5), 0.5, 18, metal));
    sc.meshes.push_back(Geo::box(Vec3(2.6, 0.8, 1.5), Vec3(0.8, 0.15, 0.7), MAT(rgb(60, 46, 40), 0.1, 8)));
    sc.lines.push_back({{2.6, 0.5, 1.5}, {2.6, 1.3, 1.5}, rgb(90, 90, 94), 2});

    if (variant == 0) {
        cam.eye = lerp(Vec3(0, 1.5, 8), Vec3(0, 1.5, -3), (float)n);
        cam.target = Vec3(0, 1.4, -10);
        cam.fov = 55;
    } else {
        cam.eye = lerp(Vec3(1.5, 2.2, 7), Vec3(-1.5, 1.6, 0), (float)n);
        cam.target = Vec3(0, 1.2, -10);
        cam.fov = 42;
    }
}

// --------------------------------------------------------------------------
// 幕 E：未来新首尔
// --------------------------------------------------------------------------
static void buildCity(SceneFrame& sc, Camera& cam, double lt, double n, int variant) {
    sc.bgTop = rgb(10, 14, 28);
    sc.bgBot = rgb(28, 34, 52);
    sc.fogDensity = 0.03f;
    sc.ambient = 0.32f;
    sc.lightDir = Vec3(0.2, 0.5, -0.3).normalize();

    std::uniform_real_distribution<float> hd(3, 13);
    Material glass = MAT(rgb(44, 56, 78), 0.3, 18);
    for (int side = -1; side <= 1; side += 2) {
        for (int i = 0; i < 7; ++i) {
            float z = 10 - i * 4;
            float h = hd(rng);
            float x = side * (4.5 + frand(0, 2.5));
            sc.meshes.push_back(Geo::prismColumn(Vec3(x, h / 2, z), frand(1.5, 2.6), frand(2, 3.5), h, glass));
            // 朝街道内侧的霓虹竖条
            for (int k = 0; k < 3; ++k) {
                Vec3 col = (k % 2) ? rgb(122, 214, 232) : rgb(232, 122, 166);
                float nx = x - side * 0.9f;
                float nz = z - 1.0f + (float)k;
                sc.lines.push_back({{nx, 0.5f, nz}, {nx, h - 0.5f, nz}, col, 1});
            }
            // 楼体窗户暖光
            for (int k = 0; k < 5; ++k) {
                float wy = 1.0f + (h - 2.0f) * frand(0.1, 0.9);
                float wz = z + frand(-1.0f, 1.0f);
                sc.points.push_back({{x - side * 0.9f, wy, wz}, rgb(230, 200, 140), 2});
            }
        }
    }
    // 雨丝
    for (int i = 0; i < 60; ++i) {
        float x = frand(-6, 6), z = frand(-10, 12), y = frand(0, 8);
        sc.lines.push_back({{x, y, z}, {x, y - 0.8f, z}, rgb(150, 180, 200), 1});
    }

    if (variant == 0) {
        cam.eye = lerp(Vec3(0, 2.2, 12), Vec3(0, 3, 0), (float)n);
        cam.target = Vec3(0, 3, -10);
        cam.fov = 60;
    } else {
        cam.eye = lerp(Vec3(2, 4, 10), Vec3(-2, 2.5, 2), (float)n);
        cam.target = Vec3(0, 3, -10);
        cam.fov = 46;
    }
}

// --------------------------------------------------------------------------
// 幕 F：文明之后（山脉 / 观测站 / 银河 / 彗星）
// --------------------------------------------------------------------------
static void buildDusk(SceneFrame& sc, Camera& cam, double lt, double n, int variant) {
    sc.bgTop = rgb(8, 12, 28);
    sc.bgBot = rgb(26, 32, 50);
    sc.fogDensity = 0.008f;
    sc.ambient = 0.3f;
    sc.lightDir = Vec3(0.2, 0.6, 0.2).normalize();

    // 星空
    for (int i = 0; i < 220; ++i) {
        PointSprite p;
        p.pos = {frand(-40, 40), frand(2, 25), frand(-45, -10)};
        p.color = rgb(220, 226, 238);
        p.size = frand(0.5, 1.6);
        sc.points.push_back(p);
    }
    // 银河亮带
    for (int i = 0; i < 120; ++i) {
        PointSprite p;
        p.pos = {frand(-30, 30), 10.f + frand(-3, 3) + 0.15f * frand(-30, 30), frand(-44, -18)};
        p.color = rgb(190, 200, 220);
        p.size = frand(0.5, 1.2);
        sc.points.push_back(p);
    }
    // 远山脊线（前移提亮）
    Mesh mtn;
    Vec3 ridge[7] = {{-30, 0, -18}, {-20, 6, -18}, {-10, 2.5, -18}, {0, 8, -18},
                     {10, 3.5, -18}, {20, 7, -18}, {30, 0, -18}};
    for (int i = 0; i < 6; ++i) {
        int base = (int)mtn.verts.size();
        mtn.verts.push_back(ridge[i]);
        mtn.verts.push_back(ridge[i + 1]);
        mtn.verts.push_back(Vec3(ridge[i + 1].x, 0, -18));
        mtn.verts.push_back(Vec3(ridge[i].x, 0, -18));
        for (int k = 0; k < 4; ++k) mtn.norms.push_back(Vec3(0, 0, 1));
        mtn.tris.push_back({{base, base + 1, base + 2}, MAT(rgb(58, 64, 78), 0.05, 4)});
        mtn.tris.push_back({{base, base + 2, base + 3}, MAT(rgb(48, 54, 66), 0.05, 4)});
    }
    sc.meshes.push_back(mtn);

    // 废弃观测站（前移提亮）
    Material conc = MAT(rgb(110, 110, 104), 0.08, 6);
    sc.meshes.push_back(Geo::cylinder(Vec3(-5, 2.2, -8), 1.2, 4.4, 14, conc));
    sc.meshes.push_back(Geo::disc(Vec3(-5, 4.5, -8), 1.3, 14, MAT(rgb(90, 90, 86), 0.1, 6)));
    // 彗星
    float cp = clamp01((float)(lt / 4.0));
    float hx = lerpf(20, -18, cp), hy = lerpf(18, 8, cp);
    sc.lines.push_back({{hx, hy, -30}, {hx - 9, hy - 3, -30}, rgb(230, 238, 255), 2});
    sc.points.push_back({{hx, hy, -30}, rgb(255, 255, 255), 4});

    cam.eye = lerp(Vec3(0, 2, 12), Vec3(0, 5, 4), (float)n);
    cam.target = Vec3(0, 6, -20);
    cam.fov = 50;
}

// --------------------------------------------------------------------------
// 分发
// --------------------------------------------------------------------------
void buildScene(double t, SceneFrame& sc, Camera& cam) {
    int idx = 0;
    for (int i = 0; i < 11; ++i) {
        if (t >= SEG[i][0] && t < SEG[i][1]) { idx = i; break; }
    }
    double t0 = SEG[idx][0], t1 = SEG[idx][1];
    double lt = t - t0;
    double n = clamp01((t - t0) / (t1 - t0));

    switch (idx) {
        case 0: buildPacific(sc, cam, lt, n, 0); break;
        case 1: buildPiano(sc, cam, lt, n, 0); break;
        case 2: buildVinyl(sc, cam, lt, n, 0); break;
        case 3: buildCorridor(sc, cam, lt, n, 0); break;
        case 4: buildCity(sc, cam, lt, n, 0); break;
        case 5: buildDusk(sc, cam, lt, n, 0); break;
        case 6: buildCity(sc, cam, lt, n, 1); break;
        case 7: buildCorridor(sc, cam, lt, n, 1); break;
        case 8: buildVinyl(sc, cam, lt, n, 1); break;
        case 9: buildPiano(sc, cam, lt, n, 1); break;
        case 10: buildPacific(sc, cam, lt, n, 1); break;
    }
}
