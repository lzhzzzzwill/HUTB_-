#include "renderer.h"
#include "scene.h"
#include <iostream>
#include <fstream>
#include <chrono>
#include <string>

static const int W = 1280;
static const int H = 544;
static const int FPS = 24;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage:\n"
                  << "  renderer dump <frame> <bmp_path>\n"
                  << "  renderer range <start> <end> <rgb_path>\n";
        return 1;
    }
    std::string mode = argv[1];
    int threads = std::max(1, (int)std::thread::hardware_concurrency());
    Renderer ren(W, H, threads);

    if (mode == "dump") {
        int frame = std::stoi(argv[2]);
        std::string path = argv[3];
        double t = frame / (double)FPS;
        SceneFrame sc; Camera cam;
        buildScene(t, sc, cam);
        ren.render(sc, cam);
        ren.dumpBMP(path);
        std::cout << "dumped frame " << frame << " -> " << path << "\n";
        return 0;
    }

    if (mode == "range") {
        int start = std::stoi(argv[2]);
        int end = std::stoi(argv[3]);
        std::string path = argv[4];
        std::ofstream out(path, std::ios::binary | std::ios::app);
        auto t0 = std::chrono::steady_clock::now();
        double acc = 0;
        for (int f = start; f <= end; ++f) {
            double t = f / (double)FPS;
            SceneFrame sc; Camera cam;
            buildScene(t, sc, cam);
            auto f0 = std::chrono::steady_clock::now();
            ren.render(sc, cam);
            auto f1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(f1 - f0).count();
            acc += ms;
            out.write((char*)ren.fb.rgb.data(), W * H * 3);
            if ((f - start) % 20 == 0) {
                std::cout << "frame " << f << "/" << end << "  "
                          << ms << " ms/frame  avg " << acc / (f - start + 1) << " ms\n";
            }
        }
        out.close();
        auto t1 = std::chrono::steady_clock::now();
        double total = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "done " << (end - start + 1) << " frames in " << total
                  << "s, threads=" << threads << "\n";
        return 0;
    }

    return 1;
}
