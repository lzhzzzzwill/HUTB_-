#pragma once
#include "renderer.h"

// 按全局时间 t（秒）构建该帧的场景与相机
void buildScene(double t, SceneFrame& sc, Camera& cam);
