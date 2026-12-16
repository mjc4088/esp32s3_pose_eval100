#pragma once
#include "pose.h"

namespace eval100 {
constexpr unsigned target = 100;
struct Hooks {
  bool (*predict)(const uint8_t *, Prediction &);
  void (*log)(const char *);
  bool (*stop)();
  void (*tick)();
};

// Same sampler, BMP preprocessing and scoring on ESP32-S3 and desktop.
bool evaluate(const char *folder, uint32_t seed, uint8_t *rgb, const Hooks &hooks);
bool labels(const char *filename, double &yaw, double &pitch);
double angleError(double a, double b);
}
