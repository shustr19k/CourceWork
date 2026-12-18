#pragma once
#include <cmath>
#include <random>
#include <stdexcept>
using namespace std;

// Расписание ε для ε-жадной стратегии: eps(t) = max(eps_min, eps0 * decay^t)
class EpsilonSchedule {
private:
    double eps0;      // ε в начале (много исследования)
    double eps_min;   // ниже этого ε не опускается
    double decay;     // во сколько раз ε уменьшается за шаг
    int step;         // номер шага t

public:
    EpsilonSchedule(double start = 1.0, double minimum = 0.05, double factor = 0.97) {
        if (minimum < 0 || minimum > start || start > 1) throw invalid_argument("Нужно 0 <= eps_min <= eps0 <= 1");
        if (factor <= 0 || factor > 1) throw invalid_argument("decay должен быть в (0, 1]");
        eps0 = start;
        eps_min = minimum;
        decay = factor;
        step = 0;
    }

    // Формула (1.12)
    double get_epsilon() const {
        double eps = eps0 * pow(decay, step);
        if (eps < eps_min) eps = eps_min;
        return eps;
    }

    void next() {step++;}
    void reset() {step = 0;}

    // Бросить монетку: true (исследовать) с вероятностью ε
    bool explore(mt19937& gen) const {
        uniform_real_distribution<double> coin(0.0, 1.0);
        return coin(gen) < get_epsilon();
    }
};
