#pragma once
// Вторая реализация
#include "Agent.h"

// UCB1: выбирается ручка с наибольшей суммой «средняя награда + бонус за неопределённость»
class UCBAgent : public Agent {
private:
    double c;    // вес бонуса (в UCB1 c = корень из 2)
    int total;   // сколько всего раз тянули ручки (t)

    // Следующая ручка: сначала каждая по разу, потом формула (1.13): максимум mean + c * sqrt(ln t / n)
    int choose() const {
        for (int a = 0; a < (int) counts.size(); a++)
            if (counts[a] == 0) return a;
        int best = 0;
        double best_value = -1;
        for (int a = 0; a < (int) counts.size(); a++) {
            double value = mean(a) + c * sqrt(log((double) total) / counts[a]);
            if (value > best_value) {
                best_value = value;
                best = a;
            }
        }
        return best;
    }

public:
    UCBAgent(double weight = sqrt(2.0)) {
        if (weight < 0) throw invalid_argument("Вес бонуса c должен быть неотрицательным");
        c = weight;
        total = 0;
    }

    void reset(const Environment& env) override {
        Agent::reset(env);
        total = 0;
    }

    int select_arm() override {return choose();}

    void update(int arm, double reward) override {
        Agent::update(arm, reward);
        total++;
    }

    // UCB выбирает детерминированно: вероятность 1 у следующей ручки
    vector<double> action_probabilities() const override {
        vector<double> p(counts.size(), 0);
        p[choose()] = 1;
        return p;
    }

    string name() const override {return "UCB1";}
};
