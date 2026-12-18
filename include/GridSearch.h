#pragma once
#include "Agent.h"

// Полный перебор: ручки по порядку, каждая K раз подряд (K фолдов — обычная кросс-валидация)
class GridSearch : public Agent {
protected:
    vector<int> order;   // порядок обхода ручек
    int k;               // число фолдов
    int step;            // номер шага

    int current() const {return order[(step / k) % (int) order.size()];}

public:
    GridSearch() {
        k = 1;
        step = 0;
    }

    void reset(const Environment& env) override {
        Agent::reset(env);
        k = env.get_k();
        step = 0;
        order.clear();
        for (int a = 0; a < env.get_arms(); a++) order.push_back(a);
    }

    int select_arm() override {return current();}

    void update(int arm, double reward) override {
        Agent::update(arm, reward);
        step++;
    }

    // Перебор детерминирован: вероятность 1 у следующей ручки
    vector<double> action_probabilities() const override {
        vector<double> p(order.size(), 0);
        p[current()] = 1;
        return p;
    }

    string name() const override {return "GridSearch";}
};
