#pragma once
#include "Agent.h"
#include "EpsilonSchedule.h"

// ε-greedy бандит: с вероятностью ε — случайная ручка, иначе — ручка с лучшей средней наградой
class EpsilonGreedyAgent : public Agent {
private:
    EpsilonSchedule schedule;
    unsigned seed;
    mt19937 gen;

    // Жадный выбор: ручка с наибольшей средней наградой (неопробованные считаются нулём)
    int greedy_arm() const {
        int best = 0;
        for (int a = 1; a < (int) counts.size(); a++)
            if (mean(a) > mean(best)) best = a;
        return best;
    }

public:
    EpsilonGreedyAgent(const EpsilonSchedule& s, unsigned agent_seed = 42) : schedule(s), gen(agent_seed) {
        seed = agent_seed;
    }

    void reset(const Environment& env) override {
        Agent::reset(env);
        schedule.reset();
        gen.seed(seed);   // тот же seed -> тот же прогон
    }

    int select_arm() override {
        if (schedule.explore(gen)) {
            uniform_int_distribution<int> pick(0, (int) counts.size() - 1);
            return pick(gen);
        }
        return greedy_arm();
    }

    void update(int arm, double reward) override {
        Agent::update(arm, reward);
        schedule.next();
    }

    // Формула (1.11): каждая ручка ε / N, жадная — ещё + (1 - ε)
    vector<double> action_probabilities() const override {
        int n = (int) counts.size();
        double eps = schedule.get_epsilon();
        vector<double> p(n, eps / n);
        p[greedy_arm()] += 1 - eps;
        return p;
    }

    bool is_random() const override {return true;}
    void set_seed(unsigned s) override {seed = s;}
    double get_epsilon() const override {return schedule.get_epsilon();}
    string name() const override {return "eps-greedy";}
};
