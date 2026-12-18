#pragma once
#include "QLearningAgent.h"

// SARSA: как Q-learning, но в цели берётся Q следующего действия, которое агент действительно выберет.
// Формула (1.15): Q(s,a) <- Q(s,a) + α [r + γ Q(s',a') - Q(s,a)]
class SarsaAgent : public QLearningAgent {
public:
    SarsaAgent(const EpsilonSchedule& s, double learning_rate = 0.1, double discount = 0.9,
               int episode = 20, unsigned agent_seed = 42)
        : QLearningAgent(s, learning_rate, discount, episode, agent_seed) {}

    void update(int arm, double reward) override {
        Agent::update(arm, reward);
        planned_action = choose_action(arm);   // a' выбирается сейчас и будет сделан на следующем шаге
        double target = reward + gamma * q[arm][planned_action];
        q[state][last_action] += alpha * (target - q[state][last_action]);
        go_to(arm);
        schedule.next();
    }

    string name() const override {return "SARSA";}
};
