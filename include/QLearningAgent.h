#pragma once
#include "Agent.h"
#include "EpsilonSchedule.h"

// Q-learning на сетке гиперпараметров.
// Состояние s — текущая конфигурация (ручка), действие — шаг по сетке:
// для каждого гиперпараметра j «-1 позиция» (2j) и «+1 позиция» (2j+1), последнее действие — «остаться».
// Награда — accuracy новой конфигурации. Обновление — формула (1.16).
class QLearningAgent : public Agent {
protected:
    const Environment* env;      // среда нужна, чтобы переводить номер ручки в позиции и обратно
    EpsilonSchedule schedule;
    double alpha;                // шаг обучения α
    double gamma;                // коэффициент приведения γ
    unsigned seed;
    mt19937 gen;
    vector<vector<double>> q;    // q[s][a] — оценка Q(s, a)
    int state;                   // текущая конфигурация s
    int last_action;             // действие a, которое привело в новую конфигурацию
    int planned_action;          // для SARSA: действие, уже выбранное на следующий шаг (-1 — нет)
    int episode_len;             // длина эпизода: после стольких шагов начинаем со случайной конфигурации
    int episode_step;            // номер шага внутри эпизода

    // Перейти в новое состояние; в конце эпизода — в случайную конфигурацию
    void go_to(int arm) {
        state = arm;
        episode_step++;
        if (episode_step == episode_len) {
            uniform_int_distribution<int> pick(0, env->get_arms() - 1);
            state = pick(gen);
            episode_step = 0;
            planned_action = -1;
        }
    }

    int actions_count() const {return 2 * (int) env->get_values().size() + 1;}

    // Куда ведёт действие a из конфигурации s (за край сетки — остаёмся на месте)
    int move(int s, int a) const {
        if (a == actions_count() - 1) return s;
        vector<int> pos = env->get_position(s);
        int j = a / 2;
        int step = 1;
        if (a % 2 == 0) step = -1;
        int p = pos[j] + step;
        if (p < 0 || p >= (int) env->get_values()[j].size()) return s;
        pos[j] = p;
        return env->get_arm(pos);
    }

    // Жадное действие в состоянии s: максимум Q(s, a)
    int greedy_action(int s) const {
        int best = 0;
        for (int a = 1; a < actions_count(); a++)
            if (q[s][a] > q[s][best]) best = a;
        return best;
    }

    // ε-жадный выбор действия, формула (1.11)
    int choose_action(int s) {
        if (schedule.explore(gen)) {
            uniform_int_distribution<int> pick(0, actions_count() - 1);
            return pick(gen);
        }
        return greedy_action(s);
    }

public:
    QLearningAgent(const EpsilonSchedule& s, double learning_rate = 0.1, double discount = 0.9,
                   int episode = 20, unsigned agent_seed = 42) : schedule(s), gen(agent_seed) {
        if (learning_rate <= 0 || learning_rate > 1) throw invalid_argument("alpha должен быть в (0, 1]");
        if (discount < 0 || discount >= 1) throw invalid_argument("gamma должен быть в [0, 1)");
        if (episode < 1) throw invalid_argument("Длина эпизода должна быть не меньше 1");
        env = nullptr;
        alpha = learning_rate;
        gamma = discount;
        seed = agent_seed;
        episode_len = episode;
        state = last_action = planned_action = -1;
    }

    void reset(const Environment& e) override {
        Agent::reset(e);
        env = &e;
        schedule.reset();
        gen.seed(seed);
        // Оптимистичные начальные оценки: 1 / (1 - γ) больше любой возможной выгоды,
        // поэтому в каждой конфигурации агент сначала перепробует все действия
        q.assign(e.get_arms(), vector<double>(actions_count(), 1 / (1 - gamma)));
        uniform_int_distribution<int> pick(0, e.get_arms() - 1);
        state = pick(gen);          // начинаем со случайной конфигурации
        planned_action = -1;
        episode_step = 0;
    }

    // Выбрать действие и вернуть конфигурацию, в которую оно ведёт
    int select_arm() override {
        if (env == nullptr) throw logic_error("Сначала reset");
        if (planned_action != -1) last_action = planned_action;   // SARSA уже выбрал действие
        else last_action = choose_action(state);
        planned_action = -1;
        return move(state, last_action);
    }

    // Формула (1.16): Q(s,a) <- Q(s,a) + α [r + γ max_a' Q(s',a') - Q(s,a)]
    void update(int arm, double reward) override {
        Agent::update(arm, reward);
        double target = reward + gamma * q[arm][greedy_action(arm)];
        q[state][last_action] += alpha * (target - q[state][last_action]);
        go_to(arm);
        schedule.next();
    }

    // Вероятности действий в текущем состоянии (ε-жадная стратегия, формула (1.11)) — для графика R5
    vector<double> action_probabilities() const override {
        int n = actions_count();
        double eps = schedule.get_epsilon();
        vector<double> p(n, eps / n);
        p[greedy_action(state)] += 1 - eps;
        return p;
    }

    bool is_random() const override {return true;}
    void set_seed(unsigned s) override {seed = s;}
    double get_epsilon() const override {return schedule.get_epsilon();}
    string name() const override {return "Q-learning";}
};
