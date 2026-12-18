#pragma once
#include "Environment.h"

// Общий вид метода подбора гиперпараметров: выбрать ручку -> получить награду -> обновить оценки.
// Средние награды по ручкам нужны всем методам, поэтому они хранятся здесь.
class Agent {
protected:
    vector<int> counts;    // сколько раз тянули каждую ручку
    vector<double> sums;   // сумма наград каждой ручки

public:
    virtual ~Agent() {}

    // Подготовиться к новой среде: всё забыть
    virtual void reset(const Environment& env) {
        counts.assign(env.get_arms(), 0);
        sums.assign(env.get_arms(), 0);
    }

    virtual int select_arm() = 0;

    // Запомнить награду (наследники дополняют своей логикой)
    virtual void update(int arm, double reward) {
        counts[arm]++;
        sums[arm] += reward;
    }

    // Случайный ли метод: такие Experiment запускает несколько раз с разными seed
    virtual bool is_random() const {return false;}

    // Задать seed (у неслучайных методов ничего не делает, поэтому параметр без имени)
    virtual void set_seed(unsigned) {}

    // Текущее ε (у методов без ε-жадной стратегии — 0)
    virtual double get_epsilon() const {return 0;}

    // Вероятности следующего выбора — для графика распределения
    virtual vector<double> action_probabilities() const = 0;
    virtual string name() const = 0;

    // Средняя награда ручки, формула (1.9) (0, если ещё не тянули)
    double mean(int arm) const {
        if (counts[arm] == 0) return 0;
        return sums[arm] / counts[arm];
    }

    // Ответ метода: ручка с лучшей средней наградой среЁди опробованных
    int best_arm() const {
        int best = -1;
        for (int a = 0; a < (int) counts.size(); a++)
            if (counts[a] > 0 && (best == -1 || mean(a) > mean(best))) best = a;
        if (best == -1) throw logic_error("Агент ещё не тянул ни одной ручки");
        return best;
    }
};
