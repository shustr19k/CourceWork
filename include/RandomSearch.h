#pragma once
#include "GridSearch.h"

// Случайный поиск (как RandomizedSearchCV): ручки в случайном порядке, каждая K раз подряд
class RandomSearch : public GridSearch {
private:
    unsigned seed;

public:
    RandomSearch(unsigned search_seed = 42) {seed = search_seed;}

    void reset(const Environment& env) override {
        GridSearch::reset(env);
        mt19937 gen(seed);
        shuffle(order.begin(), order.end(), gen);
    }

    // Следующая конфигурация заранее неизвестна: равномерное распределение
    vector<double> action_probabilities() const override {
        return vector<double>(order.size(), 1.0 / order.size());
    }

    bool is_random() const override {return true;}
    void set_seed(unsigned s) override {seed = s;}
    string name() const override {return "RandomSearch";}
};
