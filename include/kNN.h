#pragma once
#include "Classifier.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>

// k ближайших соседей: метка строки — голосование k ближайших обучающих строк
class KNNClassifier : public Classifier {
private:
    int k;              // число соседей
    int p;              // метрика Минковского: 1 — манхэттенская, 2 — евклидова
    bool by_distance;   // true — голос соседа с весом 1/расстояние, false — все голоса равны
    vector<vector<float>> train_x;
    vector<int> train_y;

    // Расстояние Минковского между строками a и b, формула (1.17)
    double distance(const vector<float>& a, const vector<float>& b) const {
        double sum = 0;
        for (int j = 0; j < (int) a.size(); j++) {
            double d = fabs(a[j] - b[j]);
            if (p == 1) sum += d;
            else if (p == 2) sum += d * d;
            else sum += pow(d, p);
        }
        if (p == 1) return sum;
        if (p == 2) return sqrt(sum);
        return pow(sum, 1.0 / p);
    }

    // Метка одной строки
    int predict_one(const vector<float>& row) const {
        vector<pair<double, int>> dist;   // (расстояние, номер обучающей строки)
        for (int i = 0; i < (int) train_x.size(); i++)
            dist.push_back(make_pair(distance(row, train_x[i]), i));
        sort(dist.begin(), dist.end());

        double votes[2] = {0, 0};         // голоса за класс 0 и класс 1
        for (int n = 0; n < k; n++) {
            double weight = 1;
            if (by_distance) weight = 1 / (dist[n].first + 1e-9);   // 1e-9: у дубликатов расстояние 0
            votes[train_y[dist[n].second]] += weight;
        }
        if (votes[1] > votes[0]) return 1;
        return 0;
    }

public:
    KNNClassifier(int neighbors, int power, bool weighted) {
        if (neighbors < 1) throw invalid_argument("k должно быть не меньше 1");
        if (power < 1) throw invalid_argument("p должно быть не меньше 1");
        k = neighbors;
        p = power;
        by_distance = weighted;
    }

    // Обучение kNN — просто запомнить выборку
    void fit(const vector<vector<float>>& x, const vector<int>& y) override {
        if (x.size() != y.size()) throw invalid_argument("Число строк x и y не совпадает");
        if ((int) x.size() < k) throw invalid_argument("Обучающих строк меньше, чем k");
        train_x = x;
        train_y = y;
    }

    vector<int> predict(const vector<vector<float>>& x) const override {
        if (train_x.empty()) throw logic_error("Сначала fit");
        vector<int> result;
        for (int i = 0; i < (int) x.size(); i++)
            result.push_back(predict_one(x[i]));
        return result;
    }

    string name() const override {
        string w = "uniform";
        if (by_distance) w = "distance";
        return "kNN (k=" + to_string(k) + ", p=" + to_string(p) + ", " + w + ")";
    }
};
