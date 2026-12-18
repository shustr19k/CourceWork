#pragma once
#include <iostream>
#include <vector>
#include <stdexcept>
using namespace std;

// Качество классификации по истинным и предсказанным меткам 0/1 (класс 1 — положительный)
class Metrics {
private:
    int tp, tn, fp, fn;   // матрица ошибок: верно 1, верно 0, ложно 1, ложно 0

public:
    Metrics(const vector<int>& y_true, const vector<int>& y_pred) {
        if (y_true.empty() || y_true.size() != y_pred.size())
            throw invalid_argument("Списки меток пустые или разной длины");
        tp = tn = fp = fn = 0;
        for (int i = 0; i < (int) y_true.size(); i++) {
            if (y_true[i] == 1 && y_pred[i] == 1) tp++;
            else if (y_true[i] == 0 && y_pred[i] == 0) tn++;
            else if (y_true[i] == 0 && y_pred[i] == 1) fp++;
            else fn++;
        }
    }

    // Доля верных ответов — награда агента, формула (1.19)
    double accuracy() const {return (double) (tp + tn) / (tp + tn + fp + fn);}

    // Из предсказанных «1» — сколько действительно 1, формула (1.20)
    double precision() const {
        if (tp + fp == 0) return 0;
        return (double) tp / (tp + fp);
    }

    // Из настоящих «1» — сколько нашли, формула (1.20)
    double recall() const {
        if (tp + fn == 0) return 0;
        return (double) tp / (tp + fn);
    }

    // Среднее гармоническое precision и recall, формула (1.20)
    double f1() const {
        double p = precision(), r = recall();
        if (p + r == 0) return 0;
        return 2 * p * r / (p + r);
    }

    friend ostream& operator<<(ostream& out, const Metrics& m) {
        out << "accuracy " << m.accuracy() << ", precision " << m.precision()
            << ", recall " << m.recall() << ", F1 " << m.f1();
        return out;
    }
};
