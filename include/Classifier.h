#pragma once
#include <string>
#include <vector>
using namespace std;

// Общий вид классификатора: обучить на (x, y), предсказать метки для новых строк
class Classifier {
public:
    virtual ~Classifier() {}

    // x — строки × признаки, y — метки 0/1
    virtual void fit(const vector<vector<float>>& x, const vector<int>& y) = 0;
    virtual vector<int> predict(const vector<vector<float>>& x) const = 0;
    virtual string name() const = 0;
};
