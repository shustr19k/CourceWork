#pragma once
#include "CART.h"

// Случайный лес: много деревьев на бутстрэп-выборках со случайными признаками, ответ — голосование
class RandomForestModel : public Classifier {
private:
    int n_trees;         // число деревьев (n_estimators)
    int max_depth;       // -1 — без ограничения
    int min_leaf;
    int features_mode;   // признаков в узле: 0 — корень из d, 1 — d/2, 2 — все d
    unsigned seed;
    vector<DecisionTree> trees;

public:
    RandomForestModel(int trees_count, int depth, int leaf, int mode, unsigned forest_seed = 42) {
        if (trees_count < 1) throw invalid_argument("Деревьев должно быть не меньше 1");
        if (mode < 0 || mode > 2) throw invalid_argument("features_mode: 0, 1 или 2");
        n_trees = trees_count;
        max_depth = depth;
        min_leaf = leaf;
        features_mode = mode;
        seed = forest_seed;
    }

    void fit(const vector<vector<float>>& x, const vector<int>& y) override {
        if (x.empty() || x.size() != y.size()) throw invalid_argument("Пустая выборка или разное число строк x и y");
        int n = (int) x.size();
        int d = (int) x[0].size();
        int m = d;
        if (features_mode == 0) m = (int) round(sqrt(d));
        if (features_mode == 1) m = d / 2;
        if (m < 1) m = 1;

        mt19937 gen(seed);
        uniform_int_distribution<int> pick(0, n - 1);   // случайный номер строки от 0 до n-1
        trees.clear();
        for (int t = 0; t < n_trees; t++) {
            // бутстрэп: n строк, выбранных случайно с повторениями
            vector<vector<float>> bx;
            vector<int> by;
            for (int i = 0; i < n; i++) {
                int r = pick(gen);
                bx.push_back(x[r]);
                by.push_back(y[r]);
            }
            DecisionTree tree(max_depth, min_leaf, false, m, seed + t + 1);
            tree.fit(bx, by);
            trees.push_back(tree);
        }
    }

    vector<int> predict(const vector<vector<float>>& x) const override {
        if (trees.empty()) throw logic_error("Сначала fit");
        vector<int> votes(x.size(), 0);   // сколько деревьев сказали «1»
        for (int t = 0; t < (int) trees.size(); t++) {
            vector<int> p = trees[t].predict(x);
            for (int i = 0; i < (int) x.size(); i++) votes[i] += p[i];
        }
        vector<int> result;
        for (int i = 0; i < (int) x.size(); i++) {
            if (2 * votes[i] > (int) trees.size()) result.push_back(1);
            else result.push_back(0);
        }
        return result;
    }

    string name() const override {
        string depth = "inf";
        if (max_depth != -1) depth = to_string(max_depth);
        string f = "sqrt(d)";
        if (features_mode == 1) f = "d/2";
        if (features_mode == 2) f = "d";
        return "RandomForest (trees=" + to_string(n_trees) + ", depth=" + depth
               + ", leaf=" + to_string(min_leaf) + ", features=" + f + ")";
    }
};
