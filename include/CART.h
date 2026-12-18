#pragma once
#include "Classifier.h"
#include <cmath>
#include <algorithm>
#include <random>
#include <stdexcept>

// Узел дерева: либо вопрос «x[feature] <= threshold?», либо лист с ответом
struct Node {
    int feature;       // номер признака; -1 — это лист
    float threshold;   // порог: <= threshold — влево, иначе вправо
    int left, right;   // номера детей в векторе nodes
    int label;         // ответ в листе (класс большинства)
};

// Решающее дерево CART: каждый узел делит строки по лучшему порогу одного признака
class DecisionTree : public Classifier {
private:
    int max_depth;      // -1 — без ограничения
    int min_leaf;       // минимум строк в листе
    bool use_entropy;   // false — критерий Джини, true — энтропия
    int max_features;   // сколько признаков пробовать в узле; 0 — все (для леса меньше)
    mt19937 gen;        // выбор случайных признаков (нужен только лесу)
    vector<Node> nodes; // nodes[0] — корень

    // Неоднородность узла с n0 строками класса 0 и n1 класса 1: Джини или энтропия, формула (1.18)
    double impurity(int n0, int n1) const {
        double n = n0 + n1;
        double p0 = n0 / n, p1 = n1 / n;
        if (!use_entropy) return 1 - p0 * p0 - p1 * p1;
        double h = 0;
        if (p0 > 0) h -= p0 * log2(p0);
        if (p1 > 0) h -= p1 * log2(p1);
        return h;
    }

    // Добавить лист с классом большинства, вернуть его номер
    int make_leaf(int n0, int n1) {
        Node leaf;
        leaf.feature = -1;
        leaf.threshold = 0;
        leaf.left = leaf.right = -1;
        leaf.label = 0;
        if (n1 > n0) leaf.label = 1;
        nodes.push_back(leaf);
        return (int) nodes.size() - 1;
    }

    // Построить поддерево по строкам rows, вернуть номер его корня
    int build(const vector<vector<float>>& x, const vector<int>& y, const vector<int>& rows, int depth) {
        int n1 = 0;
        for (int i = 0; i < (int) rows.size(); i++) n1 += y[rows[i]];
        int n0 = (int) rows.size() - n1;

        if (n0 == 0 || n1 == 0) return make_leaf(n0, n1);                  // все одного класса
        if (max_depth != -1 && depth >= max_depth) return make_leaf(n0, n1);
        if ((int) rows.size() < 2 * min_leaf) return make_leaf(n0, n1);

        // какие признаки пробуем: все или случайные max_features штук
        int d = (int) x[0].size();
        vector<int> features;
        for (int j = 0; j < d; j++) features.push_back(j);
        if (max_features > 0 && max_features < d) {
            shuffle(features.begin(), features.end(), gen);
            features.resize(max_features);
        }

        // лучший порог: перебираем признаки, сортируем строки по признаку
        // и пробуем делить между соседними разными значениями
        double best = impurity(n0, n1);
        int best_feature = -1;
        float best_threshold = 0;
        for (int f = 0; f < (int) features.size(); f++) {
            int j = features[f];
            vector<pair<float, int>> sorted;   // (значение признака, метка)
            for (int i = 0; i < (int) rows.size(); i++)
                sorted.push_back(make_pair(x[rows[i]][j], y[rows[i]]));
            sort(sorted.begin(), sorted.end());

            int left0 = 0, left1 = 0;
            for (int i = 0; i + 1 < (int) sorted.size(); i++) {
                if (sorted[i].second == 1) left1++;
                else left0++;
                if (sorted[i].first == sorted[i + 1].first) continue;   // между равными не делим
                int left_n = i + 1, right_n = (int) sorted.size() - left_n;
                if (left_n < min_leaf || right_n < min_leaf) continue;

                double score = (left_n * impurity(left0, left1)
                              + right_n * impurity(n0 - left0, n1 - left1)) / sorted.size();
                if (score < best - 1e-12) {
                    best = score;
                    best_feature = j;
                    best_threshold = (sorted[i].first + sorted[i + 1].first) / 2;
                }
            }
        }
        if (best_feature == -1) return make_leaf(n0, n1);   // ни одно деление не помогает

        vector<int> left_rows, right_rows;
        for (int i = 0; i < (int) rows.size(); i++) {
            if (x[rows[i]][best_feature] <= best_threshold) left_rows.push_back(rows[i]);
            else right_rows.push_back(rows[i]);
        }

        Node node;
        node.feature = best_feature;
        node.threshold = best_threshold;
        node.label = 0;
        nodes.push_back(node);
        int me = (int) nodes.size() - 1;
        int l = build(x, y, left_rows, depth + 1);    // nodes растёт, поэтому номера,
        int r = build(x, y, right_rows, depth + 1);   // а не ссылки на узлы
        nodes[me].left = l;
        nodes[me].right = r;
        return me;
    }

public:
    DecisionTree(int depth, int leaf, bool entropy, int features = 0, unsigned seed = 42) : gen(seed) {
        if (depth < -1 || depth == 0) throw invalid_argument("Глубина: -1 (без ограничения) или >= 1");
        if (leaf < 1) throw invalid_argument("min_samples_leaf должен быть не меньше 1");
        max_depth = depth;
        min_leaf = leaf;
        use_entropy = entropy;
        max_features = features;
    }

    void fit(const vector<vector<float>>& x, const vector<int>& y) override {
        if (x.empty() || x.size() != y.size()) throw invalid_argument("Пустая выборка или разное число строк x и y");
        nodes.clear();
        vector<int> rows;
        for (int i = 0; i < (int) x.size(); i++) rows.push_back(i);
        build(x, y, rows, 0);
    }

    vector<int> predict(const vector<vector<float>>& x) const override {
        if (nodes.empty()) throw logic_error("Сначала fit");
        vector<int> result;
        for (int i = 0; i < (int) x.size(); i++) {
            int v = 0;   // идём от корня до листа
            while (nodes[v].feature != -1) {
                if (x[i][nodes[v].feature] <= nodes[v].threshold) v = nodes[v].left;
                else v = nodes[v].right;
            }
            result.push_back(nodes[v].label);
        }
        return result;
    }

    string name() const override {
        string c = "gini";
        if (use_entropy) c = "entropy";
        string depth = "inf";
        if (max_depth != -1) depth = to_string(max_depth);
        return "CART (depth=" + depth + ", leaf=" + to_string(min_leaf) + ", " + c + ")";
    }

    int get_node_count() const {return (int) nodes.size();}
};
