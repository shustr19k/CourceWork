#pragma once
#include "Dataset.h"
#include "Metrics.h"
#include "kNN.h"
#include "CART.h"
#include "RandomForestModel.h"

// Среда для агента: сетка конфигураций гиперпараметров одного классификатора.
// «Потянуть ручку» arm = обучить классификатор с конфигурацией arm на K-1 фолдах
// и вернуть accuracy на оставшемся фолде (это награда).
class Environment {
private:
    Dataset data;
    int model;                       // 0 — kNN, 1 — дерево, 2 — лес
    vector<string> param_names;      // имена гиперпараметров
    vector<vector<int>> values;      // значения каждого гиперпараметра
    vector<vector<double>> cache;    // cache[arm][fold] — accuracy; -1 — ещё не считали
    vector<int> pulls;               // сколько раз тянули каждую ручку
    int trainings;                   // сколько раз реально обучали классификатор

    // Обучить любой классификатор и предсказать (работает через ссылку на базовый класс)
    static vector<int> train_predict(Classifier& clf, const vector<vector<float>>& x,
                                     const vector<int>& y, const vector<vector<float>>& x_check) {
        clf.fit(x, y);
        return clf.predict(x_check);
    }

    // Создать классификатор с конфигурацией arm, обучить на train, предсказать для check
    vector<int> fit_predict(int arm, const vector<int>& train, const vector<int>& check) const {
        vector<int> c = get_config(arm);
        vector<vector<float>> x = data.get_matrix(train);
        vector<int> y = data.get_labels(train);
        vector<vector<float>> x_check = data.get_matrix(check);
        if (model == 0) {
            KNNClassifier clf(c[0], c[1], c[2] == 1);
            return train_predict(clf, x, y, x_check);
        }
        if (model == 1) {
            DecisionTree clf(c[0], c[1], c[2] == 1);
            return train_predict(clf, x, y, x_check);
        }
        RandomForestModel clf(c[0], c[1], c[3], c[2]);
        return train_predict(clf, x, y, x_check);
    }

    // Все строки фолдов, кроме фолда skip (skip = -1 — все фолды, то есть все не-test строки)
    vector<int> rows_except(int skip) const {
        vector<int> rows;
        for (int f = 0; f < data.get_k(); f++) {
            if (f == skip) continue;
            for (int i = 0; i < (int) data.get_fold(f).size(); i++)
                rows.push_back(data.get_fold(f)[i]);
        }
        return rows;
    }

    // accuracy конфигурации arm на фолде fold (с кэшем и счётчиком обучений)
    double score(int arm, int fold) {
        if (cache[arm][fold] < 0) {
            vector<int> pred = fit_predict(arm, rows_except(fold), data.get_fold(fold));
            cache[arm][fold] = Metrics(data.get_labels(data.get_fold(fold)), pred).accuracy();
            trainings++;
        }
        return cache[arm][fold];
    }

public:
    Environment(const Dataset& ds, int model_type) : data(ds) {
        if (ds.get_k() < 2) throw logic_error("Сначала split: нужны фолды");
        model = model_type;
        if (model == 0) {
            // weights: 0 — uniform, 1 — distance
            param_names = {"k", "p", "weights"};
            values = {{1, 3, 5, 7, 9, 11, 15, 21, 31}, {1, 2, 3}, {0, 1}};
        }
        else if (model == 1) {
            // max_depth: -1 — без ограничения; criterion: 0 — gini, 1 — entropy
            param_names = {"max_depth", "min_samples_leaf", "criterion"};
            values = {{2, 3, 4, 5, 6, 8, 10, -1}, {1, 2, 4, 8, 16}, {0, 1}};
        }
        else if (model == 2) {
            // max_features: 0 — sqrt(d), 1 — d/2, 2 — d
            param_names = {"n_estimators", "max_depth", "max_features", "min_samples_leaf"};
            values = {{5, 10, 20, 50, 100}, {3, 5, 8, -1}, {0, 1, 2}, {1, 4}};
        }
        else throw invalid_argument("Тип модели: 0 — kNN, 1 — дерево, 2 — лес");
        // assign — очень крутая штучка, полностью заменяет данные контейнера
        cache.assign(get_arms(), vector<double>(data.get_k(), -1));
        pulls.assign(get_arms(), 0);
        trainings = 0;
    }

    // Число конфигураций (ручек) = произведение длин списков значений
    int get_arms() const {
        int n = 1;
        for (int j = 0; j < (int) values.size(); j++) n *= (int) values[j].size();
        return n;
    }

    int get_trainings() const {return trainings;}
    int get_k() const {return data.get_k();}
    const vector<string>& get_param_names() const {return param_names;}
    const vector<vector<int>>& get_values() const {return values;}

    // Номер ручки -> позиции в списках значений (как цифры числа в смешанной системе счисления)
    vector<int> get_position(int arm) const {
        if (arm < 0 || arm >= get_arms()) throw out_of_range("Нет ручки " + to_string(arm));
        vector<int> pos(values.size());
        for (int j = (int) values.size() - 1; j >= 0; j--) {
            pos[j] = arm % (int) values[j].size();
            arm /= (int) values[j].size();
        }
        return pos;
    }

    // Позиции -> номер ручки
    int get_arm(const vector<int>& pos) const {
        int arm = 0;
        for (int j = 0; j < (int) values.size(); j++)
            arm = arm * (int) values[j].size() + pos[j];
        return arm;
    }

    // Значения гиперпараметров конфигурации arm
    vector<int> get_config(int arm) const {
        vector<int> pos = get_position(arm);
        vector<int> c;
        for (int j = 0; j < (int) values.size(); j++) c.push_back(values[j][pos[j]]);
        return c;
    }

    string config_name(int arm) const {
        vector<int> c = get_config(arm);
        string s;
        for (int j = 0; j < (int) c.size(); j++) {
            if (j > 0) s += ", ";
            s += param_names[j] + "=" + to_string(c[j]);
        }
        return s;
    }

    // Потянуть ручку: в n-й раз берём фолд n mod K
    double pull(int arm) {
        get_position(arm);   // проверка номера ручки
        int fold = pulls[arm] % data.get_k();
        pulls[arm]++;
        return score(arm, fold);
    }

    // Средняя accuracy по всем K фолдам (обычная кросс-валидация)
    double cv_score(int arm) {
        get_position(arm);
        double sum = 0;
        for (int f = 0; f < data.get_k(); f++) sum += score(arm, f);
        return sum / data.get_k();
    }

    // Итог: обучить на всех не-test строках, проверить на test (в счётчик не входит)
    Metrics test_score(int arm) const {
        vector<int> pred = fit_predict(arm, rows_except(-1), data.get_test());
        return Metrics(data.get_labels(data.get_test()), pred);
    }
};
