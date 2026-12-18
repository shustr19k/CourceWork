#include <windows.h>
#include "../include/Experiment.h"
#include "../include/RandomSearch.h"
#include "../include/EpsilonGreedyAgent.h"
#include "../include/UCBAgent.h"
#include "../include/SARSA.h"

int main() {
    SetConsoleOutputCP(CP_UTF8);

    try {
        // Рак груди: diagnosis M -> 1, B -> 0
        Dataset cancer("diagnosis");
        cancer.load("data/data.csv");
        cancer.drop_column("id");
        cancer.binarize_target("M");
        cancer.split(0.2, 5, 42);
        cancer.fill_missing();
        cout << "--- Рак груди ---\n" << cancer << '\n';

        // Диабет: Outcome уже 0/1
        Dataset diabetes("Outcome");
        diabetes.load("data/diabetes.csv");
        diabetes.drop_column("SkinThickness");   // 30 % нулей («не измерено»)
        diabetes.drop_column("Insulin");         // 49 % нулей
        diabetes.binarize_target(1.0f);
        diabetes.iqr();                          // убирает и нули в Glucose, BloodPressure, BMI
        diabetes.split(0.2, 5, 42);
        diabetes.fill_missing();
        cout << "--- Диабет ---\n" << diabetes << '\n';

        // Красное вино: quality >= 6 -> 1
        Dataset wine("quality");
        wine.load("data/winequality-red.csv");
        wine.binarize_target(6.0f);
        wine.split(0.2, 5, 42);
        wine.fill_missing();
        cout << "--- Вино ---\n" << wine << '\n';

        // Нормализованные копии для kNN; деревьям и лесу нормализация не нужна
        Dataset cancer_norm = cancer.copy();
        cancer_norm.normalize();
        Dataset diabetes_norm = diabetes.copy();
        diabetes_norm.normalize();
        Dataset wine_norm = wine.copy();
        wine_norm.normalize();

        // Методы подбора (полный перебор Experiment запускает сам: это эталон)
        EpsilonSchedule schedule(1.0, 0.05, 0.97);
        RandomSearch random_search;
        EpsilonGreedyAgent eps_greedy(schedule);
        UCBAgent ucb;
        QLearningAgent q_learning(schedule);
        SarsaAgent sarsa(schedule);
        // Адреса агентов: Experiment работает с любым из них через указатель на базовый класс Agent
        vector<Agent*> agents = {&random_search, &eps_greedy, &ucb, &q_learning, &sarsa};

        // Пары «набор + модель»: kNN — на нормализованных копиях, дерево и лес — на исходных
        vector<string> names = {"cancer", "diabetes", "wine"};
        vector<Dataset> raw = {cancer, diabetes, wine};
        vector<Dataset> norm = {cancer_norm, diabetes_norm, wine_norm};
        vector<string> models = {"knn", "tree", "forest"};

        // Меню: повторяется, пока не выбран выход
        while (true) {
            cout << "\n1 — полный прогон №" << Experiment::next_number("result/run_")
                 << ": 3 набора x 3 модели, около часа\n"
                 << "2 — быстрый показ №" << Experiment::next_number("result/demo_")
                 << ": диабет + дерево, каждый метод по одному разу, несколько секунд\n"
                 << "0 — выход\n> ";
            string choice;
            if (!getline(cin, choice)) break;   // ввод закончился
            if (choice == "0") break;
            if (choice == "1") {
                Experiment experiment("result/run_", 0.3, 5);
                for (int m = 0; m < 3; m++)          // сначала быстрые модели, лес — в конце
                    for (int d = 0; d < 3; d++) {
                        if (m == 0) experiment.compare(norm[d], m, names[d] + "_" + models[m], agents);
                        else experiment.compare(raw[d], m, names[d] + "_" + models[m], agents);
                    }
                cout << "Готово: результаты в " << experiment.get_folder() << '\n';
            }
            else if (choice == "2") {
                Experiment experiment("result/demo_", 0.3, 1);
                experiment.compare(diabetes, 1, "diabetes_tree", agents);
                cout << "Готово: результаты в " << experiment.get_folder() << '\n';
            }
            else cout << "Нет такого пункта: введите 0, 1 или 2\n";
        }
    }
    catch (const exception& e) {
        cout << "Ошибка: " << e.what() << '\n';
    }
    return 0;
}
