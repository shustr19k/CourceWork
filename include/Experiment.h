#pragma once
#include <chrono>
#include <filesystem>
#include <iomanip>
#include "GridSearch.h"

// Итог одного запуска метода
struct RunResult {
    int answer;       // ответ метода — номер конфигурации
    int trainings;    // сколько обучений потрачено
    int steps;        // сколько шагов сделано
    double seconds;   // сколько секунд шёл запуск
};

// Суммы по нескольким запускам одного метода (в таблицу идут средние)
struct Stats {
    int runs = 0;
    int hits = 0;             // сколько раз ответ — лучшая конфигурация полного перебора
    double trainings = 0;
    double steps = 0;
    double cv = 0;            // CV ответа
    double rank = 0;          // место ответа среди всех конфигураций (1 — лучшая)
    double accuracy = 0;      // accuracy ответа на test
    double f1 = 0;            // F1 ответа на test
    double seconds = 0;
};

// Эксперимент: на паре «набор данных + модель» запускает полный перебор (эталон) и остальные методы,
// пишет результаты в текстовые файлы папки прогона result/run_N/
class Experiment {
private:
    string folder;              // папка прогона, например "result/run_3/"
    double share;               // бюджет методов — доля от числа обучений полного перебора
    int repeats;                // сколько раз запускать случайные методы (seed 1, 2, ...)
    int step_limit;             // не больше step_limit * бюджет шагов на один запуск
    vector<double> cv;          // cv[arm] — настоящая CV конфигурации (из полного перебора)
    vector<double> test_acc;    // accuracy конфигурации на test (-1 — ещё не считали)
    vector<double> test_f1;     // F1 конфигурации на test

    // Место конфигурации arm среди всех по CV (1 — лучшая)
    int rank_of(int arm) const {
        int rank = 1;
        for (int a = 0; a < (int) cv.size(); a++)
            if (cv[a] > cv[arm] + 1e-12) rank++;
        return rank;
    }

    // Лучшая CV среди всех конфигураций
    double best_cv() const {
        double best = cv[0];
        for (int a = 1; a < (int) cv.size(); a++)
            if (cv[a] > best) best = cv[a];
        return best;
    }

    // Заголовок файла вероятностей: ручки a0, a1, ... или действия Q-learning (k-, k+, ..., stay)
    static string probs_header(int size, const Environment& env) {
        string s = "step";
        if (size == env.get_arms()) {
            for (int a = 0; a < size; a++) s += "\ta" + to_string(a);
            return s;
        }
        vector<string> names = env.get_param_names();
        for (int j = 0; j < (int) names.size(); j++) s += "\t" + names[j] + "-\t" + names[j] + "+";
        return s + "\tstay";
    }

    // Один запуск: «выбрать конфигурацию -> обучить, получить награду -> обновить» до конца бюджета.
    // Каждый шаг пишется в steps, вероятности — только для первого запуска метода
    RunResult run_once(Agent& agent, Environment& env, int budget,
                       const string& tag, int repeat, ofstream& steps) {
        agent.reset(env);
        ofstream probs;
        if (repeat == 1) {
            probs.open(folder + tag + "_probs_" + agent.name() + ".txt");
            probs << probs_header((int) agent.action_probabilities().size(),
                                  env) << '\n';
        }
        chrono::steady_clock::time_point start = chrono::steady_clock::now();
        int step = 0;
        while (env.get_trainings() < budget && step < step_limit * budget) {
            double eps = agent.get_epsilon();
            vector<double> p = agent.action_probabilities();
            int arm = agent.select_arm();
            double reward = env.pull(arm);
            agent.update(arm, reward);
            step++;
            steps << agent.name() << '\t' << repeat << '\t' << step << '\t'
                  << env.get_trainings() << '\t' << arm << '\t' << reward
                  << '\t' << agent.best_arm() << '\t' << eps << '\n';
            if (probs.is_open()) {
                probs << step;
                for (int i = 0; i < (int) p.size(); i++) probs << '\t' << p[i];
                probs << '\n';
            }
        }
        RunResult r;
        r.answer = agent.best_arm();
        r.trainings = env.get_trainings();
        r.steps = step;
        r.seconds = chrono::duration<double>(chrono::steady_clock::now()
                                             - start).count();
        return r;
    }

    // Добавить запуск в суммы: CV и место ответа, метрики на test; строка в консоль
    void add_run(Stats& s, const RunResult& r, const Environment& env, const string& name, int repeat) {
        if (test_acc[r.answer] < 0) {
            Metrics m = env.test_score(r.answer);
            test_acc[r.answer] = m.accuracy();
            test_f1[r.answer] = m.f1();
        }
        int rank = rank_of(r.answer);
        s.runs++;
        if (rank == 1) s.hits++;
        s.trainings += r.trainings;
        s.steps += r.steps;
        s.cv += cv[r.answer];
        s.rank += rank;
        s.accuracy += test_acc[r.answer];
        s.f1 += test_f1[r.answer];
        s.seconds += r.seconds;
        cout << "  " << name << ", запуск " << repeat << ": обучений " << r.trainings << ", шагов " << r.steps
             << ", ответ " << env.config_name(r.answer) << " (CV " << cv[r.answer] << ", место " << rank
             << "), " << r.seconds << " с\n";
    }

    // Итог метода: средние по запускам — строка в summary.txt и в консоль
    void print_row(const string& tag, const string& method, const Stats& s) {
        ofstream summary(folder + "summary.txt", ios::app);
        summary << fixed << setprecision(4) << tag << '\t' << method << '\t' << s.runs << '\t'
                << s.trainings / s.runs << '\t' << s.steps / s.runs << '\t' << s.cv / s.runs << '\t'
                << best_cv() << '\t' << s.hits << '\t' << s.rank / s.runs << '\t' << s.accuracy / s.runs << '\t'
                << s.f1 / s.runs << '\t' << s.seconds / s.runs << '\n';
        cout << "  ИТОГ " << method << ": обучений " << s.trainings / s.runs << ", CV ответа " << s.cv / s.runs
             << " (лучшая " << best_cv() << "), оптимум в " << s.hits << " из " << s.runs
             << ", среднее место " << s.rank / s.runs << ", accuracy на test " << s.accuracy / s.runs << "\n\n";
    }

public:
    // prefix — начало имени папки ("result/run_"); номер подбирается сам, старые прогоны не трогаются
    Experiment(const string& prefix, double budget_share, int repeat_count, int limit = 20) {
        if (budget_share <= 0 || budget_share > 1) throw invalid_argument("Доля бюджета должна быть в (0, 1]");
        if (repeat_count < 1) throw invalid_argument("Число повторов должно быть не меньше 1");
        if (limit < 1) throw invalid_argument("Лимит шагов должен быть не меньше 1");
        share = budget_share;
        repeats = repeat_count;
        step_limit = limit;
        folder = prefix + to_string(next_number(prefix)) + "/";
        filesystem::create_directories(folder);
        ofstream summary(folder + "summary.txt");
        if (!summary) throw runtime_error("Не удалось создать файл в " + folder);
        summary << "# доля бюджета " << share << ", повторов " << repeats << ", лимит шагов " << step_limit
                << " x бюджет\n";
        summary << "pair\tmethod\truns\ttrainings\tsteps\tcv\tbest_cv\thits\trank\ttest_acc\ttest_f1\tseconds\n";
    }

    // Номер нового прогона: первый n, для которого папки prefix + n ещё нет
    static int next_number(const string& prefix) {
        int n = 1;
        while (filesystem::exists(prefix + to_string(n))) n++;
        return n;
    }

    string get_folder() const {return folder;}

    // Сравнить методы на паре «набор + модель»; tag — короткое имя пары для имён файлов
    void compare(const Dataset& ds, int model, const string& tag, const vector<Agent*>& agents) {
        cout << "=== " << tag << " ===\n";
        ofstream steps(folder + tag + "_steps.txt");
        steps << "method\trepeat\tstep\ttrainings\tarm\treward\tanswer\teps\n";

        // 1. Полный перебор — эталон: после него известна настоящая CV каждой конфигурации
        GridSearch grid;
        Environment full(ds, model);
        int total = full.get_arms() * full.get_k();
        RunResult g = run_once(grid, full, total, tag, 1, steps);
        cv.assign(full.get_arms(), 0);
        test_acc.assign(full.get_arms(), -1);
        test_f1.assign(full.get_arms(), -1);
        ofstream table(folder + tag + "_grid.txt");
        table << "arm\tcv\tconfig\n";
        for (int a = 0; a < full.get_arms(); a++) {
            cv[a] = full.cv_score(a);   // всё уже посчитано перебором: новых обучений нет
            table << a << '\t' << cv[a] << '\t' << full.config_name(a) << '\n';
        }
        Stats grid_stats;
        add_run(grid_stats, g, full, grid.name(), 1);
        print_row(tag, grid.name(), grid_stats);

        // 2. Остальные методы: бюджет — доля share от обучений полного перебора
        int budget = (int) (share * total);
        for (int i = 0; i < (int) agents.size(); i++) {
            Agent& agent = *agents[i];
            int runs = 1;
            if (agent.is_random()) runs = repeats;
            Stats s;
            for (int r = 1; r <= runs; r++) {
                agent.set_seed(r);
                Environment env(ds, model);
                RunResult result = run_once(agent, env, budget, tag, r, steps);
                add_run(s, result, env, agent.name(), r);
            }
            print_row(tag, agent.name(), s);
        }
    }
};
