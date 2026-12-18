#pragma once
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <typeinfo>
#include <cmath>
#include <random>
#include <algorithm>
using namespace std;

// Набор данных: признаки по столбцам (имя -> значения) и бинарная целевая метка.
// Порядок работы: load (чтение) -> drop_column -> binarize_target -> iqr -> split
//                 -> fill_missing -> normalize -> get_matrix / get_labels.
class Dataset
{
private:
    string target_name;
    vector<string> names;
    unordered_map<string, vector<float>> columns;
    vector<string> raw_target;
    vector<int> labels;   // метки 0/1 после binarize_target
    vector<int> test_rows;
    vector<vector<int>> folds;

    // Все строки, кроме test
    vector<int> train_rows() const {
        vector<bool> is_test(get_rows(), false);
        for (int t = 0; t < (int) test_rows.size(); t++)
            is_test[test_rows[t]] = true;
        vector<int> rows;
        for (int i = 0; i < get_rows(); i++)
            if (!is_test[i]) rows.push_back(i);
        return rows;
    }

    // Убрать по краям ячейки пробелы, \r и кавычки
    static string trim(const string& s) {
        const string junk = " \t\r\"";
        size_t b = s.find_first_not_of(junk);
        if (b == string::npos) return "";
        size_t e = s.find_last_not_of(junk);
        return s.substr(b, e - b + 1);
    }

    // Прочитать число из ячейки. true — ячейка числовая (пустая = пропуск, NaN).
    static bool to_float(const string& s, float& value) {
        if (s.empty()) { value = NAN; return true; }
        try {
            size_t pos = 0;
            value = stof(s, &pos);
            return pos == s.size();          // "12abc": stof прочитает 12, но строка не число
        }
        catch (const invalid_argument&) { return false; }   // "M", "red" и т.п.
        catch (const out_of_range&)     { return false; }
    }

public:
    // Создать пустой набор данных. target — имя целевого столбца (ответа).
    Dataset(const string& target) {
        if (target.empty())
            throw invalid_argument("Не задано имя целевого столбца");
        target_name = target;
    }

    // Прочитать CSV по относительному пути (data/...)
    void load(const string& file) {
        ifstream fin(file);
        if (!fin)
            throw runtime_error("Не открылся " + file + " (запускайте программу из папки проекта)");
        fin >> *this;
    }

    // Независимая копия набора, как df.copy() в pandas
    Dataset copy() const {
        Dataset result = *this;
        return result;
    }

    int get_rows() const {return (int) raw_target.size();}
    int get_cols() const {return (int) names.size();}
    const vector<string>& get_names() const {return names;}
    const vector<int>& get_test() const {return test_rows;}
    int get_k() const {return (int) folds.size();}

    // Строки фолда номер k (от 0 до K-1)
    const vector<int>& get_fold(int k) const {
        if (k < 0 || k >= (int) folds.size())
            throw out_of_range("Нет фолда с номером " + to_string(k));
        return folds[k];
    }

    // Удалить столбец по имени (дропну айди)
    void drop_column(const string& name) {
        for (int j = 0; j < (int) names.size(); j++) {
            if (names[j] == name) {
                names.erase(names.begin() + j);   // убрать имя из списка
                columns.erase(name);              // убрать сами значения
                return;
            }
        }
        throw invalid_argument("Нет столбца: " + name);
    }

    // Текстовый ответ: positive -> 1, остальные -> 0 (в data.csv "M" -> 1, "B" -> 0)
    void binarize_target(const string& positive) {
        labels.clear();
        int count = 0;   // сколько объектов попало в класс 1
        for (int i = 0; i < get_rows(); i++) {
            if (raw_target[i] == positive) {
                labels.push_back(1);
                count++;
            }
            else labels.push_back(0);
        }
        if (count == 0 || count == get_rows())
            throw runtime_error("Все объекты в одном классе: проверьте \"" + positive + "\"");
    }

    // Числовой ответ: значение >= threshold -> 1, иначе 0 (вино: quality >= 6 -> 1)
    void binarize_target(float threshold) {
        labels.clear();
        int count = 0;   // сколько объектов попало в класс 1
        for (int i = 0; i < get_rows(); i++) {
            float value;
            if (!to_float(raw_target[i], value) || isnan(value))
                throw runtime_error("Строка " + to_string(i + 2) + ": ответ не число");
            if (value >= threshold) {
                labels.push_back(1);
                count++;
            }
            else labels.push_back(0);
        }
        if (count == 0 || count == get_rows())
            throw runtime_error("Все объекты в одном классе: проверьте порог " + to_string(threshold));
    }
    // Отложить test и разбить остальные строки на k фолдов.
    // Каждый класс раскладываем отдельно, чтобы доля классов везде была как во всём наборе.
    void split(double test_share, int k, unsigned seed) {
        if (labels.empty()) throw logic_error("Сначала binarize_target");
        if (test_share <= 0 || test_share >= 1) throw invalid_argument("Доля test должна быть от 0 до 1");
        if (k < 2) throw invalid_argument("Фолдов должно быть не меньше 2");

        mt19937 gen(seed);
        test_rows.clear();
        folds.clear();
        folds.resize(k);
        int next = 0;
        for (int cls = 0; cls <= 1; cls++) {
            // номера строк этого класса
            vector<int> rows;
            for (int i = 0; i < get_rows(); i++)
                if (labels[i] == cls) rows.push_back(i);
            shuffle(rows.begin(), rows.end(), gen);   // перемешать

            int n_test = (int) round(rows.size() * test_share);
            for (int t = 0; t < (int) rows.size(); t++) {
                if (t < n_test) test_rows.push_back(rows[t]);
                else {
                    folds[next].push_back(rows[t]);
                    next = (next + 1) % k;
                }
            }
        }
    }

    // Удалить строки-выбросы по правилу IQR: значение вне [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
    // хотя бы в одном столбце. Вызывать до split.
    void iqr() {
        if (!folds.empty()) throw logic_error("iqr нужно вызывать до split");
        int n = get_rows();
        vector<bool> keep(n, true);

        for (int j = 0; j < (int) names.size(); j++) {
            vector<float>& col = columns[names[j]];
            vector<float> sorted = col;
            sort(sorted.begin(), sorted.end());
            float q1 = sorted[n / 4];
            float q3 = sorted[3 * n / 4];
            float range = q3 - q1;
            for (int i = 0; i < n; i++)
                if (col[i] < q1 - 1.5 * range || col[i] > q3 + 1.5 * range) keep[i] = false;
        }

        for (int j = 0; j < (int) names.size(); j++) {
            vector<float>& col = columns[names[j]];
            vector<float> new_col;
            for (int i = 0; i < n; i++)
                if (keep[i]) new_col.push_back(col[i]);
            col = new_col;
        }
        vector<string> new_target;
        vector<int> new_labels;
        for (int i = 0; i < n; i++) {
            if (keep[i]) {
                new_target.push_back(raw_target[i]);
                if (!labels.empty()) new_labels.push_back(labels[i]);
            }
        }
        raw_target = new_target;
        labels = new_labels;
        cout << "Удалено выбросов (IQR): " << n - get_rows() << " строк\n";
    }

    // Пропуски (пустые ячейки, NaN) -> медиана столбца по train
    void fill_missing() {
        if (folds.empty()) throw logic_error("Сначала split: медиана считается только по train");
        vector<int> train = train_rows();
        for (int j = 0; j < (int) names.size(); j++) {
            vector<float>& col = columns[names[j]];
            vector<float> known;
            for (int t = 0; t < (int) train.size(); t++)
                if (!isnan(col[train[t]])) known.push_back(col[train[t]]);
            sort(known.begin(), known.end());
            int m = (int) known.size();
            float median;
            if (m % 2 == 1) median = known[m / 2];
            else median = (known[m / 2 - 1] + known[m / 2]) / 2;

            int filled = 0;
            for (int i = 0; i < get_rows(); i++) {
                if (isnan(col[i])) {
                    col[i] = median;
                    filled++;
                }
            }
            if (filled > 0)
                cout << "Столбец \"" << names[j] << "\": " << filled << " пропусков заменено медианой " << median << "\n";
        }
    }

    // z-нормализация: (x - среднее) / СКО, среднее и СКО — по train
    void normalize() {
        if (folds.empty()) throw logic_error("Сначала split: среднее и СКО считаются только по train");
        vector<int> train = train_rows();
        for (int j = 0; j < (int) names.size(); j++) {
            vector<float>& col = columns[names[j]];
            double sum = 0;
            for (int t = 0; t < (int) train.size(); t++)
                sum += col[train[t]];
            double mean = sum / train.size();

            double sq = 0;
            for (int t = 0; t < (int) train.size(); t++)
                sq += (col[train[t]] - mean) * (col[train[t]] - mean);
            double sd = sqrt(sq / train.size());

            for (int i = 0; i < get_rows(); i++)
                col[i] = (float) ((col[i] - mean) / sd);
        }
    }

    // Таблица признаков для строк rows: строки × признаки (как X в sklearn)
    vector<vector<float>> get_matrix(const vector<int>& rows) const {
        vector<vector<float>> x(rows.size(), vector<float>(names.size()));
        for (int j = 0; j < (int) names.size(); j++) {
            const vector<float>& col = columns.at(names[j]);
            for (int r = 0; r < (int) rows.size(); r++)
                x[r][j] = col[rows[r]];
        }
        return x;
    }

    // Метки 0/1 для строк rows (как y в sklearn)
    vector<int> get_labels(const vector<int>& rows) const {
        vector<int> y;
        for (int r = 0; r < (int) rows.size(); r++)
            y.push_back(labels[rows[r]]);
        return y;
    }

    // Первая строка — имена (ключи хэш-мапы), остальные — значения.
    friend istream& operator>>(istream& in, Dataset& ds) {
        string line, cell;

        // 1. Заголовок
        if (!getline(in, line)) throw runtime_error("Пустой файл: нет строки заголовка");
        vector<string> header;
        stringstream hs(line);
        while (getline(hs, cell, ',')) header.push_back(trim(cell));
        if (!header.empty() && header.back().empty()) header.pop_back(); // лишняя запятая (data.csv)

        int target_col = -1;
        for (int j = 0; j < (int)header.size(); j++)
            if (header[j] == ds.target_name) target_col = j;
        if (target_col == -1) throw invalid_argument("Нет целевого столбца: " + ds.target_name);

        // 2. Строки: сначала всё как текст по столбцам — числовой ли столбец,
        //    станет ясно только после просмотра всех его ячеек
        vector<vector<string>> raw(header.size());
        int line_no = 1;
        while (getline(in, line)) {
            line_no++;
            if (trim(line).empty()) continue;            // пустая строка в конце файла
            vector<string> cells;
            stringstream rs(line);
            while (getline(rs, cell, ',')) cells.push_back(trim(cell));
            if (cells.size() != header.size())
                throw runtime_error("Строка " + to_string(line_no) + ": полей " + to_string(cells.size())
                                    + ", а в заголовке " + to_string(header.size()));
            for (size_t j = 0; j < cells.size(); j++) raw[j].push_back(cells[j]);
        }

        // 3. Разбор столбцов: целевой — как строки, нечисловые — выбрасываем с сообщением
        ds.names.clear(); ds.columns.clear(); ds.labels.clear();
        ds.test_rows.clear(); ds.folds.clear();
        for (int j = 0; j < (int)header.size(); j++) {
            if (j == target_col) { ds.raw_target = raw[j]; continue; }
            vector<float> values(raw[j].size());
            bool numeric = true;
            for (size_t i = 0; i < raw[j].size() && numeric; i++)
                numeric = to_float(raw[j][i], values[i]);
            if (!numeric) {
                cout << "Столбец \"" << header[j] << "\" нечисловой, удалён\n";
                continue;
            }
            ds.names.push_back(header[j]);
            ds.columns[header[j]] = values;
        }
        return in;
    }

    // (методичка сем. 2, стр. 46–49).
    friend ostream& operator<<(ostream& out, const Dataset& ds) {
        if (typeid(out) == typeid(ofstream)) {
            // файл: полный CSV, который потом читается обратно через >>
            for (const string& name : ds.names) out << name << ',';
            out << ds.target_name << '\n';
            for (int i = 0; i < ds.get_rows(); i++) {
                for (const string& name : ds.names) out << ds.columns.at(name)[i] << ',';
                if (ds.labels.empty()) out << ds.raw_target[i] << '\n';
                else out << ds.labels[i] << '\n';
            }
            return out;
        }
        // консоль: краткая сводка, а не 1600 строк
        out << "Объектов: " << ds.get_rows() << ", признаков: " << ds.get_cols()
            << ", целевой столбец: " << ds.target_name << '\n';
        if (!ds.labels.empty()) {
            int pos = 0;
            for (int y : ds.labels) pos += y;
            out << "Класс 1: " << pos << ", класс 0: " << ds.get_rows() - pos << '\n';
        }
        if (!ds.folds.empty()) {
            out << "test: " << ds.test_rows.size() << ", фолды:";
            for (int f = 0; f < (int) ds.folds.size(); f++) out << ' ' << ds.folds[f].size();
            out << '\n';
        }
        return out;
    }
};
