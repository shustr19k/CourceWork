# Графики по результатам прогона. Запуск из папки проекта:  python plots.py result/run_1
# Для каждой пары «набор + модель» в папке <прогон>/plots появляются три рисунка:
#   <пара>_R6.png      — выигрыш методов со временем (требование R6)
#   <пара>_R5_eps.png  — ε и распределение значений гиперпараметров у ε-greedy (R4, R5)
#   <пара>_R5_q.png    — ε и вероятности действий Q-learning (R4, R5)
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')                      # рисуем сразу в файлы, без окон
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 10

WINDOW = 20      # окно скользящего среднего, шагов
LIMIT = 400      # на рисунках R5 — первые 400 шагов: дальше режим уже стационарный

# Цвет и подпись каждого метода — одни и те же на всех рисунках
COLORS = {'GridSearch': '#666666', 'RandomSearch': '#ee7fac', 'eps-greedy': '#257de0',
          'UCB1': '#f47230', 'Q-learning': '#00b894', 'SARSA': '#f2a600'}
NAMES = {'GridSearch': 'Полный перебор', 'RandomSearch': 'Случайный поиск', 'eps-greedy': 'ε-greedy',
         'UCB1': 'UCB1', 'Q-learning': 'Q-learning', 'SARSA': 'SARSA'}
# Понятные подписи для закодированных значений гиперпараметров
VALUE_NAMES = {'weights': {0: 'uniform', 1: 'distance'}, 'criterion': {0: 'gini', 1: 'entropy'},
               'max_features': {0: '√d', 1: 'd/2', 2: 'd'}, 'max_depth': {-1: 'нет'}}
# Вероятность: белый (0) -> тёмно-синий (1)
BLUES = LinearSegmentedColormap.from_list('blues', ['#ffffff', '#cce3fd', '#84b9f3', '#338ced',
                                                    '#1b64be', '#0e3d7e'])


def read_table(path):
    # Таблица из .txt: первая строка — имена столбцов, разделитель — табуляция, '#' — комментарий
    return pd.read_csv(path, sep='\t', comment='#')


def parse_configs(grid):
    # Из строк «max_depth=5, min_samples_leaf=16, criterion=1» — таблица значений по ручкам
    rows = []
    for text in grid['config']:
        row = {}
        for part in text.split(', '):
            name, value = part.split('=')
            row[name] = int(value)
        rows.append(row)
    return pd.DataFrame(rows)


def style_axes(ax):
    # Сетка и оси — светлые, чтобы не спорить с данными
    ax.grid(color='#e7e7e7', linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_color('#c2c2c2')


def average_curves(curves):
    # Среднее по запускам; если запуски разной длины — по тем, что ещё идут
    longest = max(len(c) for c in curves)
    table = np.full((len(curves), longest), np.nan)
    for i in range(len(curves)):
        table[i, :len(curves[i])] = curves[i]
    return np.nanmean(table, axis=0)


def plot_r6(pair, steps, cv, out):
    # R6: (а) скользящее среднее награды по шагам; (б) CV текущего ответа метода по числу обучений
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3.2), layout='constrained')
    for method in COLORS:
        d = steps[steps['method'] == method]
        if len(d) == 0:
            continue
        line = '-'
        if method in ['GridSearch', 'RandomSearch']:
            line = '--'                    # базовые методы — пунктиром
        rewards = []
        answers = []
        top = d['trainings'].max()
        t = np.arange(1, top + 1)
        for repeat, run in d.groupby('repeat'):
            rewards.append(run['reward'].rolling(WINDOW, min_periods=1).mean().values)
            # ответ метода в момент, когда потрачено t обучений
            idx = np.searchsorted(run['trainings'].values, t, side='right') - 1
            answers.append(cv[run['answer'].values[idx]])
        r = average_curves(rewards)
        if method != 'GridSearch':         # у перебора награда просто скачет по сетке: на (а) не рисуем
            ax1.plot(np.arange(1, len(r) + 1), r, line, color=COLORS[method], linewidth=1.4)
        ax2.plot(t, np.mean(answers, axis=0), line, color=COLORS[method], linewidth=1.4, label=NAMES[method])
    ax2.axhline(cv.max(), color='#191919', linewidth=0.8, linestyle=':')
    ax2.annotate('лучшая CV', (ax2.get_xlim()[1], cv.max()), ha='right', va='bottom', fontsize=9, color='#191919')
    ax1.set_title('а) Награда (скользящее среднее за %d шагов)' % WINDOW, fontsize=10)
    ax1.set_xlabel('Шаг')
    ax1.set_ylabel('Accuracy на фолде')
    ax2.set_title('б) CV текущего ответа метода', fontsize=10)
    ax2.set_xlabel('Число обучений классификатора')
    ax2.set_ylabel('CV')
    style_axes(ax1)
    style_axes(ax2)
    fig.legend(loc='outside lower center', ncol=3, frameon=False)
    fig.savefig(os.path.join(out, pair + '_R6.png'), dpi=200)
    plt.close(fig)


def plot_heatmap(ax, matrix, labels, title):
    # Строки — значения или действия, столбцы — шаги; чем темнее клетка, тем вероятнее выбор
    n = matrix.shape[1]
    image = ax.imshow(matrix, aspect='auto', cmap=BLUES, vmin=0, vmax=1, origin='lower',
                      interpolation='nearest', extent=(0.5, n + 0.5, -0.5, len(labels) - 0.5))
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_ylabel(title, fontsize=9)
    return image


def plot_eps_line(ax, steps, method):
    # Верхняя панель: ε по шагам (R4)
    eps = steps[(steps['method'] == method) & (steps['repeat'] == 1)]['eps'].values[:LIMIT]
    ax.plot(np.arange(1, len(eps) + 1), eps, color='#191919', linewidth=1.2)
    ax.set_ylabel('ε')
    ax.set_ylim(0, 1.05)
    style_axes(ax)


def plot_r5_eps(pair, folder, steps, grid, out):
    # R5 для ε-greedy: вероятность каждого значения гиперпараметра = сумма вероятностей ручек с этим значением
    probs = read_table(os.path.join(folder, pair + '_probs_eps-greedy.txt')).values[:LIMIT, 1:]
    configs = parse_configs(grid)
    params = list(configs.columns)
    heights = [1.2]
    for name in params:
        heights.append(len(configs[name].unique()) * 0.25 + 0.3)
    fig, axes = plt.subplots(len(params) + 1, 1, sharex=True, figsize=(6.5, sum(heights) + 0.6),
                             height_ratios=heights, layout='constrained')
    plot_eps_line(axes[0], steps, 'eps-greedy')
    axes[0].set_title('ε-greedy: ε и распределение значений гиперпараметров (скользящее среднее за %d шагов)'
                      % WINDOW, fontsize=10)
    for j in range(len(params)):
        name = params[j]
        values = list(configs[name].unique())
        matrix = []
        labels = []
        for v in values:
            arms = configs.index[configs[name] == v]
            p = pd.Series(probs[:, arms].sum(axis=1)).rolling(WINDOW, min_periods=1).mean().values
            matrix.append(p)
            labels.append(str(VALUE_NAMES.get(name, {}).get(v, v)))
        image = plot_heatmap(axes[j + 1], np.array(matrix), labels, name)
    axes[-1].set_xlabel('Шаг')
    fig.colorbar(image, ax=axes[1:], label='Вероятность', shrink=0.8)
    fig.savefig(os.path.join(out, pair + '_R5_eps.png'), dpi=200)
    plt.close(fig)


def plot_r5_q(pair, folder, steps, out):
    # R5 для Q-learning: вероятности действий «параметр на шаг вниз / вверх / остаться»
    table = read_table(os.path.join(folder, pair + '_probs_Q-learning.txt'))
    actions = list(table.columns[1:])
    probs = table.values[:LIMIT, 1:]
    labels = []
    for a in actions:
        if a == 'stay':
            labels.append('остаться')
        elif a.endswith('-'):
            labels.append(a[:-1] + ' ↓')
        else:
            labels.append(a[:-1] + ' ↑')
    matrix = []
    for i in range(len(actions)):
        matrix.append(pd.Series(probs[:, i]).rolling(WINDOW, min_periods=1).mean().values)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(6.5, 3.6), height_ratios=[1.2, 2.6],
                             layout='constrained')
    plot_eps_line(axes[0], steps, 'Q-learning')
    axes[0].set_title('Q-learning: ε и вероятности действий (скользящее среднее за %d шагов)' % WINDOW,
                      fontsize=10)
    image = plot_heatmap(axes[1], np.array(matrix), labels, 'Действие')
    axes[1].set_xlabel('Шаг')
    fig.colorbar(image, ax=axes[1], label='Вероятность')
    fig.savefig(os.path.join(out, pair + '_R5_q.png'), dpi=200)
    plt.close(fig)


def main():
    folder = sys.argv[1]
    out = os.path.join(folder, 'plots')
    os.makedirs(out, exist_ok=True)
    summary = read_table(os.path.join(folder, 'summary.txt'))
    pairs = list(summary['pair'].unique())
    for pair in pairs:
        steps = read_table(os.path.join(folder, pair + '_steps.txt'))
        grid = read_table(os.path.join(folder, pair + '_grid.txt'))
        cv = grid['cv'].values
        plot_r6(pair, steps, cv, out)
        plot_r5_eps(pair, folder, steps, grid, out)
        plot_r5_q(pair, folder, steps, out)
        print('готово:', pair)


main()
