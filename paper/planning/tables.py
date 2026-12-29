"""Generate paper inputs from committed summaries using only the standard library."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / 'results' / 'planning'


def load(name):
    with (BASE / (name + '.csv')).open(encoding='utf8') as stream:
        return list(csv.DictReader(stream))


def write(name, lines):
    text = ''.join(' & '.join(line) + r'\\' + '\n' for line in lines)
    (HERE / (name + '.tex')).write_text(text, encoding='utf8', newline='\n')


def interval(r):
    d, lo, hi = [float(r[k]) for k in ['mean', 'lower', 'upper']]
    return f'${d:.2f}~[{lo:.2f},{hi:.2f}]$'


def main():
    worlds = {'reference': 'Reference', 'liquidity': 'Late funds',
              'fatigue': 'Fatigue', 'balance': 'Balance'}
    names = {'constant': 'Training rate', 'ensemble': 'Ensemble', 'law': 'True law'}
    write('accuracy', [[names[r['model']], f"{float(r['accuracy'])*100:.2f}",
                        f"{float(r['sensitivity'])*100:.2f}", f"{float(r['specificity'])*100:.2f}",
                        f"{float(r['brier']):.5f}"] for r in load('prediction')])
    pairs = {(r['period'], r['world'], r['left'], r['right']): interval(r)
             for r in load('paired') if r['metric'] == 'utility'}
    write('streams', [[name, pairs['stream', w, 'plan', 'reliable'],
                       pairs['stream', w, 'plan', 'plan_never'],
                       pairs['stream', w, 'adaptive', 'reliable']]
                      for w, name in worlds.items()])
    costs = {(r['world'], r['required']): r for r in load('confirmation/summary')}
    lines = []
    for world, name in worlds.items():
        a, b = (costs[world, k] for k in ('1', '2'))
        lines.append([name, a['alarms'], b['alarms'],
                      f"{float(a['gain']):.2f}", f"{float(b['gain']):.2f}"])
    write('warnings', lines)
    means = {r['policy']: r for r in load('means')
             if r['period'] == 'stream' and r['world'] == 'reference'}
    names = {'eligible': 'Nominal', 'never': 'Never', 'reliable': 'One-step',
             'plan_never': 'Plan, no read', 'plan': 'Plan', 'adaptive': 'Adaptive'}
    write('resources', [[name, f"{float(means[k]['utility']):.2f}",
                         f"{float(means[k]['paid'])*100:.2f}",
                         f"{float(means[k]['reads'])*100:.2f}",
                         f"{float(means[k]['reminders']):.3f}"]
                        for k, name in names.items()])


if __name__ == '__main__':
    main()

