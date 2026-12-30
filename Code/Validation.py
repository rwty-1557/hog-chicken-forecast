"""Run Q-learning within each fixed order and compare orders by rolling validation loss."""
import argparse
import json
import itertools
from settings import INTERMEDIATE, RESULTS, read, output_root
from Search_Inputs import inputs, levels, benchmark, residual, learn, coefficients, RULES
from Q_Learning import CONFIG as cfg, folds, episode_search, select
import numpy as np
import pandas as pd


# ==============================================
# 1. Validation loss and query-budget comparison
# ==============================================
def loss(ape):
    """Percentage-point loss on 29 weeks and the worst two of five windows."""
    windows = ape[..., folds].mean(axis=-1)
    w = cfg['weight']
    return w * ape.mean(axis=-1) + (1 - w) * np.sort(windows, axis=-1)[..., -2:].mean(axis=-1)


def budget_audit(market, values, eligible, optimum, picks, folder):
    """Appendix B compares the best eligible loss seen at each query budget."""
    records = []
    scores = np.where(eligible, values, values[255] + abs(values - values[255]) + 1e-08)

    def reward(tag, mask, rule):
        return (scores[mask], None)

    for seed, selected in zip(cfg['seeds'], picks):
        policy, trace = episode_search(market, seed, values[255], reward)
        assert selected == (policy if eligible[policy] else 255)
        sampled = [row[3] for row in trace]
        random = [255] + np.random.default_rng(seed).permutation(np.arange(1, 255))[:len(sampled) - 1].tolist()
        for method, path in [('Q', sampled), ('Random', random)]:
            best = 255
            for count, mask in enumerate(path, 1):
                if eligible[mask] and values[mask] < values[best]:
                    best = mask
                if count in (32, 64, 128):
                    records.append((market, count, method, int(best == optimum), values[best]))
    frame = pd.DataFrame(records, columns=['market', 'queries', 'method', 'hit', 'loss'])
    summary = frame.groupby(['market', 'queries', 'method']).agg(
        hits=('hit', 'sum'), runs=('hit', 'size'), mean_best_J=('loss', 'mean'))
    summary.to_csv(folder / (market + '_budget.csv'))


# ===========================================================
# 2. Retention, context and rule selection by candidate order
# ===========================================================
def order_search(market, order, data, folder, rebuild):
    """Learn s and c first, then search the topic and rule pairs for this order."""
    tag = market + order
    seeds = cfg['seeds']
    y = data['y']
    source = INTERMEDIATE / 'validation' / (tag + '_responses.npz')
    archive = {} if rebuild else dict(np.load(source, allow_pickle=False))
    if rebuild:
        archive['level'] = levels(data, list(map(int, order)))

    def base(s):
        return benchmark(y, archive['level'], s)

    def curve(s, c, k):
        key = f'{s:.2f}_{c}_{k:03}'
        if key not in archive:
            if not rebuild:
                raise ValueError('Missing validation inputs for ' + tag + ' ' + key + '. Use --rebuild.')
            archive[key] = residual(data, y - base(s), c, k)
        return archive[key]

    # 1. The first sampled combination provides the reward reference in each run.
    domains = [cfg['retention'], cfg['contexts'], cfg['initial_masks'][market], cfg['slope_multipliers']]
    scores = {}

    def score(key):
        if key not in scores:
            s, c, k, factor = key
            b = base(s)
            x = curve(s, c, k)
            X, E = [np.lib.stride_tricks.sliding_window_view(v, 52)[:-1] for v in (x, (y - b)[149:])]
            a = np.clip((X * E).sum(1) / np.maximum((X * X).sum(1), 1e-12), -1, 1)
            forecast = b[201:] + factor * a * x[52:]
            scores[key] = loss(100 * abs(forecast - y[201:]) / y[201:])
        return scores[key]
    trials = [learn(domains, cfg['screen_budget'][market], seed, score) for seed in seeds]
    picks = [trial[0] for trial in trials]
    first = min(picks, key=score)
    s, c = first[:2]
    full = list(itertools.product(*domains))
    reference = min(full, key=score)
    pd.DataFrame([(*key,score(key),picks.count(key)) for key in full],
                 columns=['s','context','mask','multiplier','loss','greedy_hits']).to_csv(
                     folder/(tag+'_stage1.csv'),index=False)
    print(tag, 'stage 1', first, score(first), flush=True)

    # 2. Each search begins with the full topic set under each of twelve rules.
    b = base(s)
    e = y - b
    base_loss = loss(abs(e[201:]) * 100 / y[201:])
    response = {}

    def evaluate(mask):
        if mask not in response:
            x = curve(s, c, mask)
            forecasts = b[201:] + coefficients(x, e[149:], y[149:]) * x[52:]
            errors = abs(forecasts - y[201:]) * 100 / y[201:]
            response[mask] = (forecasts, loss(errors), errors.mean(1))
        return response[mask]

    def reward(tag, k, j):
        _, values, mape = evaluate(k)
        return (values[j], mape[j])

    def key(pair):
        k, j = pair
        return (reward(tag, k, j)[0], k.bit_count(), k, j)
    choices = []
    seen = set()
    for seed in seeds:
        pair, log = episode_search(tag, seed, base_loss, reward, RULES, cfg['joint_budget'], True)
        choices.append(pair)
        seen.update(((r[3], r[4]) for r in log))
    joint = min(choices, key=key)
    pairs = list(itertools.product(range(1, 256), range(len(RULES))))
    audit = min(pairs, key=key)
    pd.DataFrame([(k,j,*reward(tag,k,j),(k,j) in seen,choices.count((k,j))) for k,j in pairs],
                 columns=['mask','rule','loss','mape','visited','greedy_hits']).to_csv(
                     folder/(tag+'_stage2.csv'),index=False)
    pd.DataFrame([(seed,*p,*q,score(p),key(q)[0]) for seed,p,q in zip(seeds,picks,choices)],
                 columns=['seed','s','context','screen_mask','multiplier','joint_mask','rule',
                          'screen_loss','joint_loss']).to_csv(folder/(tag+'_starts.csv'),index=False)
    grid = np.stack([evaluate(k)[0][joint[1]] for k in range(256)])
    if rebuild:
        np.savez_compressed(folder / source.name, **archive)
    report = dict(market=market,order=order,s=s,context=c,screen_mask=first[2],
                  multiplier=first[3],screen_loss=score(first),screen_opt=score(reference),
                  screen_opt_s=reference[0],screen_opt_context=reference[1],
                  screen_opt_mask=reference[2],screen_opt_multiplier=reference[3],
                  screen_gap=score(first)-score(reference),joint_gap=key(joint)[0]-key(audit)[0],
                  screen_sc_hits=sum(p[:2]==first[:2] for p in picks),
                  screen_full_hits=picks.count(first),screen_seen=len(set.union(*(v for _,v in trials))),
                  joint_mask=joint[0],rule=joint[1],joint_loss=key(joint)[0],
                  joint_rank=1+sum(key(k)[0]<key(joint)[0] for k in pairs),joint_seen=len(seen),
                  audit_mask=audit[0],audit_rule=audit[1],audit_loss=key(audit)[0])
    return (report, grid)


# =====================================================================
# 3. Compare orders, select final topics and audit the learned settings
# =====================================================================
def run(market, rebuild=False):
    # The shortlist combines training diagnostics and low-order alternatives.
    # Order_Check.py reproduces that evidence. Each learning run takes the
    # order as given. Compare stage 2 hybrid losses before the news bound.
    data = inputs(market)
    y = data['y']
    folder = output_root() / 'validation'
    folder.mkdir(parents=True, exist_ok=True)
    cases = [order_search(market, o, data, folder, rebuild) for o in cfg['orders'][market]]
    best, grid = min(cases, key=lambda x: x[0]['joint_loss'])
    pd.DataFrame([r for r, _ in cases]).to_csv(folder / (market + '_orders.csv'), index=False)

    # 3. Score all subsets under the selected rule. The all-topic reference
    # supplies the fixed comparator for every single-topic add-back check.
    mask, cap, picks, values, eligible = select(market, grid, y[200:229], y[201:])
    eligible[0] = False
    check = min(np.flatnonzero(eligible).tolist(), key=lambda k: (values[k], -k.bit_count(), k))
    params = dict(market=market,order=list(map(int,best['order'])),s=best['s'],context=best['context'],
                  rule=best['rule'],mask=mask,cap=cap,indices=[j for j in range(8) if mask>>j&1])
    (folder / (market + '_final.json')).write_text(json.dumps(params, indent=2) + '\n', encoding='utf-8')
    pd.DataFrame(dict(mask=range(256),loss=values,eligible=eligible,
                      greedy_hits=[picks.count(k) for k in range(256)])).to_csv(
                          folder/(market+'_selection.csv'),index=False)
    pd.DataFrame([dict(market=market, mask=mask, loss=values[mask], audit_mask=check,
                       audit_loss=values[check], gap=values[mask]-values[check],
                       eligible_count=int(eligible.sum()))]).to_csv(folder/(market+'_audit.csv'), index=False)
    budget_audit(market, values, eligible, check, picks, folder)
    print(market, 'selected', params, 'eligible enumeration', check, 'J', values[mask], flush=True)
    # Check references only after all three decisions have been made.
    reference = read(market + '_final.json')
    if any((params[k] != reference[k] for k in params if k != 'cap')) or abs(reference['cap'] - cap) > 1e-07:
        raise ValueError('Selection differs from the published parameters. Inspect the validation reports.')
    expected = pd.read_csv(RESULTS / (market + '_validation.csv'), float_precision='round_trip')
    np.testing.assert_array_equal(expected.week, data['week'][201:])
    np.testing.assert_allclose(grid, expected.iloc[:, 1:].to_numpy().T, rtol=0, atol=1e-05)
    return params


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild',action='store_true',help='Regenerate ARIMAX and Chronos-2 validation responses.')
    parser.add_argument('--target', choices=['chicken', 'hog', 'all'], default='all')
    args = parser.parse_args()
    for name in ['chicken', 'hog'] if args.target == 'all' else [args.target]:
        run(name, args.rebuild)
