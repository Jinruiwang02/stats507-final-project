"""Reproduce the encoding comparison and the later-cohort risk profile."""
import math
import inspect
from sklearn.isotonic import IsotonicRegression
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder
from sklearn.impute import SimpleImputer
from .analysis import (CAT, FEATURES, ROOT, SOURCES, build_cohort, download_data,
                       make_model, score, split_cohort, fit_sigmoid, recalibrate)


def logistic(amount_bins, term_indicators):
    model = make_model('logistic', 0.1)
    transforms = model.named_steps['prepare'].transformers
    if amount_bins:
        kbd_kwargs = dict(n_bins=10, encode='onehot', strategy='quantile', subsample=None)
        if 'quantile_method' in inspect.signature(KBinsDiscretizer.__init__).parameters:
            kbd_kwargs['quantile_method'] = 'linear'
        transforms.append(('amount_bins', KBinsDiscretizer(**kbd_kwargs), ['log_amount']))
    if term_indicators:
        term = Pipeline([('missing', SimpleImputer(strategy='constant', fill_value=-1)),
                         ('levels', OneHotEncoder(handle_unknown='infrequent_if_exist',
                                                  min_frequency=100))])
        transforms.append(('term_indicators', term, ['term_months']))
    return model


def run():
    download_data()
    out = ROOT / 'results'
    raw = pd.concat([pd.read_csv(ROOT/'data/raw'/f, low_memory=False)
                     for f in SOURCES if f.endswith('.csv')], ignore_index=True)
    frame, audit = build_cohort(raw)
    del raw
    groups = split_cohort(frame)
    train, valid, test = (groups[k] for k in ['train', 'validation', 'test'])
    dev = pd.concat([train, valid])
    records, categories = [], []
    for period, fit, evaluate in [('2013', train, valid), ('2020-21', dev, test)]:
        for name in CAT + ['industry']:
            known = set(fit[name].dropna())
            s = evaluate[name]
            categories.append(dict(period=period, feature=name, fit_levels=len(known),
                                   missing=s.isna().sum(), unseen=(s.notna() & ~s.isin(known)).sum(),
                                   n=len(s)))
        no_term = logistic(False, False)
        key, trans, cols = no_term.named_steps['prepare'].transformers[0]
        no_term.named_steps['prepare'].transformers[0] = (key, trans, [x for x in cols if x != 'term_months'])
        specs = [('Without term', no_term), ('Logistic', logistic(False, False)), ('Amount bins', logistic(True, False)),
                 ('Term indicators', logistic(False, True)), ('Both additions', logistic(True, True)),
                 ('Boosting', make_model('boosting', 31))]
        for label, model in specs:
            model.fit(fit[FEATURES], fit.target)
            p = model.predict_proba(evaluate[FEATURES])[:, 1]
            records.append(dict(period=period, model=label, **score(evaluate.target, p)))
            if period == '2020-21' and label == 'Both additions':
                cal = groups['calibration']
                pc = model.predict_proba(cal[FEATURES])[:, 1]
                sigmoid = fit_sigmoid(cal.target, pc)
                isotonic = IsotonicRegression(out_of_bounds='clip').fit(pc, cal.target)
                calibrated = [('Raw', p), ('Sigmoid', recalibrate(sigmoid, p)),
                              ('Isotonic', isotonic.predict(p))]
                pd.DataFrame([dict(method=m, **score(test.target, q)) for m, q in calibrated]
                             ).to_csv(out/'encoding_calibration.csv', index=False)
            if period == '2020-21' and label in ('Boosting', 'Term indicators', 'Both additions'):
                order = np.argsort(-p, kind='stable')
                k = math.ceil(len(test) / 10)
                summary = []
                for group, idx in [('Top decile', order[:k]), ('Other loans', order[k:]),
                                   ('All loans', order)]:
                    g = test.iloc[idx]
                    summary.append(dict(group=group, loans=len(g), events=g.target.sum(),
                        event_rate=g.target.mean(), mean_score=p[idx].mean(),
                        median_amount=g.GrossApproval.median(), median_term=g.term_months.median(),
                        term_120_share=g.term_months.eq(120).mean(),
                        median_rate=g.initial_rate.median()))
                slug = {'Boosting': 'boosting', 'Term indicators': 'term', 'Both additions': 'both'}[label]
                pd.DataFrame(summary).to_csv(out/f'risk_profile_{slug}.csv', index=False)
                bins = pd.DataFrame({'p': p, 'y': test.target.to_numpy()})
                bins.groupby(pd.qcut(p, 10, duplicates='drop'), observed=True).agg(
                    predicted=('p','mean'), observed=('y','mean'), n=('y','size')).to_csv(
                        out/f'later_reliability_{slug}.csv',index=False)
    pd.DataFrame(records).to_csv(out/'encoding_comparison.csv', index=False)
    pd.DataFrame(categories).to_csv(out/'category_audit.csv', index=False)


if __name__ == '__main__':
    run()
