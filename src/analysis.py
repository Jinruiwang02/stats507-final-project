"""Download, audit, model and evaluate the pinned SBA release.

Run from the repository root with python -m src.analysis.
All dates use calendar years. Test labels never enter model selection.
"""
from pathlib import Path
import hashlib
import json
import math
import platform
import time
import urllib.request

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 507
ASOF = pd.Timestamp('2026-09-30')
LABEL_MATURITY_CUTOFF = pd.Timestamp('2020-01-01')
BASE_URL = 'https://data.sba.gov/sites/default/files/uploaded_resources/'
SOURCES = {
    '7a_2010_2019.csv': BASE_URL + 'FOIA_7a_FY2010_FY2019_asof_260930.csv',
    '7a_2020_present.csv': BASE_URL + 'FOIA_7a_FY2020_Present_asof_260930.csv',
    'dictionary.xlsx': BASE_URL + '7a_504_foia_data_dictionary.xlsx',
}
NUM = ['log_amount', 'guarantee_share', 'term_months', 'initial_rate']
CAT = ['state', 'business_type', 'business_age', 'processing', 'interest_type']
FEATURES = NUM + CAT + ['industry']
DATES = ['AsOfDate', 'ApprovalDate', 'FirstDisbursementDate', 'ChargeOffDate', 'PaidInFullDate']
EXCLUSION_KEYS = ['exact_duplicate_rows_removed', 'not_7a', 'malformed_date',
    'undisbursed_or_cancelled', 'unsupported_status', 'missing_first_disbursement',
    'missing_or_invalid_approval', 'invalid_amount', 'insufficient_follow_up',
    'invalid_event_date', 'known_chargeoff_missing_date', 'invalid_payment_date']
REQUIRED = DATES + ['LocationID', 'Program', 'GrossApproval', 'SBAGuaranteedApproval', 'TermInMonths',
                    'InitialInterestRate', 'ProjectState', 'BusinessType', 'BusinessAge',
                    'ProcessingMethod', 'FixedorVariableInterestInd', 'NaicsCode',
                    'LoanStatus', 'GrossChargeOffAmount']


def download_data():
    """Download the pinned SBA 7(a) release files if not already cached locally."""
    raw = ROOT / 'data/raw'
    raw.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, url in SOURCES.items():
        dest = raw / name
        if not dest.exists():
            tmp = dest.with_suffix(dest.suffix + '.part')
            try:
                with urllib.request.urlopen(url, timeout=180) as response, tmp.open('wb') as out:
                    while block := response.read(1024 * 1024):
                        out.write(block)
                tmp.replace(dest)
            except Exception as exc:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f'Download failed: {url}. Download manually to {dest}.') from exc
        digest = hashlib.file_digest(dest.open('rb'), 'sha256').hexdigest()
        manifest.append(dict(file=name, url=url, bytes=dest.stat().st_size, sha256=digest))
    old = ROOT / 'results/source_manifest.json'
    if old.exists():
        previous = json.loads(old.read_text())
        previous = {r['file']: r['sha256'] for r in previous}
        for row in manifest:
            if row['file'] in previous and previous[row['file']] != row['sha256']:
                raise ValueError(f"Source bytes changed: {row['file']}. Inspect before replacing manifest.")
    return manifest


def normalize_status(s):
    return s.astype('string').str.upper().str.replace(r'[^A-Z]', '', regex=True)


def build_cohort(raw):
    """Five calendar year cumulative incidence among fully observed disbursed loans.

    Later charge offs are negatives for this fixed horizon target. EXEMPT is
    retained when dates give complete administrative follow up. Missing event
    dates for known charge offs are excluded, never assigned zero.
    """
    missing = set(REQUIRED) - set(raw)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    raw = raw.copy()
    audit = {'raw_rows': len(raw)}
    # LocationID identifies the lender rather than an individual loan.
    duplicate = raw.duplicated()
    audit['exact_duplicate_rows_removed'] = int(duplicate.sum())
    raw = raw.loc[~duplicate].copy()
    status_counts = normalize_status(raw.LoanStatus).value_counts(dropna=False).to_dict()
    status_counts = {str(k): int(v) for k, v in status_counts.items()}
    # No names or addresses are retained in model inputs or saved predictions.
    raw['_row_id'] = pd.util.hash_pandas_object(raw, index=False).astype('uint64').astype(str)
    malformed_date = pd.Series(False, index=raw.index)
    for col in DATES:
        original = raw[col]
        raw[col] = pd.to_datetime(original, errors='coerce')
        malformed_date |= original.notna() & original.astype('string').str.strip().ne('') & raw[col].isna()
    if not raw.AsOfDate.eq(ASOF).all():
        raise ValueError('Unexpected or missing AsOfDate; pinned release check failed.')
    raw['horizon_end'] = raw.FirstDisbursementDate + pd.DateOffset(years=5)
    status = normalize_status(raw.LoanStatus)
    charge = raw.ChargeOffDate
    first = raw.FirstDisbursementDate
    approval = raw.ApprovalDate
    amount = pd.to_numeric(raw.GrossApproval, errors='coerce')
    balance = pd.to_numeric(raw.GrossChargeOffAmount, errors='coerce')
    reason = pd.Series('retained', index=raw.index, dtype='string')
    checks = [
        ('not_7a', ~raw.Program.astype('string').str.strip().str.upper().eq('7A')),
        ('malformed_date', malformed_date),
        ('undisbursed_or_cancelled', status.isin(['CANCLD', 'COMMIT', 'NOTFUNDED'])),
        ('unsupported_status', ~status.isin(['PIF', 'CHGOFF', 'EXEMPT', 'CANCLD', 'COMMIT', 'NOTFUNDED'])),
        ('missing_first_disbursement', first.isna()),
        ('missing_or_invalid_approval', approval.isna() | (approval > first)),
        ('invalid_amount', amount.isna() | (amount <= 0)),
        ('insufficient_follow_up', raw.horizon_end > ASOF),
        ('invalid_event_date', (charge < first) | (charge > ASOF)),
        ('known_chargeoff_missing_date', charge.isna() & (status.eq('CHGOFF') | balance.gt(0))),
        ('invalid_payment_date', (raw.PaidInFullDate < first) | (raw.PaidInFullDate > ASOF)),
    ]
    for label, invalid in checks:
        mask = reason.eq('retained') & invalid.fillna(True)
        reason.loc[mask] = label
        audit[label] = int(mask.sum())
    df = raw.loc[reason.eq('retained')].copy()
    df['target'] = (df.ChargeOffDate.notna() & (df.ChargeOffDate <= df.horizon_end)).astype(int)
    df['year'] = df.FirstDisbursementDate.dt.year
    df['log_amount'] = np.log1p(pd.to_numeric(df.GrossApproval, errors='coerce'))
    df['guarantee_share'] = pd.to_numeric(df.SBAGuaranteedApproval, errors='coerce') / pd.to_numeric(df.GrossApproval)
    df.loc[~df.guarantee_share.between(0, 1), 'guarantee_share'] = np.nan
    df['term_months'] = pd.to_numeric(df.TermInMonths, errors='coerce').where(lambda x: x > 0)
    df['initial_rate'] = pd.to_numeric(df.InitialInterestRate, errors='coerce').where(lambda x: x.between(0, 100))
    mappings = dict(state='ProjectState', business_type='BusinessType', business_age='BusinessAge',
                    processing='ProcessingMethod', interest_type='FixedorVariableInterestInd')
    for name, source in mappings.items():
        df[name] = df[source].astype('string').str.strip().replace('', pd.NA)
    code = df.NaicsCode.astype('string').str.replace(r'\.0$', '', regex=True)
    sector = code.str.extract(r'^(\d{2})\d{4}$', expand=False)
    # Harmonize sectors combined in standard NAICS sector reporting.
    df['industry'] = sector.replace({'32':'31', '33':'31', '45':'44', '49':'48'})
    # sklearn preprocessing uses numpy NaN rather than pandas NA.
    for name in CAT + ['industry']:
        df[name] = df[name].astype(object).where(df[name].notna(), np.nan)
    audit['retained_rows'] = len(df)
    audit['five_year_events'] = int(df.target.sum())
    audit['later_chargeoffs_labeled_zero'] = int((df.ChargeOffDate > df.horizon_end).sum())
    audit['status_counts_raw'] = status_counts
    audit['raw_columns'] = list(raw.columns.drop(['_row_id', 'horizon_end']))
    audit['exclusion_counts'] = {k: audit[k] for k in EXCLUSION_KEYS}
    assert audit['raw_rows'] == sum(audit['exclusion_counts'].values()) + len(df)
    # Keep LocationID only for lender-level cluster bootstrap, not as a model feature.
    df['_lender_cluster'] = raw.loc[df.index, 'LocationID'].astype('string').fillna('MISSING').to_numpy()
    return df.reset_index(drop=True), audit


def split_cohort(df):
    """Separate later evaluation from overlapping historical diagnostics."""
    groups = {
        'train': df.loc[df.year.between(2010, 2012)],
        'validation': df.loc[df.year.eq(2013)],
        'calibration': df.loc[df.year.eq(2014)],
        'historical_diagnostic': df.loc[df.year.between(2015, 2019)],
        'test': df.loc[df.year.between(2020, 2021)],
    }
    for name, part in groups.items():
        if part.empty or part.target.nunique() < 2:
            raise ValueError(f'Empty or single class split: {name}')
        if name in ['train','validation','calibration']:
            assert (part.horizon_end < LABEL_MATURITY_CUTOFF).all()
        elif name == 'test':
            assert (part.FirstDisbursementDate >= LABEL_MATURITY_CUTOFF).all()
        assert (part.horizon_end <= ASOF).all()
    return {k: v.copy() for k, v in groups.items()}


def make_model(kind, parameter, industry=True):
    cats = CAT + (['industry'] if industry else [])
    numeric = Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                        ('scale', StandardScaler())])
    if kind == 'logistic':
        categorical = Pipeline([('impute', SimpleImputer(strategy='constant', fill_value='Missing')),
                                ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=True))])
        estimator = LogisticRegression(C=parameter, max_iter=1500, solver='lbfgs', random_state=SEED)
    else:
        categorical = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan,
                                     encoded_missing_value=np.nan, max_categories=63)
        estimator = HistGradientBoostingClassifier(max_iter=150, learning_rate=.08,
                    max_leaf_nodes=parameter, min_samples_leaf=50, max_bins=64,
                    categorical_features=list(range(len(NUM), len(NUM)+len(cats))),
                    early_stopping=False, random_state=SEED)
    pre = ColumnTransformer([('num', numeric, NUM), ('cat', categorical, cats)])
    return Pipeline([('prepare', pre), ('model', estimator)])


def score(y, p):
    y, p = np.asarray(y), np.asarray(p)
    k = max(1, math.ceil(.1 * len(y)))
    # Stable row order resolves ties reproducibly. Uniform model ties are arbitrary.
    order = np.argsort(-p, kind='stable')[:k]
    recall = y[order].sum() / y.sum() if y.sum() else np.nan
    return dict(n=len(y), events=int(y.sum()), prevalence=float(y.mean()),
                average_precision=float(average_precision_score(y, p)),
                recall_top10=float(recall), precision_top10=float(y[order].mean()),
                brier=float(brier_score_loss(y, p)), roc_auc=float(roc_auc_score(y, p)),
                mean_prediction=float(p.mean()))


def fit_sigmoid(y, p):
    # Sigmoid of log odds, fitted only on the independent calibration cohort.
    logit = np.log(np.clip(p, 1e-6, 1-1e-6) / np.clip(1-p, 1e-6, 1-1e-6))[:, None]
    return LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000).fit(logit, y)


def recalibrate(calibrator, p):
    logit = np.log(np.clip(p, 1e-6, 1-1e-6) / np.clip(1-p, 1e-6, 1-1e-6))[:, None]
    return calibrator.predict_proba(logit)[:, 1]


def period_views(frame):
    return {
        'historical_2015_2019': frame.loc[frame.year.between(2015,2019)],
        'later_2020_2021': frame.loc[frame.year.between(2020,2021)],
        'combined_retrospective': frame,
    }


def cluster_brier_intervals(predictions, out, repetitions=2000):
    """Paired bootstrap of current lender LocationID clusters.

    All rows within a sampled cluster are retained with cluster multiplicity.
    Intervals condition on fitted models and the observed time periods.
    """
    rows=[]
    for period,part in period_views(predictions).items():
        wide=part.pivot(index='row_id',columns='model',values='probability')
        info=part.drop_duplicates('row_id').set_index('row_id').reindex(wide.index)
        y=info.target.to_numpy()
        cluster=info.lender_cluster.astype(str).to_numpy()
        for family in ['logistic','boosting']:
            raw=wide[family].to_numpy()
            for suffix in ['_calibrated','_isotonic']:
                delta=(wide[family+suffix].to_numpy()-y)**2-(raw-y)**2
                g=pd.DataFrame({'cluster':cluster,'delta':delta}).groupby('cluster').delta.agg(['sum','size'])
                rng=np.random.default_rng(SEED)
                samples=rng.integers(0,len(g),size=(repetitions,len(g)))
                sums=g['sum'].to_numpy(); sizes=g['size'].to_numpy()
                boot=sums[samples].sum(axis=1)/sizes[samples].sum(axis=1)
                rows.append(dict(period=period,comparison=family+suffix+' minus '+family,
                    clusters=len(g),repetitions=repetitions,n=len(y),difference=delta.mean(),
                    low=np.quantile(boot,.025),high=np.quantile(boot,.975),
                    relative_change=delta.mean()/np.mean((raw-y)**2)))
    result=pd.DataFrame(rows)
    result.to_csv(out/'lender_cluster_brier.csv',index=False)
    return result


def validation_leaf_uncertainty(valid, candidate_predictions, out, repetitions=300):
    """Paired lender bootstrap, conditional on the two already fitted candidates."""
    clusters, codes=np.unique(valid._lender_cluster.astype(str),return_inverse=True)
    rng=np.random.default_rng(SEED)
    diffs=[]
    for _ in range(repetitions):
        counts=np.bincount(rng.integers(0,len(clusters),len(clusters)),minlength=len(clusters))
        weight=counts[codes]
        if np.sum(weight*valid.target.to_numpy())==0:
            continue
        diffs.append(average_precision_score(valid.target,candidate_predictions[31],sample_weight=weight)
                     -average_precision_score(valid.target,candidate_predictions[15],sample_weight=weight))
    observed=average_precision_score(valid.target,candidate_predictions[31])-average_precision_score(valid.target,candidate_predictions[15])
    pd.DataFrame([dict(comparison='31 leaves minus 15 leaves',difference=observed,
        low=np.quantile(diffs,.025),high=np.quantile(diffs,.975),clusters=len(clusters),repetitions=len(diffs))]).to_csv(out/'validation_leaf_uncertainty.csv',index=False)


def run_models(groups, out):
    train,valid,cal=[groups[k] for k in ['train','validation','calibration']]
    evaluation=pd.concat([groups['historical_diagnostic'],groups['test']],ignore_index=True)
    dev=pd.concat([train,valid],ignore_index=True)
    search,metrics,predictions,yearly,parameters,diagnostics=[],[],[],[],[],[]
    validation_candidates={}
    for kind,options in [('logistic',[.1,1.]),('boosting',[15,31])]:
        choices=[]
        for parameter in options:
            start=time.perf_counter()
            model=make_model(kind,parameter)
            model.fit(train[FEATURES],train.target)
            vp=model.predict_proba(valid[FEATURES])[:,1]
            if kind=='boosting':validation_candidates[parameter]=vp
            row=dict(model=kind,parameter=parameter,seconds=time.perf_counter()-start,**score(valid.target,vp))
            search.append(row);choices.append(row)
        best=max(choices,key=lambda x:x['average_precision'])['parameter']
        for industry in [True,False]:
            name=kind if industry else kind+'_without_industry'
            print('Fitting fixed specification',name,best,flush=True)
            model=make_model(kind,best,industry)
            model.fit(dev[FEATURES],dev.target)
            pcal=model.predict_proba(cal[FEATURES])[:,1]
            sigmoid=fit_sigmoid(cal.target,pcal)
            isotonic=IsotonicRegression(out_of_bounds='clip').fit(pcal,cal.target)
            parameters.append(dict(model=name,a=float(sigmoid.intercept_[0]),b=float(sigmoid.coef_[0,0]),
                formula='calibrated_probability = sigmoid(a + b * logit(raw_probability))',
                fit_year=2014,n=len(cal),events=int(cal.target.sum()),
                isotonic_knots=len(isotonic.X_thresholds_)))
            # Persist fitted estimators locally so additional cohorts need only prediction.
            import joblib
            model_dir=ROOT/'data/models';model_dir.mkdir(exist_ok=True)
            joblib.dump(dict(model=model,sigmoid=sigmoid,isotonic=isotonic),model_dir/(name+'.joblib'))
            rawp=model.predict_proba(evaluation[FEATURES])[:,1]
            for suffix,pred in [('',rawp),('_calibrated',recalibrate(sigmoid,rawp)),('_isotonic',isotonic.predict(rawp))]:
                tag=name+suffix
                frame=pd.DataFrame(dict(row_id=evaluation._row_id,year=evaluation.year,target=evaluation.target,
                    lender_cluster=evaluation._lender_cluster,model=tag,probability=pred))
                predictions.append(frame)
                for period,part in period_views(frame).items():
                    metrics.append(dict(period=period,model=tag,**score(part.target,part.probability)))
                    if name in ['logistic','boosting']:
                        # Diagnostic recalibration check on evaluation labels (not used to adjust predictions).
                        diagnostic=fit_sigmoid(part.target,part.probability.to_numpy())
                        diagnostics.append(dict(period=period,model=tag,
                            diagnostic_a=float(diagnostic.intercept_[0]),diagnostic_b=float(diagnostic.coef_[0,0])))
                for year,part in frame.groupby('year'):
                    yearly.append(dict(model=tag,year=int(year),**score(part.target,part.probability)))
    prior=dev.target.mean()
    for period,part in period_views(evaluation).items():
        metrics.append(dict(period=period,model='constant_prior',**score(part.target,np.full(len(part),prior))))
    predictions=pd.concat(predictions,ignore_index=True)
    metrics=pd.DataFrame(metrics)
    metrics.to_csv(out/'period_metrics.csv',index=False)
    metrics.loc[metrics.period.eq('later_2020_2021')].to_csv(out/'test_metrics.csv',index=False)
    pd.DataFrame(search).to_csv(out/'validation_search.csv',index=False)
    pd.DataFrame(yearly).to_csv(out/'year_metrics.csv',index=False)
    pd.DataFrame(parameters).to_csv(out/'calibration_parameters.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(out/'calibration_diagnostics.csv',index=False)
    predictions.to_csv(out/'test_predictions.csv.gz',index=False)
    validation_leaf_uncertainty(valid,validation_candidates,out)
    return metrics,predictions


def make_figures(df, groups, predictions, out):
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
    cohort = df.groupby('year').target.agg(['size','mean'])
    fig, axes = plt.subplots(1,2,figsize=(10,3.25),layout='constrained')
    axes[0].bar(cohort.index,cohort['size']/1000,color='#315a7d')
    axes[0].set(xlabel='First disbursement year',ylabel='Eligible loans in thousands')
    axes[1].plot(cohort.index,cohort['mean']*100,marker='o',color='#a34f31')
    axes[1].set(xlabel='First disbursement year',ylabel='Five year charge off rate (%)')
    for ax in axes:
        ax.set_xticks(cohort.index[::2]); ax.tick_params(axis='x',rotation=45)
    fig.savefig(out/'cohorts.png',dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    for name in ['logistic','logistic_calibrated','boosting','boosting_calibrated','boosting_isotonic']:
        p = predictions.loc[predictions.model.eq(name) & predictions.year.ge(2020)]
        precision, recall, _ = precision_recall_curve(p.target,p.probability)
        axes[0].plot(recall,precision,label=name.replace('_',' '))
        observed, predicted = calibration_curve(p.target,p.probability,n_bins=10,strategy='quantile')
        axes[1].plot(predicted,observed,marker='o',markersize=3,label=name.replace('_',' '))
    base = groups['test'].target.mean()
    axes[0].axhline(base,color='gray',linestyle=':',label='Test prevalence')
    axes[0].set(xlabel='Recall',ylabel='Precision'); axes[0].legend(fontsize=7)
    axes[1].plot([0,1],[0,1],color='gray',linestyle=':')
    axes[1].set(xlabel='Mean predicted probability',ylabel='Observed event fraction',xlim=(0,.55),ylim=(0,.55))
    axes[1].legend(fontsize=7)
    fig.savefig(out/'performance.png',dpi=180); plt.close(fig)
    # Counts in each calibration bin make sparse tail behavior inspectable.
    bins=[]
    for (year,name), p in predictions.groupby(['year','model']):
        p=p.copy(); p['bin']=pd.qcut(p.probability,10,duplicates='drop')
        for label,g in p.groupby('bin',observed=True):
            bins.append(dict(year=int(year),model=name,bin=str(label),n=len(g),mean_prediction=g.probability.mean(),observed=g.target.mean()))
    pd.DataFrame(bins).to_csv(out.parent/'calibration_bins.csv',index=False)


def run(bootstrap_repetitions=2000):
    start=time.perf_counter()
    out=ROOT/'results'; out.mkdir(exist_ok=True)
    figures=out/'figures'; figures.mkdir(exist_ok=True)
    manifest=download_data()
    raw=pd.concat([pd.read_csv(ROOT/'data/raw'/name,low_memory=False)
                   for name in SOURCES if name.endswith('.csv')],ignore_index=True)
    df,audit=build_cohort(raw)
    del raw
    groups=split_cohort(df)
    df.groupby('year').target.agg(n='size',events='sum',prevalence='mean').to_csv(out/'cohort_statistics.csv')
    split_stats=pd.DataFrame([dict(split=k,n=len(g),events=int(g.target.sum()),prevalence=g.target.mean(),
        first_date=str(g.FirstDisbursementDate.min().date()),last_date=str(g.FirstDisbursementDate.max().date()))
        for k,g in groups.items()])
    split_stats.to_csv(out/'split_statistics.csv',index=False)
    df[FEATURES].isna().mean().rename('missing_fraction').to_csv(out/'feature_missingness.csv')
    pd.DataFrame([dict(split=k,feature=f,missing_fraction=g[f].isna().mean())
        for k,g in groups.items() for f in FEATURES]).to_csv(out/'split_missingness.csv',index=False)
    flow=[dict(step='Raw records',removed=0,remaining=audit['raw_rows'])]
    remaining=audit['raw_rows']
    for key,value in audit['exclusion_counts'].items():
        remaining-=value
        flow.append(dict(step=key,removed=value,remaining=remaining))
    assert remaining==audit['retained_rows']
    pd.DataFrame(flow).to_csv(out/'audit_flow.csv',index=False)
    print(split_stats.to_string(index=False),flush=True)
    metrics,predictions=run_models(groups,out)
    make_figures(df,groups,predictions,figures)
    cluster_brier_intervals(predictions,out,bootstrap_repetitions)
    audit['runtime_seconds']=time.perf_counter()-start
    audit['python_version']=platform.python_version()
    audit['sklearn_version']=sklearn.__version__
    audit['bootstrap_repetitions']=bootstrap_repetitions
    audit['label_maturity_cutoff']=str(LABEL_MATURITY_CUTOFF.date())
    audit['as_of_date']=str(ASOF.date())
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    (out/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(metrics.to_string(index=False),flush=True)
    print('Elapsed seconds',round(audit['runtime_seconds'],1),flush=True)
    return dict(audit=audit,splits=split_stats,metrics=metrics)


if __name__ == '__main__':
    run()
