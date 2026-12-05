import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
OUT = ROOT / 'data/processed'
QUALITY = ROOT / 'data/quality'
OUT.mkdir(parents=True, exist_ok=True)
QUALITY.mkdir(parents=True, exist_ok=True)

cols = ['SK_ID_CURR','TARGET','CODE_GENDER','DAYS_BIRTH',
        'DAYS_EMPLOYED','AMT_INCOME_TOTAL','AMT_CREDIT','AMT_ANNUITY',
        'NAME_EDUCATION_TYPE','NAME_HOUSING_TYPE','OCCUPATION_TYPE',
        'EXT_SOURCE_1','EXT_SOURCE_2','EXT_SOURCE_3',
        'APARTMENTS_AVG','LIVINGAREA_AVG','NAME_CONTRACT_TYPE']

# Load only the columns needed for analysis.
a = pd.read_csv(RAW / 'credit_risk_applicants.csv', usecols=cols)
prev = pd.read_csv(RAW / 'credit_risk_previous_loans.csv', usecols=[
    'SK_ID_PREV', 'SK_ID_CURR', 'NAME_CONTRACT_STATUS', 'DAYS_DECISION'])
meta = pd.read_csv(RAW / 'credit_risk_metadata.csv', encoding='latin1')

df = a[cols].copy()
print('Employment placeholder:', df.DAYS_EMPLOYED.eq(365243).sum())
print('Positive employment days:', df.DAYS_EMPLOYED.gt(0).sum())
print('Unknown gender:', df.CODE_GENDER.eq('XNA').sum())
df['AGE'] = -df.DAYS_BIRTH / 365.25
df['EMPLOYMENT_YEARS'] = -df.DAYS_EMPLOYED.where(df.DAYS_EMPLOYED <= 0) / 365.25
df['OCCUPATION_TYPE'] = df.OCCUPATION_TYPE.fillna('Unknown')
print(df[['AGE','EMPLOYMENT_YEARS','AMT_INCOME_TOTAL',
          'AMT_CREDIT','AMT_ANNUITY']].describe().round(2))
print('Missing % after cleaning:')
print((df.isna().mean()*100).round(2))
df['INCOME_GROUP'] = pd.qcut(df.AMT_INCOME_TOTAL, 4, duplicates='drop')
df['AGE_GROUP'] = pd.cut(df.AGE, [18,30,40,50,60,75])
df['CREDIT_INCOME_RATIO'] = df.AMT_CREDIT / df.AMT_INCOME_TOTAL

print('Previous decisions after current application:', prev.DAYS_DECISION.gt(0).sum())
past = prev[prev.DAYS_DECISION <= 0].copy()
past['REFUSED'] = past.NAME_CONTRACT_STATUS.eq('Refused')
h = past.groupby('SK_ID_CURR').agg(
    PREV_COUNT=('SK_ID_PREV','size'),
    REFUSAL_COUNT=('REFUSED','sum'))
df = df.merge(h, on='SK_ID_CURR', how='left', validate='one_to_one')
df['HISTORY'] = np.select(
    [df.PREV_COUNT.isna(), df.REFUSAL_COUNT.gt(0)],
    ['No record','Prior refusal'], default='No prior refusal')
print('Rows after merge:', len(df))
print(past.NAME_CONTRACT_STATUS.value_counts())
print(df.groupby('HISTORY').TARGET.agg(['size','mean']).round(4))
df['DAYS_EMPLOYED'] = df.DAYS_EMPLOYED.where(df.DAYS_EMPLOYED <= 0)
df.to_csv(OUT / 'credit_risk_applicants_cleaned.csv', index=False)
h.to_csv(OUT / 'previous_loan_history.csv')

# Count missing values in the complete raw files, in batches to save memory.
quality = []
for name in ['credit_risk_applicants.csv', 'credit_risk_previous_loans.csv']:
    total = 0
    missing = 0
    for chunk in pd.read_csv(RAW / name, chunksize=50000, low_memory=False):
        total += len(chunk)
        missing = missing + chunk.isna().sum()
    quality.append(pd.DataFrame({'dataset': name, 'column': missing.index,
        'rows': total, 'missing_count': missing.values,
        'missing_percent': (missing.values / total * 100).round(4)}))
for name, data in [('applicants_cleaned', df), ('previous_loan_history', h), ('metadata', meta)]:
    missing = data.isna().sum()
    quality.append(pd.DataFrame({'dataset': name, 'column': missing.index,
        'rows': len(data), 'missing_count': missing.values,
        'missing_percent': (missing.values / len(data) * 100).round(4)}))
pd.concat(quality, ignore_index=True).to_csv(QUALITY / 'data_quality_summary.csv', index=False)
print('Raw previous loan rows:', len(prev))
print('Cleaned applicant rows:', len(df))
