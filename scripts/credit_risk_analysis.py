# # Consumer Lending Risk Insights Through Data-Driven Analytics
# ## Case study
# The purpose of this study is to understand which customers have payment difficulties and how a lending company can reduce risk without rejecting good customers.
# 
# `TARGET = 1` means payment difficulties. `TARGET = 0` means other cases (called non-defaulters in this assignment). The unit of analysis is one current applicant. Amounts are kept in the dataset's original currency units.
# 
# Keep the three original CSV files in data/raw. Run the cells from top to bottom.

# ## 1. Load the data
# Import basic libraries and read the three files. Only the previous-loan columns needed for this analysis are loaded to save memory.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest
from pathlib import Path

sns.set_theme(style='whitegrid')
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
CHARTS = ROOT / 'visualizations'
CHARTS.mkdir(exist_ok=True)

a = pd.read_csv(RAW / 'credit_risk_applicants.csv', low_memory=False)
prev = pd.read_csv(RAW / 'credit_risk_previous_loans.csv', usecols=[
    'SK_ID_PREV', 'SK_ID_CURR', 'NAME_CONTRACT_STATUS',
    'DAYS_DECISION', 'AMT_CREDIT', 'CNT_PAYMENT'])
meta = pd.read_csv(RAW / 'credit_risk_metadata.csv', encoding='latin1')

print('Applicants:', a.shape)
print('Previous loans (selected columns):', prev.shape)
print('Metadata:', meta.shape)
print(meta[['Row', 'Description']].head().to_string(index=False))

# ## 2. Understand the data
# Check types, sample records, missing values, duplicates and target distribution. The target must not be filled with an assumed value.

print(a.iloc[:5, :8].to_string(index=False))
print(a.dtypes.value_counts())
print('Duplicate applicant IDs:', a.SK_ID_CURR.duplicated().sum())
print('Duplicate previous loan IDs:', prev.SK_ID_PREV.duplicated().sum())
print('Missing target:', a.TARGET.isna().sum())
print(a.TARGET.value_counts())
print('Payment difficulty rate:', round(a.TARGET.mean()*100, 2), '%')
print((a.isna().mean()*100).sort_values(ascending=False).head(15))
print('Previous loan missing values:')
print(prev.isna().sum())

# ## 3. Data cleaning and feature selection
# Keep variables that answer the assignment questions. Many housing fields contain similar information and have large gaps; keep two representative fields and use them only when available. Other unused columns are left in the original data.
# 
# * `DAYS_EMPLOYED = 365243` is an unrealistic placeholder; positive employment days are treated as missing, not as zero years.
# * Age and employment days are converted to years. Missing occupation is labeled Unknown.
# * The four XNA gender records are retained in the overall analysis, but excluded from the two-gender test.
# * Missing external scores and housing measures are not filled with zeros. Each comparison uses available observations.
# * Keep original amounts for the primary analysis. Cap income at the 99th percentile only for a sensitivity check; cap chart axes for readability. Large values are not automatically errors.

cols = ['SK_ID_CURR','TARGET','CODE_GENDER','DAYS_BIRTH',
        'DAYS_EMPLOYED','AMT_INCOME_TOTAL','AMT_CREDIT','AMT_ANNUITY',
        'NAME_EDUCATION_TYPE','NAME_HOUSING_TYPE','OCCUPATION_TYPE',
        'EXT_SOURCE_1','EXT_SOURCE_2','EXT_SOURCE_3',
        'APARTMENTS_AVG','LIVINGAREA_AVG','NAME_CONTRACT_TYPE']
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

# IQR flags possible outliers, not confirmed errors
for col in ['AMT_INCOME_TOTAL','AMT_CREDIT','AMT_ANNUITY']:
    q1, q3 = df[col].quantile([.25,.75])
    iqr = q3 - q1
    count = ((df[col] < q1-1.5*iqr) | (df[col] > q3+1.5*iqr)).sum()
    print(col, 'IQR flags:', count)
cap = df.AMT_INCOME_TOTAL.quantile(.99)
print('99th percentile income:', cap)
print('Maximum income:', df.AMT_INCOME_TOTAL.max())

# ## 4. Feature engineering and previous loan history
# Create income and age groups. Aggregate previous loans before joining, so one customer with many previous applications does not appear multiple times. No recorded history is different from a recorded history with no refusal.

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

# ## 5. Univariate analysis
# Study one variable at a time. The upper 1% of amounts is not displayed in the histograms so the main distribution is easier to see; the data is not deleted.

def save_chart(name):
    plt.tight_layout()
    plt.savefig(CHARTS / (name + '.png'), dpi=130, bbox_inches='tight')
    plt.show()

fig, axes = plt.subplots(2, 3, figsize=(13,7))
for ax, col in zip(axes.flat, ['AMT_INCOME_TOTAL','AMT_CREDIT',
        'AGE','AMT_ANNUITY','EMPLOYMENT_YEARS']):
    s = df[col].dropna()
    if col.startswith('AMT'):
        s = s[s <= s.quantile(.99)]
    ax.hist(s, bins=30, color='steelblue')
    ax.set_title(col.replace('_',' ').title())
    ax.set_ylabel('Applicants')
df.NAME_EDUCATION_TYPE.value_counts().plot.barh(ax=axes.flat[5])
axes.flat[5].set_title('Education')
save_chart('01_univariate')

# Income and credit are right-skewed. Most applicants have secondary education. Employment duration has a large missing group after fixing the placeholder, so it should not be treated as a complete measure of stability.

# ## 6. Bivariate analysis
# Compare credit, income, housing, occupation and external credit scores against the target. Default rate means the percentage of applicants in each group with TARGET = 1.

print(df.groupby('TARGET')[['AMT_CREDIT','AMT_INCOME_TOTAL',
       'AMT_ANNUITY','EXT_SOURCE_1','EXT_SOURCE_2','EXT_SOURCE_3']].mean().round(2))
print(df.groupby('TARGET').AMT_INCOME_TOTAL.median())

def rate_table(col):
    t = df.groupby(col, observed=True).TARGET.agg(['size','mean'])
    t['Default %'] = t.pop('mean') * 100
    return t.round(2)

for col in ['INCOME_GROUP','NAME_HOUSING_TYPE','OCCUPATION_TYPE',
            'NAME_EDUCATION_TYPE','HISTORY']:
    print('\n', col)
    print(rate_table(col))

fig, axes = plt.subplots(2, 2, figsize=(12,8))
for ax, col in zip(axes.flat, ['INCOME_GROUP','NAME_HOUSING_TYPE',
                               'OCCUPATION_TYPE','HISTORY']):
    rate_table(col)['Default %'].sort_values().plot.barh(ax=ax, color='steelblue')
    ax.set_title(col.replace('_',' ').title())
    ax.set_xlabel('Default rate (%)')
save_chart('02_default_groups')

fig, axes = plt.subplots(1, 2, figsize=(11,4))
sns.boxplot(data=df, x='TARGET', y='AMT_CREDIT', showfliers=False, ax=axes[0])
axes[0].set_title('Credit amount by target')
df.groupby('TARGET')[['EXT_SOURCE_1','EXT_SOURCE_2','EXT_SOURCE_3']].mean().T.plot.bar(ax=axes[1])
axes[1].set_title('Mean external scores by target')
axes[1].set_ylabel('Mean score')
axes[1].tick_params(axis='x', rotation=0)
save_chart('03_credit_scores')

# Applicants with payment difficulties have lower average external scores and lower average credit amounts. Rented housing and some occupations have higher observed rates, but these are group-level patterns, not grounds to reject an individual.

# ## 7. Multivariate analysis
# Use grouped tables to compare more than two variables. Grouping is easier to read than plotting hundreds of thousands of points.

df['CREDIT_GROUP'] = pd.qcut(df.AMT_CREDIT, 4, duplicates='drop')
table = pd.pivot_table(df, index='INCOME_GROUP', columns='CREDIT_GROUP',
                       values='TARGET', aggfunc='mean', observed=True)*100
print(table.round(2))
plt.figure(figsize=(10,4))
sns.heatmap(table, annot=True, fmt='.1f', cmap='Blues')
plt.title('Default rate (%) by income and credit')
save_chart('04_income_credit')

top = df.OCCUPATION_TYPE.value_counts().head(6).index
sub = df[df.OCCUPATION_TYPE.isin(top)]
table = pd.pivot_table(sub, index='OCCUPATION_TYPE', columns='AGE_GROUP',
                       values='TARGET', aggfunc='mean', observed=True)*100
print(table.round(2))
print(pd.crosstab(sub.OCCUPATION_TYPE, sub.AGE_GROUP))
plt.figure(figsize=(8,4))
sns.heatmap(table, annot=True, fmt='.1f', cmap='Blues')
plt.title('Default rate (%) by age and occupation')
save_chart('05_age_occupation')

housing = df.groupby('NAME_HOUSING_TYPE')[['EXT_SOURCE_1','EXT_SOURCE_2',
                                           'EXT_SOURCE_3']].mean()
print(housing.round(3))
print(df[['APARTMENTS_AVG','LIVINGAREA_AVG','EXT_SOURCE_1',
          'EXT_SOURCE_2','EXT_SOURCE_3']].corr().round(3))
housing.plot.barh(figsize=(9,5))
plt.xlabel('Mean external score')
plt.title('External scores by housing type')
save_chart('06_housing_scores')

# **Findings:** In the highest credit band, default rates fall from 7.10% in the lowest income band to 5.37% in the highest income band. This pattern is not a causal effect. In the six common occupation groups, the 18–30 age band has the highest observed rate within each occupation. Rented housing and living with parents have lower mean external scores than house/apartment applicants. The two housing-size measures are highly correlated (0.914), but their correlations with external scores are weak. These patterns may reflect other financial and social factors.

# ## 8. Correlation analysis
# Pearson correlation shows the direction and strength of a linear relationship. Missing observations are handled pairwise. IDs and raw day fields are excluded because they are not meaningful numerical risk measures.

num = ['TARGET','AGE','EMPLOYMENT_YEARS','AMT_INCOME_TOTAL',
       'AMT_CREDIT','AMT_ANNUITY','CREDIT_INCOME_RATIO',
       'EXT_SOURCE_1','EXT_SOURCE_2','EXT_SOURCE_3',
       'APARTMENTS_AVG','LIVINGAREA_AVG','PREV_COUNT','REFUSAL_COUNT']
corr = df[num].corr()
print(corr.TARGET.sort_values().round(3))
plt.figure(figsize=(11,8))
sns.heatmap(corr, cmap='coolwarm', center=0, annot=True, fmt='.2f')
plt.title('Correlation between selected numerical variables')
save_chart('07_correlation')

# External scores have the strongest absolute correlations with the target among the selected variables. Their negative values mean lower scores tend to occur with payment difficulties. Correlation does not establish causation.

# ## 9. Hypothesis testing
# Use a 5% significance level. The defender's approach puts the existing/no-difference position in H0. Reject H0 when p < 0.05; otherwise fail to reject H0. A p-value describes how unusual the observed result (or a more extreme one) would be under the null model, not the probability H0 is true.
# 
# All tests assume applicants are independent and the dataset is relevant to the population of interest. Unique IDs can be checked, but sampling design and independence cannot be fully verified from these files. Results are unadjusted associations, not proof of cause.

alpha = .05
def decision(p):
    print('p-value:', format(p, '.4g'))
    print('Reject H0' if p < alpha else 'Fail to reject H0')

# ### Q1. Do defaulters have significantly lower income?
# Parameter: population mean annual income in each target group.
# 
# H0: mean income of defaulters is greater than or equal to that of non-defaulters.  
# H1: mean income of defaulters is lower.
# 
# Test: one-sided Welch independent t-test. Income is numerical, groups are separate and unequal variances are allowed. Both samples are large, but income is strongly skewed and an extreme value may affect the mean; check standard deviations and repeat using capped income.

x = df.loc[df.TARGET.eq(1), 'AMT_INCOME_TOTAL'].dropna()
y = df.loc[df.TARGET.eq(0), 'AMT_INCOME_TOTAL'].dropna()
print('Sample sizes:', len(x), len(y))
print('Means:', x.mean(), y.mean())
print('Standard deviations:', x.std(), y.std())
t, p = stats.ttest_ind(x, y, equal_var=False, alternative='less')
print('t-statistic:', t)
decision(p)
print('Sensitivity check (income capped at 99th percentile):')
t, p = stats.ttest_ind(x.clip(upper=cap), y.clip(upper=cap),
                       equal_var=False, alternative='less')
print('t-statistic:', t)
decision(p)

# The original test fails to reject H0 (p = 0.2325). The capped-income result is significant, but tests a different, capped mean. The original income conclusion is sensitive to extreme values. Median income is lower for defaulters; income alone should not decide approval.

# ### Q2. Is the default rate different across genders?
# Parameter: population default proportion for each of the two recorded gender groups.
# 
# H0: the rates are equal.  
# H1: the rates are different.
# 
# Test: two-sided chi-square test of independence. Both variables are categorical. Check minimum expected count (at least 5); exclude XNA records only for this question.

g = df[df.CODE_GENDER.isin(['F','M'])]
tab = pd.crosstab(g.CODE_GENDER, g.TARGET)
chi, p, dof, expected = stats.chi2_contingency(tab, correction=False)
print(tab)
print('Minimum expected count:', expected.min())
print('Chi-square:', chi, 'df:', dof)
decision(p)
print(g.groupby('CODE_GENDER').TARGET.mean()*100)

# Reject H0. The observed rates differ (about 7.00% and 10.14%). This is a descriptive fairness-audit finding, not a reason to use gender as an approval or pricing rule.

# ### Q3. Are education level and default associated?
# Parameter: default proportions across education categories.
# 
# H0: education and default are independent.  
# H1: education and default are associated.
# 
# Test: chi-square test of independence because both variables are categorical. Verify the expected counts.

tab = pd.crosstab(df.NAME_EDUCATION_TYPE, df.TARGET)
chi, p, dof, expected = stats.chi2_contingency(tab)
print(tab)
print('Minimum expected count:', expected.min())
print('Chi-square:', chi, 'df:', dof)
decision(p)
print(rate_table('NAME_EDUCATION_TYPE'))

# Reject H0. Education and default are associated in this sample. The academic-degree category is very small, and the result does not justify treating education as a standalone lending rule.

# ### Q4. Do previous loan rejections predict higher current default probability?
# Parameter: default proportion among applicants with prior refusal and those with recorded history but no refusal.
# 
# H0: the prior-refusal group's rate is less than or equal to the no-refusal group's rate.  
# H1: the prior-refusal group's rate is higher.
# 
# Test: one-sided two-proportion Z-test. Compare independent applicant groups, not individual past loans. Check at least 10 successes and failures in each group. Exclude customers without a recorded previous application from this comparison.

r = df[df.HISTORY.eq('Prior refusal')].TARGET
n = df[df.HISTORY.eq('No prior refusal')].TARGET
print('Defaults and non-defaults:', r.sum(), len(r)-r.sum(),
      n.sum(), len(n)-n.sum())
z, p = proportions_ztest([r.sum(), n.sum()], [len(r),len(n)],
                         alternative='larger')
print('Z-statistic:', z)
decision(p)
print('Rates (%):', r.mean()*100, n.mean()*100)

# Reject H0. The prior-refusal group has a higher observed rate (10.32% compared with 7.07%). Refusal history can trigger a review of current affordability, but this test alone does not demonstrate out-of-sample predictive performance.

# ### Q5. Is the company's default rate higher than the industry benchmark?
# Parameter: the company's population default proportion.
# 
# H0: the default rate is less than or equal to the benchmark.  
# H1: the default rate is higher.
# 
# Test: one-sided one-proportion Z-test using null variance. The assignment provides no industry benchmark, geography, time period or comparable default definition. Use 8% as an illustrative classroom assumption only, not a verified industry figure. Replace it with an approved comparable benchmark before making an industry claim.

benchmark = .08
count = df.TARGET.sum()
total = len(df)
print('Expected counts under H0:', total*benchmark, total*(1-benchmark))
z, p = proportions_ztest(count, total, value=benchmark,
                         alternative='larger', prop_var=benchmark)
print('Observed rate (%):', count/total*100)
print('Z-statistic:', z)
decision(p)

# At the assumed 8% benchmark, fail to reject H0 (p = 0.0681). The sample rate is slightly above 8%, but not significantly higher at the 5% level. No conclusion about the actual industry can be made without a verified benchmark.

# ### Q6. Additional test: Do average external scores differ across loan history groups?
# H0: all three population mean EXT_SOURCE_2 scores are equal.  
# H1: at least one differs.
# 
# Use a one-way ANOVA (F-test) as an additional classroom example. Scores are numeric and observations are grouped by applicant history. Check sample size and variance with Levene's test; if unequal, treat the classical ANOVA cautiously and use Kruskal-Wallis as a distribution-based sensitivity check.

groups = [g.EXT_SOURCE_2.dropna() for _, g in df.groupby('HISTORY')]
print('Group sizes:', [len(g) for g in groups])
print('Group variances:', [round(g.var(),4) for g in groups])
print('Levene p-value:', stats.levene(*groups).pvalue)
f, p = stats.f_oneway(*groups)
print('F-statistic:', f)
decision(p)
h_stat, p = stats.kruskal(*groups)
print('Kruskal-Wallis statistic:', h_stat)
decision(p)
print(df.groupby('HISTORY').EXT_SOURCE_2.mean())

# **Conclusion:** Levene's test is significant, so the equal-variance assumption is not supported. Classical ANOVA reports F = 308.45 (p < 0.001), but should be interpreted cautiously. The Kruskal-Wallis check also finds evidence of distribution differences (p < 0.001). This supports a difference in score distributions, not necessarily a specific pairwise mean difference.

# ## 10. Business recommendations and conclusion
# 
# 1. Review low external credit scores alongside verified repayment capacity. Do not automatically reject customers with missing scores.
# 2. Check prior refusal reasons, recent credit applications and affordability. Offer a manual review when information is incomplete.
# 3. Verify income and existing monthly obligations before deciding loan size, tenure or pricing. The credit-to-income ratio is a screening indicator, not a monthly debt-service ratio.
# 4. Use employment documentation when relevant, with alternatives for self-employed or irregular-income customers. A placeholder is not unemployment.
# 5. Do not use gender as a lending rule. Audit outcomes across demographic groups, and check whether housing or education acts as an unfair proxy.
# 6. Validate any policy on future data, monitor payment difficulties and approval rates, and measure false rejections before rollout.
# 
# The main signals in this sample are external credit scores and previous refusal history. The raw income test is inconclusive and the benchmark is only illustrative. This is an exploratory analysis, not a validated credit scoring model.