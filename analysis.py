# %%
import duckdb
import pandas as pd
from scipy import stats

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 50)

# %%

df = duckdb.sql("""
    select
        o.order_id,
        o.order_purchase_timestamp,
        date_diff('day', o.order_estimated_delivery_date,
                         o.order_delivered_customer_date) as delay_days,
        r.review_score
    from 'data/olist_orders_dataset.csv' o
    join 'data/olist_order_reviews_dataset.csv' r using (order_id)
    where o.order_status = 'delivered'
      and o.order_delivered_customer_date is not null
    qualify row_number() over (
        partition by o.order_id order by r.review_creation_date desc) = 1
""").df()

df["late"] = (df.delay_days > 0).astype(int)

# %%
summary = df.groupby("late").review_score.agg(["mean", "std", "count"])
print(summary, "\n")

naive_ate = summary.loc[1, "mean"] - summary.loc[0, "mean"]
t, p = stats.ttest_ind(
    df.query("late == 1").review_score,
    df.query("late == 0").review_score,
    equal_var=False,
)

print(f"naive ATE : {naive_ate:+.3f} 점")
print(f"지연 비율  : {df.late.mean():.1%}")
print(f"t = {t:.1f}, p = {p:.2e}")


# %%
df = duckdb.sql("""
    with items as (
        select oi.order_id,
               count(*) as n_items,
               count(distinct oi.seller_id) as n_sellers,
               sum(oi.price) as total_price,
               sum(oi.freight_value) as total_freight,
               max(p.product_weight_g) as max_weight_g,
               any_value(p.product_category_name) as category,
               any_value(s.seller_state) as seller_state
        from 'data/olist_order_items_dataset.csv' oi
        left join 'data/olist_products_dataset.csv' p using (product_id)
        left join 'data/olist_sellers_dataset.csv' s using (seller_id)
        group by 1
    )
    select o.order_id,
           date_diff('day', o.order_estimated_delivery_date,
                            o.order_delivered_customer_date) as delay_days,
           date_diff('day', o.order_purchase_timestamp,
                            o.order_estimated_delivery_date) as promised_days,
           date_trunc('month', o.order_purchase_timestamp) as order_month,
           c.customer_state,
           i.*, r.review_score
    from 'data/olist_orders_dataset.csv' o
    join 'data/olist_customers_dataset.csv' c using (customer_id)
    join items i using (order_id)
    join 'data/olist_order_reviews_dataset.csv' r using (order_id)
    where o.order_status = 'delivered'
      and o.order_delivered_customer_date is not null
    qualify row_number() over (
        partition by o.order_id order by r.review_creation_date desc) = 1
""").df()

df["late"] = (df.delay_days > 0).astype(int)
print(df.shape)
print(df.isna().mean().sort_values(ascending=False).head())


# %%
import numpy as np
import statsmodels.formula.api as smf

print(df.columns.tolist())

d = df.copy()
d["category"] = d.category.fillna("unknown")
d["max_weight_g"] = d.max_weight_g.fillna(d.max_weight_g.median())

d["same_state"] = (d.customer_state == d.seller_state).astype(int)
d["log_price"] = np.log1p(d.total_price)
d["log_freight"] = np.log1p(d.total_freight)
d["log_weight"] = np.log1p(d.max_weight_g)
d["month"] = d.order_month.dt.to_period("M").astype(str)

top = d.category.value_counts().head(20).index
d["cat"] = np.where(d.category.isin(top), d.category, "other")

# %%
m = smf.ols(
    "review_score ~ late + promised_days + same_state + n_items + n_sellers"
    " + log_price + log_freight + log_weight"
    " + C(customer_state) + C(seller_state) + C(cat) + C(month)",
    data=d,
).fit(cov_type="HC1")

ate = m.params["late"]
se = m.bse["late"]
print(f"naive    : -2.020")
print(f"adjusted : {ate:+.3f}  (SE {se:.3f})")
print(f"축소분   : {abs(-2.020) - abs(ate):.3f} 점")

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

print(f"결과 모형 R² : {m.rsquared:.3f}")

num = [
    "promised_days",
    "same_state",
    "n_items",
    "n_sellers",
    "log_price",
    "log_freight",
    "log_weight",
]
cat = ["customer_state", "seller_state", "cat", "month"]

pre = ColumnTransformer(
    [
        ("n", StandardScaler(), num),
        ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=50), cat),
    ]
)
ps_model = make_pipeline(pre, LogisticRegression(max_iter=1000))

ps = cross_val_predict(ps_model, d[num + cat], d.late, cv=5, method="predict_proba")[
    :, 1
]
d["ps"] = ps

print(f"성향점수 AUC : {roc_auc_score(d.late, ps):.3f}")
print(f"성향점수 범위: {ps.min():.3f} ~ {ps.max():.3f}")


# %%
m_cov = smf.ols(
    "review_score ~ promised_days + same_state + n_items + n_sellers"
    " + log_price + log_freight + log_weight"
    " + C(customer_state) + C(seller_state) + C(cat) + C(month)",
    data=d,
).fit()

print(f"late 포함 R² : {m.rsquared:.3f}")
print(f"late 제외 R² : {m_cov.rsquared:.3f}")
# %%

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(d.loc[d.late == 0, "ps"], bins=50, alpha=0.6, density=True, label="정시")
ax.hist(d.loc[d.late == 1, "ps"], bins=50, alpha=0.6, density=True, label="지연")
ax.set_xlabel("propensity score")
ax.legend()
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False  # 마이너스 기호 깨짐 방지
plt.tight_layout()
plt.show()
plt.savefig("figures/overlap.png", dpi=150)
print((d.ps < 0.01).sum(), "건이 ps < 0.01")


# %%
t, y, ps = d.late.values, d.review_score.values, d.ps.values
keep = (ps > 0.01) & (ps < 0.99)

w = np.where(t == 1, 1 / ps, 1 / (1 - ps))

m1 = np.average(y[keep & (t == 1)], weights=w[keep & (t == 1)])
m0 = np.average(y[keep & (t == 0)], weights=w[keep & (t == 0)])

print(f"트리밍 후 : {keep.sum():,} / {len(d):,}")
print(f"IPW ATE   : {m1 - m0:+.3f}")
print(f"최대 가중치: {w[keep].max():.1f}")

# %%
for lo_ in [0.01, 0.05, 0.10]:
    k = (ps > lo_) & (ps < 1 - lo_)
    a = np.average(y[k & (t == 1)], weights=w[k & (t == 1)]) - np.average(
        y[k & (t == 0)], weights=w[k & (t == 0)]
    )
    print(f"trim {lo_:.2f} → ATE {a:+.3f}   n={k.sum():,}   max_w={w[k].max():.0f}")


# %%
def smd(x, tt, ww=None):
    ww = np.ones_like(x, dtype=float) if ww is None else ww
    m1 = np.average(x[tt == 1], weights=ww[tt == 1])
    m0 = np.average(x[tt == 0], weights=ww[tt == 0])
    v1 = np.average((x[tt == 1] - m1) ** 2, weights=ww[tt == 1])
    v0 = np.average((x[tt == 0] - m0) ** 2, weights=ww[tt == 0])
    return (m1 - m0) / np.sqrt((v1 + v0) / 2)


k = (ps > 0.01) & (ps < 0.99)
bal = pd.DataFrame(
    [
        (
            c,
            smd(d[c].values.astype(float)[k], t[k]),
            smd(d[c].values.astype(float)[k], t[k], w[k]),
        )
        for c in num
    ],
    columns=["변수", "조정 전", "조정 후"],
)
print(bal.round(3).to_string(index=False))

# %%
from econml.dml import LinearDML
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
)

W = pre.fit_transform(d[num + cat])
W = W.toarray() if hasattr(W, "toarray") else W
print("설계행렬:", W.shape)

dml = LinearDML(
    model_y=HistGradientBoostingRegressor(max_iter=100, random_state=0),
    model_t=HistGradientBoostingClassifier(max_iter=100, random_state=0),
    discrete_treatment=True,
    cv=5,
    random_state=0,
)
dml.fit(y, t, X=None, W=W)
print(dml.ate_inference())

# %%
d2 = d.copy()
d2["bucket"] = pd.cut(
    d2.delay_days,
    bins=[-9999, 0, 1, 3, 7, 14, 30, 9999],
    labels=["정시", "1일", "2-3일", "4-7일", "8-14일", "15-30일", "30일+"],
)

m_dose = smf.ols(
    "review_score ~ C(bucket, Treatment('정시')) + promised_days + same_state"
    " + n_items + n_sellers + log_price + log_freight + log_weight"
    " + C(customer_state) + C(seller_state) + C(cat) + C(month)",
    data=d2,
).fit(cov_type="HC1")

coef = m_dose.params.filter(like="bucket")
se = m_dose.bse.filter(like="bucket")
res = pd.DataFrame(
    {
        "효과": coef.values,
        "95% 하한": (coef - 1.96 * se).values,
        "95% 상한": (coef + 1.96 * se).values,
        "n": d2.bucket.value_counts()
        .reindex(["1일", "2-3일", "4-7일", "8-14일", "15-30일", "30일+"])
        .values,
    },
    index=["1일", "2-3일", "4-7일", "8-14일", "15-30일", "30일+"],
)
print(res.round(3))

# %%
print(
    duckdb.sql("""
    select order_status, count(*) as n
    from 'data/olist_orders_dataset.csv'
    group by 1 order by 2 desc
""").df()
)

print(
    duckdb.sql("""
    select order_status,
           avg(date_diff('day', order_estimated_delivery_date,
                                coalesce(order_delivered_customer_date,
                                         date '2018-10-17'))) as avg_overdue,
           count(*) as n
    from 'data/olist_orders_dataset.csv'
    where order_status in ('canceled', 'unavailable', 'shipped')
    group by 1
""").df()
)

# %%
print(
    duckdb.sql("""
    select o.order_status, count(*) as n, avg(r.review_score) as avg_score
    from 'data/olist_orders_dataset.csv' o
    join 'data/olist_order_reviews_dataset.csv' r using (order_id)
    where o.order_status <> 'delivered'
    group by 1 order by 2 desc
""").df()
)

# %%
missing = duckdb.sql("""
    select r.review_score
    from 'data/olist_orders_dataset.csv' o
    join 'data/olist_order_reviews_dataset.csv' r using (order_id)
    where o.order_status <> 'delivered'
    qualify row_number() over (
        partition by o.order_id order by r.review_creation_date desc) = 1
""").df()

y1 = np.r_[d.loc[d.late == 1, "review_score"].values, missing.review_score.values]
y0 = d.loc[d.late == 0, "review_score"].values

print(
    f"관측 naive ATE      : {d.loc[d.late == 1, 'review_score'].mean() - y0.mean():+.3f}"
)
print(f"경계 (미배송=지연 처리) : {y1.mean() - y0.mean():+.3f}")
print(f"추가된 표본          : {len(missing):,}건")


# %%
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False  # 마이너스 기호 깨짐 방지

fig, ax = plt.subplots(figsize=(7, 4))
ax.errorbar(
    range(len(res)),
    res["효과"],
    yerr=[res["효과"] - res["95% 하한"], res["95% 상한"] - res["효과"]],
    fmt="o-",
    capsize=4,
)
ax.axhline(0, color="gray", lw=0.8)
ax.set_xticks(range(len(res)))
ax.set_xticklabels(res.index)
ax.set_ylabel("Change in review score")
ax.set_xlabel("Delay bucket")
ax.set_xticklabels(["1d", "2-3d", "4-7d", "8-14d", "15-30d", "30d+"])
plt.tight_layout()
plt.savefig("figures/dose_response.png", dpi=150)
