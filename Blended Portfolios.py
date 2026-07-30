import pandas as pd, numpy as np

oslo = pd.read_csv("oslo_børs_rawdata.csv", index_col=0, parse_dates=True)
olje = pd.read_csv("olje_rawdata.csv", index_col=0, parse_dates=True)
valuta = pd.read_csv("valuta_rawdata.csv", index_col=0, parse_dates=True)
px = pd.DataFrame({"oslo": oslo["Close"], "oil": olje["Close"], "fx": valuta["Close"]}).dropna()

# FX repair
lr = np.log(px["fx"]).diff()
bad = ((lr < -0.06) & (lr.shift(-1) > 0.06)) | ((lr > 0.06) & (lr.shift(-1) < -0.06))
px.loc[bad, "fx"] = np.nan
px["fx"] = px["fx"].interpolate(method="time")
rets = px.pct_change().dropna()

W = 60
z = lambda s: (s - s.rolling(W).mean()) / s.rolling(W).std()
d = pd.DataFrame(index=rets.index)
d["r"] = rets["oslo"]
d["D"] = z(rets["oil"]) - z(rets["fx"])
d["rho"] = rets["oslo"].rolling(W).corr(rets["oil"])
d = d.dropna()

thr = d["rho"].expanding(min_periods=W).median()
d["dec"] = d["rho"] < thr
d["pos"] = np.where(d["dec"], np.sign(d["D"]), 0.0)
d["profit"] = d["pos"].shift(1) * d["r"]
d = d.dropna()

TD = 252
def stats(x):
    tot = (1 + x).prod() - 1
    yrs = len(x) / TD
    ann = (1 + tot) ** (1 / yrs) - 1
    vol = x.std() * np.sqrt(TD)
    return ann * 100, vol * 100, ann / vol

print("Table 11 — blended portfolios, rebalanced daily")
for w in [1.0, 0.7, 0.5, 0.3, 0.0]:
    b = w * d["r"] + (1 - w) * d["profit"]
    a, v, sh = stats(b)
    print(f"{int(w*100):3d}% market / {int((1-w)*100):3d}% strategy: "
          f"ann {a:6.2f}%  vol {v:6.2f}%  Sharpe {sh:.3f}")