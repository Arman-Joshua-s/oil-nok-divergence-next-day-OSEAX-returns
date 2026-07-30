import numpy as np
import pandas as pd
import yfinance as yf
 
WINDOW = 60      
CAP    = 2.0     

tickers = {"oslo": "^OSEAX", "oil": "BZ=F", "fx": "NOK=X"}
 
px = pd.concat({name: yf.download(tk, start="2016-01-01", end="2026-01-01",
                                  progress=False)["Close"]
                for name, tk in tickers.items()}, axis=1, sort=False)
px.columns = list(tickers.keys())
px = px.dropna()
 
lr = np.log(px["fx"]).diff()
bad = (((lr < -0.06) & (lr.shift(-1) > 0.06)) |
       ((lr > 0.06) & (lr.shift(-1) < -0.06)))
px.loc[bad, "fx"] = np.nan
px["fx"] = px["fx"].interpolate(method="time")
 
rets = px.pct_change().dropna()
 
print("Repaired FX prints:", [str(x.date()) for x in px.index[bad]])
print("Days of data:", len(rets))

def zscore(x):
    return (x - x.rolling(WINDOW).mean()) / x.rolling(WINDOW).std()
 
d = pd.DataFrame(index=rets.index)
d["r"] = rets["oslo"]
d["D"] = zscore(rets["oil"]) - zscore(rets["fx"])

d["rho"] = rets["oslo"].rolling(WINDOW).corr(rets["oil"])
d = d.dropna()
 
threshold = d["rho"].expanding(min_periods=WINDOW).median()
d["decoupled"] = d["rho"] < threshold
 
print("Decoupled days:", int(d["decoupled"].sum()),
      "| Petro days:", int((~d["decoupled"]).sum()))

typical = d["D"].abs().expanding(min_periods=WINDOW).median()
 
d["pos"] = np.where(d["decoupled"],
                    (d["D"] / typical).clip(-CAP, CAP),
                    0.0)
d["pos"] = d["pos"].fillna(0.0)
 
held = d.loc[d["pos"] != 0, "pos"]
print("Long:", int((d["pos"] > 0).sum()),
      "| Short:", int((d["pos"] < 0).sum()),
      "| Flat:", int((d["pos"] == 0).sum()))
print(f"Average bet size when trading: {held.abs().mean():.2f}"
      f" | at the cap: {(held.abs() >= CAP - 1e-9).mean()*100:.1f}% of trades")

d["profit"] = d["pos"].shift(1) * d["r"]
d = d.dropna()
 

def summarise(x):
    total = (1 + x).prod() - 1
    years = len(x) / 252
    annual = (1 + total) ** (1 / years) - 1
    vol = x.std() * np.sqrt(252)
    traded = x[x != 0]
    return {
        "Total %":  total * 100,
        "Annual %": annual * 100,
        "Vol %":    vol * 100,
        "Sharpe":   annual / vol if vol else np.nan,
        "Win %":    (traded > 0).mean() * 100 if len(traded) else np.nan,
    }
 
print("\n--- YEAR BY YEAR (%) ---")
year = pd.DataFrame({
    "Strategy": d["profit"].resample("YE").apply(lambda x: ((1 + x).prod() - 1) * 100),
    "Market":   d["r"].resample("YE").apply(lambda x: ((1 + x).prod() - 1) * 100),
    "Trades":   (d["pos"] != 0).resample("YE").sum(),
})
year.index = year.index.year
print(year.round(1).to_string())
 
print("\n--- OVERALL ---")
print(pd.DataFrame({"Strategy": summarise(d["profit"]),
                    "Market":   summarise(d["r"])}).round(2).to_string())
 
print("\n--- WITHOUT THE BEST YEAR ---")
best = year["Strategy"].idxmax()
rest = d[d.index.year != best]
print(f"Best year was {best}.")
print(pd.DataFrame({"Strategy": summarise(rest["profit"]),
                    "Market":   summarise(rest["r"])}).round(2).to_string())

def risk(x, market):
    x = x.dropna()
    curve = (1 + x).cumprod()
    down = x[x < 0]
    m = market.reindex(x.index).dropna()
    xm = x.reindex(m.index)
    ann = x.mean() * 252
    return {
        "Vol %":            x.std() * np.sqrt(252) * 100,
        "Downside vol %":   down.std() * np.sqrt(252) * 100,
        "Sortino":          ann / (down.std() * np.sqrt(252)),
        "Max drawdown %":   (curve / curve.cummax() - 1).min() * 100,
        "Worst day %":      x.min() * 100,
        "VaR 95 %":         np.percentile(x, 5) * 100,
        "Beta to market":   np.cov(xm, m)[0, 1] / np.var(m),
        "Corr to market":   xm.corr(m),
        "Time in market %": (x != 0).mean() * 100,
    }
 
print("\n--- RISK ---")
print(pd.DataFrame({"Strategy": risk(d["profit"], d["r"]),
                    "Market":   risk(d["r"], d["r"])}).round(2).to_string())

print("\n--- WHY EACH YEAR ---")
diag = pd.DataFrame({
    "Trades":    (d["pos"] != 0).resample("YE").sum(),
    "Win %":     d["profit"].resample("YE").apply(lambda x: (x[x != 0] > 0).mean() * 100),
    "AvgWin %":  d["profit"].resample("YE").apply(lambda x: x[x > 0].mean() * 100),
    "AvgLoss %": d["profit"].resample("YE").apply(lambda x: x[x < 0].mean() * 100),
    "AvgBet":    d["pos"].abs().replace(0, np.nan).resample("YE").mean(),
    "MktVol %":  d["r"].resample("YE").std() * np.sqrt(252) * 100,
})
diag.index = diag.index.year
print(diag.round(2).to_string())


trades = d[d["pos"] != 0].copy()
trades["win"] = (trades["profit"] > 0).astype(float)
trades["depth"] = threshold.reindex(trades.index) - trades["rho"]   # how decoupled
trades["mag"] = trades["D"].abs()

for var in ["depth", "mag"]:
    q = pd.qcut(trades[var], 5, labels=[1,2,3,4,5])
    out = trades.groupby(q, observed=True).agg(
        n=("win","size"), win_pct=("win", lambda x: x.mean()*100),
        avg_ret=("profit", lambda x: x.mean()*100))
    out["se"] = (0.25 / out["n"]) ** 0.5 * 100
    print(f"\n--- by {var} (1 = lowest, 5 = highest) ---")
    print(out.round(2).to_string())
    
depth = threshold.reindex(d.index) - d["rho"]
mask = d["pos"] != 0
qcuts = pd.qcut(depth[mask], 5, labels=[1, 2, 3, 4, 5]).reindex(d.index)

for keep in [[5], [4, 5], [3, 4, 5], [1, 2, 3, 4, 5]]:
    ok = qcuts.isin(keep)
    prof = (d["pos"].where(ok, 0.0)).shift(1) * d["r"]
    prof = prof.dropna()
    tot = (1 + prof).prod() - 1
    ann = (1 + tot) ** (252 / len(prof)) - 1
    vol = prof.std() * np.sqrt(252)
    print(f"quintiles {str(keep):15s} trades {(prof != 0).sum():4d} | "
          f"total {tot*100:7.1f}% | ann {ann*100:5.2f}% | "
          f"vol {vol*100:5.2f}% | Sharpe {ann/vol:5.2f}")
    
    
    
print("\n--- WHY EACH YEAR ---")
diag = pd.DataFrame({
    "Trades":    (d["pos"] != 0).resample("YE").sum(),
    "Win %":     d["profit"].resample("YE").apply(lambda x: (x[x != 0] > 0).mean() * 100),
    "AvgWin %":  d["profit"].resample("YE").apply(lambda x: x[x > 0].mean() * 100),
    "AvgLoss %": d["profit"].resample("YE").apply(lambda x: x[x < 0].mean() * 100),
    "MktVol %":  d["r"].resample("YE").std() * np.sqrt(252) * 100,
})
diag.index = diag.index.year
print(diag.round(2).to_string())

print("\n--- SIGNAL SIZE ---")
print("median |D|:", round(d["D"].abs().median(), 3))
print("std of D:  ", round(d["D"].std(), 3))



    
START = 1_000_000

bal_s = START * (1 + d["profit"]).cumprod()
bal_m = START * (1 + d["r"]).cumprod()

print("\n--- BALANCE AT EACH YEAR END (start: 1,000,000 NOK) ---")
tbl = pd.DataFrame({"Strategy": bal_s.resample("YE").last(),
                    "Market":   bal_m.resample("YE").last()})
tbl.index = tbl.index.year
print(tbl.round(0).astype(int).to_string())

def money(bal):
    dd = bal - bal.cummax()
    return {
        "Final NOK":          bal.iloc[-1],
        "Profit NOK":         bal.iloc[-1] - START,
        "Worst drawdown NOK": dd.min(),
        "Best day NOK":       bal.diff().max(),
        "Worst day NOK":      bal.diff().min(),
    }

print("\n--- IN KRONER ---")
print(pd.DataFrame({"Strategy": money(bal_s),
                    "Market":   money(bal_m)}).round(0).astype(int).to_string())