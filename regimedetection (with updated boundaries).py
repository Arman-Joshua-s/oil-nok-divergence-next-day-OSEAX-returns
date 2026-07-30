import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
 
tabell = pd.read_csv("data_cleansed.csv", index_col=0, parse_dates=True)

window = 60
 
tabell["rullerende_korrelasjon"] = tabell["oslo_avkastning"].rolling(window).corr(tabell["olje_avkastning"])
 
tabell = tabell.dropna()

plt.figure(figsize=(12, 5))
plt.plot(tabell.index, tabell["rullerende_korrelasjon"])
plt.axhline(0, color="grey", linestyle="--")
plt.title("60-dagers rullerende korrelasjon: Oslo Børs vs. Brent-olje")
plt.ylabel("Korrelasjon")
plt.show()

ovre = tabell["rullerende_korrelasjon"].quantile(0.70)
nedre = tabell["rullerende_korrelasjon"].quantile(0.30)

tabell["regime"] = "midt"
tabell.loc[tabell["rullerende_korrelasjon"] >= ovre, "regime"] = "petro"
tabell.loc[tabell["rullerende_korrelasjon"] <= nedre, "regime"] = "frakoblet"

print(tabell["regime"].value_counts())
tabell.to_csv("data_med_regime.csv")