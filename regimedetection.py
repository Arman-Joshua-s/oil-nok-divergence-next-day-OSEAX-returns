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
plt.title("60-day rolling correlation: Oslo Børs vs. Brent-olje")
plt.ylabel("Korrelasjon")
plt.show()


median = tabell["rullerende_korrelasjon"].median()
 
tabell["regime"] = np.where(
    tabell["rullerende_korrelasjon"] >= median,
    "petro",
    "frakoblet"
)
 
print(tabell["regime"].value_counts())
tabell.to_csv("data_med_regime.csv")