import pandas as pd
import numpy as np
 
tabell = pd.read_csv("data_med_regime.csv", index_col=0, parse_dates=True)

def z_score(serie, vindu=60):
    gjennomsnitt = serie.rolling(vindu).mean()
    standard_deviation = serie.rolling(vindu).std()
    return (serie - gjennomsnitt) / standard_deviation
 
tabell["olje_z"] = z_score(tabell["olje_avkastning"])
tabell["valuta_z"] = z_score(tabell["valuta_avkastning"])
 
tabell = tabell.dropna()

tabell["avvikssignal"] = tabell["olje_z"] - tabell["valuta_z"]

import matplotlib.pyplot as plt
 
plt.figure(figsize=(10, 4))
plt.hist(tabell["avvikssignal"], bins=50)
plt.title("Fordeling av avvikssignalet")
plt.show()
 
print(tabell["avvikssignal"].describe())
tabell.to_csv("data_med_signal.csv")