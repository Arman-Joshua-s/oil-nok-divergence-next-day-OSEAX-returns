import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

tabell = pd.read_csv("data_med_signal.csv", index_col=0, parse_dates=True)
tabell["oslo_avkastning_neste_dag"] = tabell["oslo_avkastning"].shift(-1)
tabell = tabell.dropna()

petro = tabell[tabell["regime"] == "petro"]
frakoblet = tabell[tabell["regime"] == "frakoblet"]

def vis_resultat(navn, data):
    x = sm.add_constant(data["avvikssignal"])
    y = data["oslo_avkastning_neste_dag"]
    modell = sm.OLS(y, x).fit()

    koef = modell.params["avvikssignal"]
    t_verdi = modell.tvalues["avvikssignal"]
    p_verdi = modell.pvalues["avvikssignal"]
    r2 = modell.rsquared

    print(f"=== {navn} ===")
    print(f"Koeffisient:  {koef:.6f}")
    print(f"t-verdi:      {t_verdi:.2f}")
    print(f"p-verdi:      {p_verdi:.4f}")
    print(f"R-squared:    {r2:.4f}")
    print(f"Antall dager: {len(data)}")
    print("")

vis_resultat("PETRO-REGIME", petro)
vis_resultat("FRAKOBLET REGIME", frakoblet)