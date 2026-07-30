import pandas as pd
import statsmodels.api as sm

tabell = pd.read_csv("data_med_signal.csv", index_col=0, parse_dates=True)
tabell["oslo_avkastning_neste_dag"] = tabell["oslo_avkastning"].shift(-1)
tabell = tabell.dropna()

midtpunkt = tabell.index[len(tabell) // 2]
periode_1 = tabell[tabell.index < midtpunkt]
periode_2 = tabell[tabell.index >= midtpunkt]

def test_frakoblet(navn, data):
    frakoblet = data[data["regime"] == "frakoblet"]
    x = sm.add_constant(frakoblet["avvikssignal"])
    y = frakoblet["oslo_avkastning_neste_dag"]
    modell = sm.OLS(y, x).fit()

    print(f"=== {navn} ===")
    print(f"Koeffisient:  {modell.params['avvikssignal']:.6f}")
    print(f"t-verdi:      {modell.tvalues['avvikssignal']:.2f}")
    print(f"p-verdi:      {modell.pvalues['avvikssignal']:.4f}")
    print(f"Antall dager: {len(frakoblet)}")
    print(f"Periode:      {data.index.min().date()} til {data.index.max().date()}")
    print("")

test_frakoblet("PERIODE 1 (tidlig halvdel)", periode_1)
test_frakoblet("PERIODE 2 (sen halvdel)", periode_2)
