import pandas as pd
import numpy as np

oslo = pd.read_csv("oslo_børs_rawdata.csv", index_col=0, parse_dates = True)
olje = pd.read_csv("olje_rawdata.csv", index_col=0, parse_dates = True)
valuta = pd.read_csv("valuta_rawdata.csv", index_col=0, parse_dates = True)

oslo_close = oslo["Close"]
olje_close = olje["Close"]
valuta_close = valuta["Close"]

tabell = pd.DataFrame({"oslo": oslo_close, 
                       "olje": olje_close, 
                       "valuta": valuta_close})

tabell = tabell.dropna()

print(tabell.head())
print("Antall rader etter rensing:", len(tabell))

tabell["oslo_avkastning"] = tabell["oslo"].pct_change()
tabell["olje_avkastning"] = tabell["olje"].pct_change()
tabell["valuta_avkastning"] = tabell["valuta"].pct_change()
 
tabell = tabell.dropna()

tabell.to_csv("data_cleansed.csv")       


