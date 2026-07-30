import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ticker_oslo_børs = "^OSEAX"
ticker_olje = "BZ=F"
ticker_valuta = "NOK=X"

start_dato = "2016-01-01"
slutt_dato = "2026-01-01"

data_oslo = yf.download(ticker_oslo_børs, start = start_dato, end = slutt_dato, progress = False)
data_olje = yf.download(ticker_olje, start = start_dato, end = slutt_dato, progress = False)
data_valuta = yf.download(ticker_valuta, start=start_dato, end = slutt_dato, progress = False)

data_oslo.columns = data_oslo.columns.droplevel(1)
data_olje.columns = data_olje.columns.droplevel(1)
data_valuta.columns = data_valuta.columns.droplevel(1)

print("Oslo Børs:" , data_oslo.shape)
print("Olje:" , data_olje.shape)
print("Valute:" , data_valuta.shape)

data_oslo.to_csv("oslo_børs_rawdata.csv")
data_olje.to_csv("olje_rawdata.csv")
data_valuta.to_csv("valuta_rawdata.csv")

