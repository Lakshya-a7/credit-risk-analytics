"""Download the two public datasets into data/raw/.

- UCI 'Default of Credit Card Clients' (Yeh & Lien, 2009), CC BY 4.0
- FRED REVOLNS: US revolving consumer credit outstanding, monthly, not seasonally adjusted
"""
import io
import ssl
import urllib.request
import zipfile

import certifi

from data import RAW

UCI = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=REVOLNS"


CTX = ssl.create_default_context(cafile=certifi.where())


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(UCI, context=CTX) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(RAW)
    with urllib.request.urlopen(FRED, context=CTX) as r:
        (RAW / "fred_REVOLNS.csv").write_bytes(r.read())
    print("downloaded to", RAW)


if __name__ == "__main__":
    main()
