"""REST API kullanım örneği.

Uygulama çalışırken (python run.py) başka bir terminalde:
    python -m scripts.api_ornek --key <Ayarlar sayfasındaki API anahtarı>

Test setinden 20 akış gönderir ve sistemin kararlarını yazdırır.
"""
import argparse
import json
import urllib.request

from ids.config import load_config
from ids.data import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--key", required=True)
ap.add_argument("--url", default="http://127.0.0.1:5000")
ap.add_argument("--n", type=int, default=20)
a = ap.parse_args()

bundle = load_dataset(load_config())
X = bundle.X_test.sample(a.n, random_state=1)
flows = json.loads(X.to_json(orient="records"))
req = urllib.request.Request(a.url + "/api/v1/tahmin", method="POST",
                             data=json.dumps({"akislar": flows}).encode(),
                             headers={"Content-Type": "application/json", "X-API-Key": a.key})
with urllib.request.urlopen(req) as r:
    out = json.loads(r.read())
print(f"Model: {out['model']}  |  {out['toplam']} akış, {out['saldiri']} saldırı")
for s in out["sonuclar"]:
    print(f"  #{s['sira']:>2}  {'SALDIRI' if s['saldiri'] else 'normal ':<7}  {s['kategori'] or '-':<15} "
          f"risk={s['risk']:.3f}  {s['yontem']}")
