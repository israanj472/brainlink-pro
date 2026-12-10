import sys, time, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from webapp.app import app

client = app.test_client()
pages = ["/", "/surveillance", "/live", "/bandes", "/attention", "/meditation", "/modeles", "/resultats", "/apropos"]
for p in pages:
    t0 = time.time()
    r = client.get(p)
    print(f"PAGE {p:<14} {r.status_code} {len(r.data):>8} bytes {time.time()-t0:.2f}s")
    if r.status_code != 200:
        print(r.data[:1200].decode("utf-8", "ignore"))

apis = [
    "/api/overview",
    "/api/global-stats",
    "/api/signal?participant=P01&classe=Repos_calme&essai=1",
    "/api/spectrogram?participant=P01&classe=Repos_calme&essai=1",
    "/api/bands?participant=P01&classe=Repos_calme",
    "/api/bands-timeline?participant=P01&classe=Repos_calme&essai=1",
    "/api/indicators?participant=P01&classe=Repos_calme",
    "/api/indicators?participant=P01&classe=Concentration",
    "/api/models",
    "/api/results",
    "/api/predict-participant?participant=P01&classe=Concentration&model=best_model",
    "/api/live/state?model=best_model",
]
for p in apis:
    t0 = time.time()
    try:
        r = client.get(p)
        ok = r.status_code == 200
        body = r.get_json(silent=True)
        tag = ""
        if isinstance(body, dict):
            tag = "ok=" + str(body.get("ok")) if "ok" in body else ",".join(list(body)[:4])
        print(f"API  {p[:70]:<70} {r.status_code} {time.time()-t0:.2f}s {tag}")
        if not ok:
            print(r.data[:800].decode("utf-8", "ignore"))
    except Exception:
        print("API FAIL", p)
        traceback.print_exc()
