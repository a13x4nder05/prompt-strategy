"""Small Hilma (Finnish procurement notices, avp-read API) client. Key from building_projects/.env (HILMA_KEY=...),
never printed. Endpoint per hansel-oy/hilma R client: POST/GET api.hankintailmoitukset.fi/avp/notices/docs/search
(Azure Cognitive Search syntax), header Ocp-Apim-Subscription-Key."""
import json, pathlib, time
import requests

HERE = pathlib.Path(__file__).resolve().parent
BASE = "https://api.hankintailmoitukset.fi/avp/notices/docs/search"


def key():
    for line in (HERE / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("HILMA_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("HILMA_KEY missing in building_projects/.env")


S = requests.Session()


def search(body, tries=6):
    S.headers.update({"Ocp-Apim-Subscription-Key": key(), "Content-Type": "application/json"})
    for a in range(tries):
        r = S.post(BASE, data=json.dumps(body), timeout=120)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (401, 403):
            raise SystemExit(f"Hilma auth failed ({r.status_code}): check the key / subscription")
        if r.status_code == 400:
            raise SystemExit(f"bad request: {r.text[:500]}")
        time.sleep(5 * (a + 1))
    raise RuntimeError(f"Hilma failed: {r.status_code} {r.text[:200]}")
