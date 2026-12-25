import urllib.request
import json

req = urllib.request.Request(
    "http://127.0.0.1:8000/analyze",
    data=json.dumps({
        "bio": "Designer in Karachi",
        "followers": 850,
        "following": 320,
        "posts": 95,
        "account_age_days": 800,
        "has_profile_pic": 1,
        "has_external_url": 0,
    }).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=5) as res:
    data = json.loads(res.read().decode("utf-8"))
    print("Test response:", data)
    assert "label" in data and "fake_probability" in data
