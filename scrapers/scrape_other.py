import os
import time
import requests

os.chdir(os.path.dirname(os.path.abspath(__file__)))
base = os.path.join("..", "images", "other")
os.makedirs(base, exist_ok=True)

headers = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
    "Referer": "https://bama.ir/",
}

cars = ["peugeot,405", "peugeot,pars", "saipa,pride", "iran-khodro,samand"]
saved = 0

for car in cars:
    for page in range(4):
        url = f"https://bama.ir/cad/api/search?vehicle={car}&pageIndex={page}&pageSize=12"
        data = requests.get(url, headers=headers, timeout=30).json()
        ads = [a for a in data["data"]["ads"] if a.get("type") == "ad"]
        if len(ads) == 0:
            break

        for ad in ads:
            title = ad["detail"]["title"]
            ad_url = ad["detail"]["url"]
            if "206" in title or "206ir" in ad_url or "207" in title:
                continue

            code = ad["detail"]["code"]
            detail = requests.get(
                f"https://bama.ir/cad/api/detail/{code}", headers=headers, timeout=30
            ).json()
            images = detail["data"].get("images") or []

            for i, img in enumerate(images[:4]):
                img_url = img.get("large") or img.get("small")
                if not img_url:
                    continue
                path = os.path.join(base, f"{code}_{i}.jpg")
                if os.path.exists(path):
                    continue
                img_bytes = requests.get(img_url, headers=headers, timeout=30).content
                open(path, "wb").write(img_bytes)
                saved += 1
                print("saved:", path)
                time.sleep(0.1)

            time.sleep(0.15)

        time.sleep(0.2)

print("total:", saved)