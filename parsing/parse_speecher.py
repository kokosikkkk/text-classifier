import os
import time
import re
import requests
import pandas as pd
from bs4 import BeautifulSoup
from urllib.parse import urljoin

headers = {"User-Agent": "Mozilla/5.0"}
catalog_url = "https://speecher.org/ru/russian/reading"

# получаем каталог
catalog_response = requests.get(catalog_url, headers=headers, timeout=20)
catalog_response.raise_for_status()
catalog_soup = BeautifulSoup(catalog_response.text, "html.parser")

story_urls = list(dict.fromkeys(
    link["href"]
    for link in catalog_soup.find_all("a", href=True)
    if "/ru/russian/reading/" in link["href"]
))
print("Найдено ссылок:", len(story_urls))

all_texts = []
errors = []

for i, href in enumerate(story_urls):
    url = urljoin("https://speecher.org", href)
    try:
        response = requests.get(url, headers=headers, timeout=20)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        # заголовок, текст и уровень
        title_element = soup.find("h1")
        article = soup.find("article", id="rdLesson")
        level_element = soup.find(string=re.compile(r"\b(?:A1|A2|B1|B2|C1)\s*·"))
        if not title_element or not article or not level_element:
            errors.append({"url": url, "error": "Не найден заголовок, текст или уровень"})
            continue
        all_texts.append({
            "title": title_element.get_text(strip=True),
            "text": article.get_text("\n", strip=True),
            "level": level_element.strip().split(" · ")[0],
            "source": "Speecher",
            "url": url,
        })
        if (i + 1) % 25 == 0:
            print(f"Обработано: {i + 1} из {len(story_urls)}")
    except Exception as e:
        errors.append({"url": url, "error": str(e)})

    time.sleep(2)

os.makedirs("data/raw", exist_ok=True)
pd.DataFrame(all_texts).to_csv("data/raw/speecher_texts.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(errors).to_csv("data/raw/speecher_errors.csv", index=False, encoding="utf-8-sig")

print("Сбор завершён:", len(all_texts), "текстов,", len(errors), "ошибок")