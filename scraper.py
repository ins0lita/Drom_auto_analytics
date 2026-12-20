import logging
import re
import time
from datetime import datetime
import requests
import urllib3
from bs4 import BeautifulSoup

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


def fetch_drom_cars(pages: int = 10) -> list[dict]:
    """Собирает свежие объявления авто с общего каталога Drom.ru с характеристиками."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0",
        "Accept-Language": "ru-RU,ru;q=0.9",
    }
    cars = []
    base_domain = "auto." + "drom" + ".ru"
    current_year = datetime.now().year
    parsed_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    logger.info(f"Начинаем парсинг Drom. Цель: {pages} страниц.")

    for page in range(1, pages + 1):
        url = f"https://{base_domain}/all/page{page}/"
        logger.info(f"Загружаем страницу {page}/{pages}...")

        try:
            r = requests.get(url, headers=headers, verify=False, timeout=15)
        except requests.RequestException as e:
            logger.error(f"Ошибка сети на странице {page}: {e}")
            break

        if r.status_code != 200:
            logger.warning(f"Остановка: страница {page} вернула статус {r.status_code}")
            break

        soup = BeautifulSoup(r.text, "html.parser")
        cards = soup.find_all(attrs={"data-ftid": "bulls-list_bull"})

        if not cards:
            logger.warning(f"На странице {page} не найдено объявлений. Завершаем сбор.")
            break

        added_on_page = 0
        for card in cards:
            title_el = card.find(attrs={"data-ftid": "bull_title"})
            price_el = card.find(attrs={"data-ftid": "bull_price"})
            desc_el = card.find(attrs={"data-ftid": "component_inline-bull-description"})
            loc_el = card.find(attrs={"data-ftid": "bull_location"})

            if not title_el or not price_el:
                continue

            parts = title_el.get_text(strip=True).rsplit(",", 1)
            name = parts[0].strip()
            year = int(re.sub(r"\D", "", parts[1])) if len(parts) > 1 and re.sub(r"\D", "", parts[1]) else None
            price = int(re.sub(r"\D", "", price_el.get_text()))
            desc = desc_el.get_text(" ", strip=True) if desc_el else ""
            link = title_el.get("href") or card.get("href", "")

            mileage_m = re.search(r"([\d\s]+)\s*км", desc)
            mileage = int(re.sub(r"\D", "", mileage_m.group(1))) if mileage_m else 0

            desc_lower = desc.lower()

            vol_m = re.search(r"(\d+\.\d+)\s*л\b", desc_lower)
            engine_vol = float(vol_m.group(1)) if vol_m else None

            hp_m = re.search(r"(\d+)\s*л\.с\.", desc_lower)
            horsepower = int(hp_m.group(1)) if hp_m else None

            if "электро" in desc_lower:
                engine = "Электро"
            elif "гибрид" in desc_lower:
                engine = "Гибрид"
            elif "дизель" in desc_lower:
                engine = "Дизель"
            elif "бензин" in desc_lower:
                engine = "Бензин"
            else:
                engine = "Не указан"

            if "акпп" in desc_lower or "автомат" in desc_lower:
                transmission = "АКПП"
            elif "вариатор" in desc_lower:
                transmission = "Вариатор"
            elif "робот" in desc_lower:
                transmission = "Робот"
            elif "механика" in desc_lower or "мкпп" in desc_lower:
                transmission = "МКПП"
            else:
                transmission = "Не указана"

            if "4wd" in desc_lower or "полный" in desc_lower:
                drive = "Полный (4WD)"
            elif "передний" in desc_lower:
                drive = "Передний"
            elif "задний" in desc_lower:
                drive = "Задний"
            else:
                drive = "Не указан"

            if year and 1995 <= year <= current_year and price > 50_000 and link:
                cars.append({
                    "Марка": name.split()[0],
                    "Модель": name,
                    "Год_выпуска": year,
                    "Цена_руб": price,
                    "Пробег_км": mileage,
                    "Двигатель": engine,
                    "Объем_л": engine_vol,
                    "Мощность_лс": horsepower,
                    "КПП": transmission,
                    "Привод": drive,
                    "Город": loc_el.get_text(strip=True) if loc_el else "Не указан",
                    "Ссылка": link,
                    "Дата_сбора": parsed_time,
                })
                added_on_page += 1

        logger.info(f"Страница {page} готова: добавлено {added_on_page} из {len(cards)} (всего: {len(cars)}).")
        time.sleep(0.4)

    logger.info(f"Парсинг завершен! Итого собрано объявлений: {len(cars)}.")
    return cars
