import logging
import os
from datetime import datetime
import pandas as pd
from scraper import fetch_drom_cars

logger = logging.getLogger(__name__)
CSV_FILE = "drom_cars_clean.csv"


def clean_cars_df(raw_cars: list[dict]) -> pd.DataFrame:
    """Очищает сырой список объявлений и формирует расчетные признаки."""
    if not raw_cars:
        return pd.DataFrame()

    df = pd.DataFrame(raw_cars)
    initial_rows = len(df)
    current_year = datetime.now().year

    # 1. Удаляем дубликаты по уникальной ссылке
    df_clean = df.drop_duplicates(subset=["Ссылка"]).copy()

    # 2. Чистим строковые колонки
    for col in ["Марка", "Модель", "Город", "Двигатель", "КПП", "Привод"]:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].astype(str).str.strip()
    df_clean["Марка"] = df_clean["Марка"].str.title()

    # 3. Убираем выбросы по цене (> 50 млн руб.)
    df_clean = df_clean[df_clean["Цена_руб"] <= 50_000_000]

    # 4. Нулевой пробег у машин старше текущего года считаем пропуском (NaN)
    mask_zero_mileage = (df_clean["Пробег_км"] == 0) & (df_clean["Год_выпуска"] < current_year)
    df_clean.loc[mask_zero_mileage, "Пробег_км"] = None

    # 5. Расчетные колонки
    df_clean["Возраст_авто"] = current_year - df_clean["Год_выпуска"]
    df_clean["Цена_тыс"] = (df_clean["Цена_руб"] / 1_000).round(0).astype(int)

    logger.info(f"Очистка завершена: из {initial_rows} сырых записей осталось {len(df_clean)}.")
    return df_clean


def update_storage(pages: int = 5, filename: str = CSV_FILE) -> int:
    """Запускает полный цикл: парсинг -> очистка -> дозапись новых авто в CSV."""
    raw_cars = fetch_drom_cars(pages=pages)
    new_df = clean_cars_df(raw_cars)

    if new_df.empty:
        logger.warning("Новых данных для сохранения нет.")
        return 0

    if os.path.exists(filename):
        old_df = pd.read_csv(filename)
        before_count = len(old_df)
        combined_df = pd.concat([old_df, new_df], ignore_index=True)
        combined_df = combined_df.drop_duplicates(subset=["Ссылка"], keep="first")
        added = len(combined_df) - before_count
    else:
        combined_df = new_df
        added = len(combined_df)

    combined_df.to_csv(filename, index=False, encoding="utf-8-sig")
    logger.info(f"Хранилище '{filename}' обновлено! Добавлено новых авто: {added}. Всего в базе: {len(combined_df)}.")
    return added


if __name__ == "__main__":
    # Позволяет запускать обновление базы напрямую из терминала: python cleaner.py
    update_storage(pages=10)