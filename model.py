import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder


FEATURES = ["Марка", "Модель", "Год_выпуска", "Пробег_км", "Объем_л", "Мощность_лс", "Двигатель", "КПП", "Привод"]
CAT_COLS = ["Марка", "Модель", "Двигатель", "КПП", "Привод"]
NUM_COLS = ["Год_выпуска", "Пробег_км", "Объем_л", "Мощность_лс"]
TARGET = "Цена_тыс"


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Приводит признаки к единому формату и заполняет пропуски в категориях."""
    data = df.copy()
    for col in CAT_COLS:
        if col not in data.columns:
            data[col] = "Не указан"
        data[col] = data[col].fillna("Не указан").astype(str)

    for num_col in NUM_COLS:
        if num_col not in data.columns:
            data[num_col] = np.nan
        data[num_col] = pd.to_numeric(data[num_col], errors="coerce")

    return data[FEATURES]


def train_price_model(df: pd.DataFrame) -> dict:
    """
    Обучает модель градиентного бустинга и возвращает словарь с моделью,
    препроцессором и метриками качества (R2 и MAE).
    """
    clean_df = df.dropna(subset=[TARGET, "Марка", "Модель", "Год_выпуска"]).copy()
    if len(clean_df) < 30:
        return {"is_ready": False}

    X = _prepare_features(clean_df)
    y = clean_df[TARGET]

    # Оцениваем качество на отложенной тестовой выборке (20%)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, max_categories=250), CAT_COLS)
        ],
        remainder="passthrough"
    )

    model = HistGradientBoostingRegressor(
        categorical_features=[0, 1, 2, 3, 4],
        max_iter=300,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=5,
        l2_regularization=1.0,
        random_state=42
    )

    
    X_train_enc = preprocessor.fit_transform(X_train)
    X_test_enc = preprocessor.transform(X_test)

    model.fit(X_train_enc, np.log1p(y_train))
    y_pred_log = model.predict(X_test_enc)
    y_pred_test = np.expm1(y_pred_log)

    mae = mean_absolute_error(y_test, y_pred_test)
    r2 = r2_score(np.log1p(y_test), y_pred_log)


    # Дообучаем финальную модель на 100% доступных данных для максимальной точности в работе
    X_full_enc = preprocessor.fit_transform(X)
    model.fit(X_full_enc, np.log1p(y))

    return {
        "is_ready": True,
        "model": model,
        "preprocessor": preprocessor,
        "mae": mae,
        "r2": r2,
        "train_size": len(clean_df)
    }


def predict_single_car(model_bundle: dict, car_params: dict) -> int | None:
    """Предсказывает справедливую цену (в тыс. руб.) для одного автомобиля."""
    if not model_bundle.get("is_ready"):
        return None

    sample_df = _prepare_features(pd.DataFrame([car_params]))
    encoded = model_bundle["preprocessor"].transform(sample_df)
    pred_log = model_bundle["model"].predict(encoded)[0]
    return int(round(np.expm1(pred_log)))


def add_predictions_to_df(model_bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет в датафрейм колонки с прогнозом модели и размером выгоды."""
    result = df.copy()
    if not model_bundle.get("is_ready") or result.empty:
        result["Прогноз_модели_тыс"] = np.nan
        result["Выгода_тыс"] = np.nan
        return result

    X_enc = model_bundle["preprocessor"].transform(_prepare_features(result))
    result["Прогноз_модели_тыс"] = np.expm1(model_bundle["model"].predict(X_enc)).round(0).astype(int)
    result["Выгода_тыс"] = result["Прогноз_модели_тыс"] - result["Цена_тыс"]
    return result
