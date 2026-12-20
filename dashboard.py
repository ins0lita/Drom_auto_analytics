import logging
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from apscheduler.schedulers.background import BackgroundScheduler

from cleaner import CSV_FILE, update_storage
from model import add_predictions_to_df, predict_single_car, train_price_model

st.set_page_config(
    page_title="Аналитика авторынка Drom.ru",
    layout="wide"
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


# --- 1. ФОНОВЫЙ ПЛАНИРОВЩИК ---
@st.cache_resource
def init_scheduler():
    """Запускает фоновый планировщик один раз при старте приложения."""
    scheduler = BackgroundScheduler()
    scheduler.add_job(update_storage, "interval", minutes=60, kwargs={"pages": 5})
    scheduler.start()
    logger.info("Фоновый планировщик APScheduler запущен (обновление каждые 60 мин).")
    return scheduler


init_scheduler()


# --- 2. ЗАГРУЗКА ДАННЫХ И ОБУЧЕНИЕ МОДЕЛИ ---


@st.cache_data(ttl=60)
def load_data() -> pd.DataFrame:
    if not os.path.exists(CSV_FILE):
        update_storage(pages=5)
    if os.path.exists(CSV_FILE):
        df = pd.read_csv(CSV_FILE)
        defaults = {
            "Дата_сбора": "Первичная выгрузка",
            "Двигатель": "Не указан",
            "КПП": "Не указана",
            "Привод": "Не указан",
            "Город": "Не указан",
        }
        for col, default_val in defaults.items():
            if col not in df.columns:
                df[col] = default_val
            df[col] = df[col].fillna(default_val)
        return df
    return pd.DataFrame()


@st.cache_resource
def get_trained_model(df_hash: int, df_full: pd.DataFrame) -> dict:
    """Обучает ML-модель на всей базе и кэширует её до следующего обновления данных."""
    return train_price_model(df_full)


df = load_data()

# --- 3. БОКОВАЯ ПАНЕЛЬ: УПРАВЛЕНИЕ И ФИЛЬТРЫ ---

if os.path.exists("logo_drom.png"):
    st.sidebar.image("logo_drom.png", use_container_width=True)

st.sidebar.header("⚙️ Управление данными")
st.sidebar.info("🕒 Фоновый планировщик активен (обновление каждые 60 мин).")

pages_to_parse = st.sidebar.slider("Страниц за один сбор", min_value=1, max_value=20, value=5)
if st.sidebar.button("🔄 Обновить данные сейчас", use_container_width=True):
    with st.spinner("Собираем и очищаем свежие объявления с Drom.ru..."):
        added_count = update_storage(pages=pages_to_parse)
        st.cache_data.clear()
        st.cache_resource.clear()
    st.sidebar.success(f"Готово! Добавлено новых авто: {added_count}")
    st.rerun()

if df.empty:
    st.warning("База данных пока пуста. Нажмите «Обновить данные сейчас» в меню слева.")
    st.stop()

# Обучаем модель на всей доступной базе
model_bundle = get_trained_model(len(df), df)

st.sidebar.divider()
st.sidebar.header("🔍 Фильтры выборки")

all_cities = sorted(df["Город"].dropna().unique())
selected_cities = st.sidebar.multiselect("Город", options=all_cities, default=[])

all_brands = sorted(df["Марка"].dropna().unique())
selected_brands = st.sidebar.multiselect("Марка автомобиля", options=all_brands, default=[])

all_engines = sorted(df["Двигатель"].dropna().unique())
selected_engines = st.sidebar.multiselect("Тип двигателя", options=all_engines, default=[])

all_transmissions = sorted(df["КПП"].dropna().unique())
selected_transmissions = st.sidebar.multiselect("Коробка передач", options=all_transmissions, default=[])

all_drives = sorted(df["Привод"].dropna().unique())
selected_drives = st.sidebar.multiselect("Привод", options=all_drives, default=[])

min_year, max_year = int(df["Год_выпуска"].min()), int(df["Год_выпуска"].max())
year_range = st.sidebar.slider("Год выпуска", min_value=min_year, max_value=max_year, value=(min_year, max_year))

min_price, max_price = int(df["Цена_тыс"].min()), int(df["Цена_тыс"].max())
price_range = st.sidebar.slider("Цена (тыс. руб.)", min_value=min_price, max_value=max_price, value=(min_price, max_price))

# Применяем фильтры
filtered_df = df[
    (df["Год_выпуска"].between(year_range[0], year_range[1])) &
    (df["Цена_тыс"].between(price_range[0], price_range[1]))
]
if selected_cities:
    filtered_df = filtered_df[filtered_df["Город"].isin(selected_cities)]
if selected_brands:
    filtered_df = filtered_df[filtered_df["Марка"].isin(selected_brands)]
if selected_engines:
    filtered_df = filtered_df[filtered_df["Двигатель"].isin(selected_engines)]
if selected_transmissions:
    filtered_df = filtered_df[filtered_df["КПП"].isin(selected_transmissions)]
if selected_drives:
    filtered_df = filtered_df[filtered_df["Привод"].isin(selected_drives)]

# --- 4. ОСНОВНОЙ ЭКРАН ДАШБОРДА ---

import base64

def get_base64_image(image_path: str) -> str:
    """Кодирует локальную картинку в base64 для вставки фоном в HTML/CSS."""
    if not os.path.exists(image_path):
        return ""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

img_b64 = get_base64_image("banner.jpg")
bg_style = (
    f"background: linear-gradient(90deg, rgba(15, 23, 42, 0.92) 0%, rgba(15, 23, 42, 0.75) 42%, rgba(15, 23, 42, 0.05) 75%), "
    f"url('data:image/jpeg;base64,{img_b64}'); background-size: cover; background-position: center right;"
    if img_b64
    else "background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);"
)

st.markdown(f"""
<div style="
    {bg_style}
    padding: 36px 40px;
    border-radius: 16px;
    border: 1px solid #334155;
    margin-bottom: 24px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
">
    <h1 style="color: #F8FAFC; margin: 0; font-size: 34px; font-weight: 800; text-shadow: 0 2px 8px rgba(0,0,0,0.6);">
        Drom Auto Analytics & ML
    </h1>
    <p style="color: #E2E8F0; margin: 10px 0 0 0; font-size: 16px; max-width: 600px;">
        Интеллектуальный мониторинг авторынка, аналитика цен и оценка стоимости автомобилей
    </p>
    <div style="margin-top: 16px; font-size: 14px; color: #CBD5E1;">
        📦 В базе: <b style="color: #60A5FA;">{len(df)}</b> авто &nbsp;&nbsp;|&nbsp;&nbsp;
        🔍 В выборке: <b style="color: #34D399;">{len(filtered_df)}</b> авто
    </div>
</div>
""", unsafe_allow_html=True)

# Блок ключевых KPI-метрик
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Объявлений в выборке", f"{len(filtered_df)}")
kpi2.metric(
    "Медианная цена",
    f"{filtered_df['Цена_тыс'].median():,.0f} тыс. ₽".replace(",", " ") if not filtered_df.empty else "—"
)
kpi3.metric(
    "Средний год выпуска",
    f"{filtered_df['Год_выпуска'].mean():.0f}" if not filtered_df.empty else "—"
)
median_mileage = filtered_df["Пробег_км"].median() if not filtered_df.empty else None
kpi4.metric(
    "Медианный пробег",
    f"{median_mileage:,.0f} км".replace(",", " ") if pd.notna(median_mileage) else "Нет данных"
)

if filtered_df.empty:
    st.info("По выбранным фильтрам объявлений не найдено. Попробуйте ослабить условия в меню слева.")
    st.stop()

# Создаем две удобные вкладки
tab_market, tab_ml = st.tabs(["📊 Аналитика рынка", "🤖 ML-оценка и поиск скидок"])


# ================= ВКЛАДКА 1: АНАЛИТИКА РЫНКА =================


with tab_market:
    # Ряд 1: Структура рынка (Treemap) и Динамика цены по годам
    row1_col1, row1_col2 = st.columns(2)

    with row1_col1:
        st.subheader("Структура рынка (марки и модели)")
        top_15_brands = filtered_df["Марка"].value_counts().head(15).index
        df_tree = filtered_df[filtered_df["Марка"].isin(top_15_brands)]
        tree_data = (
            df_tree.groupby(["Марка", "Модель"], as_index=False)
            .agg(Количество=("Ссылка", "count"), Медиана_цены=("Цена_тыс", "median"))
        )
        fig_tree = px.treemap(
            tree_data,
            path=[px.Constant("Выборка (ТОП-15 марок)"), "Марка", "Модель"],
            values="Количество",
            color="Медиана_цены",
            color_continuous_scale="RdYlBu_r",
            labels={"Медиана_цены": "Медиана, тыс. ₽", "Количество": "Объявлений"}
        )
        fig_tree.update_traces(textinfo="label+value")
        fig_tree.update_layout(height=430, margin=dict(t=20, l=5, r=5, b=5))
        st.plotly_chart(fig_tree, use_container_width=True)

    with row1_col2:
        st.subheader("Динамика цены по году выпуска")
        yearly = (
            filtered_df.groupby("Год_выпуска", as_index=False)
            .agg(
                Медиана=("Цена_тыс", "median"),
                Q25=("Цена_тыс", lambda x: x.quantile(0.25)),
                Q75=("Цена_тыс", lambda x: x.quantile(0.75)),
                Количество=("Ссылка", "count")
            )
            .sort_values("Год_выпуска")
        )
        fig_year = go.Figure()
        fig_year.add_trace(go.Scatter(
            x=yearly["Год_выпуска"], y=yearly["Q75"],
            mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"
        ))
        fig_year.add_trace(go.Scatter(
            x=yearly["Год_выпуска"], y=yearly["Q25"],
            mode="lines", line=dict(width=0), fill="tonexty",
            fillcolor="rgba(59, 130, 246, 0.2)", name="Коридор цен (25–75%)"
        ))
        fig_year.add_trace(go.Scatter(
            x=yearly["Год_выпуска"], y=yearly["Медиана"],
            mode="lines+markers", line=dict(color="#1d4ed8", width=3),
            name="Медианная цена, тыс. ₽"
        ))
        fig_year.update_layout(
            height=430,
            xaxis_title="Год выпуска",
            yaxis_title="Цена, тыс. ₽",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=30, l=5, r=5, b=5)
        )
        st.plotly_chart(fig_year, use_container_width=True)

    # Ряд 2: Скрипки (Violin Plot) по ТОП-8 маркам

    st.subheader("Плотность распределения цен по ТОП-8 марок (Violin Plot)")
    top_8_brands = filtered_df["Марка"].value_counts().head(8).index
    df_violin = filtered_df[filtered_df["Марка"].isin(top_8_brands)]
    brand_order = df_violin.groupby("Марка")["Цена_тыс"].median().sort_values(ascending=False).index.tolist()

    fig_violin = px.violin(
        df_violin[df_violin["Цена_тыс"] <= 10_000],
        x="Марка",
        y="Цена_тыс",
        color="Марка",
        box=True,
        points=False,
        category_orders={"Марка": brand_order},
        hover_data=["Модель", "Год_выпуска", "Пробег_км", "Город"],
        labels={"Цена_тыс": "Цена, тыс. ₽", "Марка": ""}
    )
    fig_violin.update_traces(spanmode="hard", width=0.7)
    fig_violin.update_layout(showlegend=False, height=430, margin=dict(t=15, l=5, r=5, b=5))
    st.plotly_chart(fig_violin, use_container_width=True)

    # Ряд 3: Сравнение цен по КПП, Приводу и Типу двигателя (включая гибриды и электро)

    st.subheader("Медианная стоимость автомобилей в разрезе ключевых параметров")
    tech1, tech2, tech3 = st.columns(3)
    

    with tech1:
        st.subheader("по типу КПП")
        kpp_df = (
            filtered_df[filtered_df["КПП"] != "Не указана"]
            .groupby("КПП", as_index=False)
            .agg(Медиана=("Цена_тыс", "median"), Кол_во=("Ссылка", "count"))
            .sort_values("Медиана")
        )
        fig_kpp = px.bar(
            kpp_df, x="Медиана", y="КПП", orientation="h",
            text_auto=".0f", color="Медиана",
            color_continuous_scale=["#60A5FA", "#3B82F6", "#1D4ED8", "#1E3A8A"],
            hover_data=["Кол_во"], labels={"Медиана": "тыс. ₽", "КПП": ""}
        )
        fig_kpp.update_layout(coloraxis_showscale=False, height=320, margin=dict(t=10, l=5, r=5, b=5))
        st.plotly_chart(fig_kpp, use_container_width=True)

    with tech2:
        st.subheader("по типу привода")
        drive_df = (
            filtered_df[filtered_df["Привод"] != "Не указан"]
            .groupby("Привод", as_index=False)
            .agg(Медиана=("Цена_тыс", "median"), Кол_во=("Ссылка", "count"))
            .sort_values("Медиана")
        )
        fig_drive = px.bar(
            drive_df, x="Медиана", y="Привод", orientation="h",
            text_auto=".0f", color="Медиана", color_continuous_scale="Teal",
            hover_data=["Кол_во"], labels={"Медиана": "тыс. ₽", "Привод": ""}
        )
        fig_drive.update_layout(coloraxis_showscale=False, height=320, margin=dict(t=10, l=5, r=5, b=5))
        st.plotly_chart(fig_drive, use_container_width=True)

    with tech3:
        st.subheader("по типу двигателя")
        eng_df = (
            filtered_df[filtered_df["Двигатель"] != "Не указан"]
            .groupby("Двигатель", as_index=False)
            .agg(Медиана=("Цена_тыс", "median"), Кол_во=("Ссылка", "count"))
            .sort_values("Медиана")
        )
        fig_eng = px.bar(
            eng_df, x="Медиана", y="Двигатель", orientation="h",
            text_auto=".0f", color="Медиана",
            color_continuous_scale=["#3B82F6", "#10B981", "#059669"],
            hover_data=["Кол_во"], labels={"Медиана": "тыс. ₽", "Двигатель": ""}
        )
        fig_eng.update_layout(coloraxis_showscale=False, height=320, margin=dict(t=10, l=5, r=5, b=5))
        st.plotly_chart(fig_eng, use_container_width=True)

# ================= ВКЛАДКА 2: ML-ОЦЕНКА И ПОИСК СКИДОК =================

with tab_ml:
    if not model_bundle.get("is_ready"):
        st.warning("Для обучения ML-модели нужно минимум 30 объявлений в базе. Нажмите «Обновить данные сейчас».")
    else:
        st.subheader("Калькулятор рыночной стоимости автомобиля")
        st.caption(
            f"Модель: `HistGradientBoostingRegressor` | Обучено на **{model_bundle['train_size']}** авто | "
            f"Точность **R² = {model_bundle['r2']:.2f}** | Средняя ошибка **MAE = ±{model_bundle['mae']:.0f} тыс. ₽**"
        )



        calc_col1, calc_col2, calc_col3 = st.columns(3)

        with calc_col1:
            calc_brand = st.selectbox("Марка", options=all_brands, index=0)
            brand_models = sorted(df[df["Марка"] == calc_brand]["Модель"].dropna().unique())
            calc_model = st.selectbox("Модель", options=brand_models if brand_models else [calc_brand])

            # Фильтруем базу под выбранную модель, чтобы подставить только реальные характеристики
            model_df = df[df["Модель"] == calc_model]
            if model_df.empty:
                model_df = df[df["Марка"] == calc_brand]

            default_year = int(model_df["Год_выпуска"].median()) if not model_df.empty else 2020
            calc_year = st.number_input("Год выпуска", min_value=1995, max_value=2026, value=default_year)

        with calc_col2:
            med_mil = model_df["Пробег_км"].median()
            default_mileage = int(med_mil) if pd.notna(med_mil) else 75000
            calc_mileage = st.number_input("Пробег (км)", min_value=0, max_value=1_000_000, value=default_mileage, step=5000)

            med_vol = model_df["Объем_л"].median()
            default_vol = float(med_vol) if pd.notna(med_vol) else 2.0
            calc_vol = st.number_input("Объем двигателя (л)", min_value=0.0, max_value=8.0, value=default_vol, step=0.1)

            med_hp = model_df["Мощность_лс"].median()
            default_hp = int(med_hp) if pd.notna(med_hp) else 150
            calc_hp = st.number_input("Мощность (л.с.)", min_value=30, max_value=1200, value=default_hp, step=5)

        with calc_col3:
            # Доступные только для этой модели двигатели, КПП и приводы
            avail_engines = sorted([x for x in model_df["Двигатель"].unique() if x != "Не указан"])
            if not avail_engines:
                avail_engines = ["Бензин", "Дизель", "Гибрид", "Электро"]
            calc_engine = st.selectbox("Тип двигателя", options=avail_engines)

            avail_kpp = sorted([x for x in model_df["КПП"].unique() if x != "Не указана"])
            if not avail_kpp:
                avail_kpp = ["АКПП", "Вариатор", "Робот", "МКПП"]
            calc_kpp = st.selectbox("Коробка передач", options=avail_kpp)

            avail_drives = sorted([x for x in model_df["Привод"].unique() if x != "Не указан"])
            if not avail_drives:
                avail_drives = ["Передний", "Полный (4WD)", "Задний"]
            calc_drive = st.selectbox("Привод", options=avail_drives)

        car_input = {
            "Марка": calc_brand,
            "Модель": calc_model,
            "Год_выпуска": calc_year,
            "Пробег_км": calc_mileage,
            "Объем_л": calc_vol if calc_vol > 0 else None,
            "Мощность_лс": calc_hp,
            "Двигатель": calc_engine,
            "КПП": calc_kpp,
            "Привод": calc_drive,
        }

        estimated_price = predict_single_car(model_bundle, car_input)
        st.success(f"Оценочная рыночная стоимость автомобиля: **{estimated_price:,.0f} тыс. ₽**".replace(",", " "))

        st.divider()

        

        # Охота за скидками: сравнение цены продавца и прогноза модели
        st.subheader("🎯 Охота за скидками: цена продавца vs оценка ML-модели")
        scored_df = add_predictions_to_df(model_bundle, filtered_df)
        scored_df["Статус_цены"] = scored_df["Выгода_тыс"].apply(
            lambda x: "🔥 Выгодно (ниже рынка >100 тыс.)" if x > 100
            else ("⚠️ Выше рынка (>100 тыс.)" if x < -100 else "✅ В рынке")
        )

       
    fig_deals = px.scatter(
            scored_df,
            x="Прогноз_модели_тыс",
            y="Цена_тыс",
            color="Статус_цены",
                   color_discrete_map={
            "🔥 Выгодно (ниже рынка >100 тыс.)": "#10b981",
            "✅ В рынке": "#3b82f6",
            "⚠️ Выше рынка (>100 тыс.)": "#ef4444"
        },

            hover_data=["Модель", "Год_выпуска", "Пробег_км", "Выгода_тыс", "Город"],
            labels={
                "Прогноз_модели_тыс": "Оценка ML-модели (справедливая цена), тыс. ₽",
                "Цена_тыс": "Цена продавца, тыс. ₽",
                "Выгода_тыс": "Разница с рынком, тыс. ₽"
            }
        )

    max_axis = max(scored_df["Цена_тыс"].max(), scored_df["Прогноз_модели_тыс"].max())
    fig_deals.add_trace(go.Scatter(
                x=[0, max_axis], y=[0, max_axis], mode="lines",
                line=dict(color="gray", dash="dash"), name="Справедливая цена"
            ))
    fig_deals.update_layout(height=420, margin=dict(t=15, l=5, r=5, b=5))
    st.plotly_chart(fig_deals, use_container_width=True)