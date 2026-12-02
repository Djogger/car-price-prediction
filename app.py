import re
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Предсказание цены авто", layout="wide")

TRAIN_URL = "https://githubusercontent.com"

@st.cache_resource
def load_bundle():
    with open("model_bundle.pickle", "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_raw_data():
    df = pd.read_csv(TRAIN_URL)
    for col in ["mileage", "engine", "max_power"]:
        df[col + "_num"] = df[col].astype(str).str.extract(r"(\d+\.?\d*)")[0].astype(float)
    df["brand"] = df["name"].astype(str).apply(lambda x: x.split()[0])
    return df

bundle = load_bundle()
df_eda = load_raw_data()

def parse_torque(val):
    if pd.isna(val):
        return np.nan, np.nan
    s = str(val).lower()
    nums = re.findall(r"\d+\.?\d*", s)
    if not nums:
        return np.nan, np.nan
    torque_val = float(nums[0])
    if "kgm" in s:
        torque_val *= 9.81
    rpm_val = float(nums[-1]) if len(nums) > 1 else np.nan
    return torque_val, rpm_val

def preprocess_and_predict(df_input: pd.DataFrame) -> np.ndarray:
    df = df_input.copy()

    if "selling_price" in df.columns:
        df = df.drop(columns=["selling_price"])

    for col in ["mileage", "engine", "max_power"]:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.extract(r"(\d+\.?\d*)")[0].astype(float)

    df["was_missing"] = df[["mileage", "engine", "max_power", "torque", "seats"]].isna().any(axis=1).astype(int)

    for col in ["mileage", "engine", "max_power", "seats"]:
        df[col] = df[col].fillna(bundle["medians"][col])

    df["engine"] = df["engine"].astype(int)
    df["seats"] = df["seats"].astype(int)

    df["name"] = df["name"].astype(str).apply(lambda x: x.split()[0])

    if "max_torque_rpm" not in df.columns:
        if df["torque"].dtype == object:
            parsed = df["torque"].apply(parse_torque)
            df["torque"] = [p[0] for p in parsed]
            df["max_torque_rpm"] = [p[1] for p in parsed]
        else:
            df["max_torque_rpm"] = bundle["medians"]["max_torque_rpm"]

    for col in ["torque", "max_torque_rpm"]:
        df[col] = df[col].fillna(bundle["medians"][col])

    cat_cols = bundle["cat_cols"]
    num_cols = bundle["num_cols"]
    encoded = bundle["encoder"].transform(df[cat_cols])
    encoded_cols = bundle["encoder"].get_feature_names_out(cat_cols)

    df_ohe = pd.concat([
        df[num_cols].reset_index(drop=True),
        pd.DataFrame(encoded, columns=encoded_cols)
    ], axis=1)

    age = bundle["max_year"] - df_ohe["year"]
    df_ohe["squared_age"] = age ** 2
    df_ohe["power_per_liter"] = df_ohe["max_power"] / (df_ohe["engine"] / 1000.0)
    df_ohe["km_per_year"] = df_ohe["km_driven"] / age
    df_ohe["power_x_year"] = df_ohe["max_power"] * (df_ohe["year"] - 1980)
    df_ohe["km_driven"] = np.log1p(df_ohe["km_driven"])

    df_final = df_ohe[bundle["feature_names"]]
    preds = bundle["model"].predict(df_final)
    return np.maximum(preds, 0)

# ИНТЕРФЕЙС
st.title("Прогнозирование стоимости автомобилей с пробегом")

tab1, tab2, tab3 = st.tabs(["Анализ данных EDA", "Предсказание цены", "Веса модели"])

# ВКЛАДКА EDA
with tab1:
    st.subheader("Разведочный анализ обучающей выборки")
    col1, col2 = st.columns(2)

    with col1:
        fig_price = px.histogram(
            df_eda, x="selling_price", nbins=50,
            title="Распределение целевой переменной (selling_price)",
            labels={"selling_price": "Цена продажи"}
        )
        st.plotly_chart(fig_price, use_container_width=True)

        fig_box = px.box(
            df_eda, x="transmission", y="selling_price", log_y=True,
            title="Зависимость цены от типа коробки передач (log-шкала)",
            labels={"transmission": "Коробка передач", "selling_price": "Цена (log)"}
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col2:
        fig_scatter = px.scatter(
            df_eda.dropna(subset=["max_power_num"]),
            x="max_power_num", y="selling_price", color="transmission",
            opacity=0.6,
            title="Зависимость цены от мощности двигателя (max_power)",
            labels={"max_power_num": "Мощность (bhp)", "selling_price": "Цена продажи"}
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        fig_year = px.scatter(
            df_eda, x="year", y="selling_price", color="fuel",
            opacity=0.6,
            title="Зависимость цены от года выпуска и типа топлива",
            labels={"year": "Год выпуска", "selling_price": "Цена продажи"}
        )
        st.plotly_chart(fig_year, use_container_width=True)

# ИНФЕРЕНС
with tab2:
    mode = st.radio("Выберите способ ввода данных:", ["Ввести параметры одного авто вручную", "Загрузить CSV-файл"])

    if mode == "Ввести параметры одного авто вручную":
        with st.form("car_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                brand = st.selectbox("Марка (name)", bundle["brands"], index=bundle["brands"].index("Maruti") if "Maruti" in bundle["brands"] else 0)
                year = st.number_input("Год выпуска (year)", min_value=1980, max_value=2025, value=2016)
                km_driven = st.number_input("Пробег, км (km_driven)", min_value=0, max_value=3000000, value=50000, step=1000)
                fuel = st.selectbox("Тип топлива (fuel)", bundle["fuels"])
            with c2:
                seller_type = st.selectbox("Продавец (seller_type)", bundle["seller_types"])
                transmission = st.selectbox("Коробка передач (transmission)", bundle["transmissions"])
                owner = st.selectbox("Владелец (owner)", bundle["owners"])
                seats = st.selectbox("Число мест (seats)", bundle["seats_list"], index=bundle["seats_list"].index(5) if 5 in bundle["seats_list"] else 0)
            with c3:
                mileage = st.number_input("Расход топлива (mileage, kmpl)", min_value=0.0, max_value=50.0, value=20.0, step=0.1)
                engine = st.number_input("Объём двигателя (engine, CC)", min_value=500, max_value=5000, value=1248, step=50)
                max_power = st.number_input("Мощность (max_power, bhp)", min_value=20.0, max_value=500.0, value=82.0, step=1.0)
                torque = st.number_input("Крутящий момент (torque, Nm)", min_value=30.0, max_value=1000.0, value=190.0, step=5.0)
                max_torque_rpm = st.number_input("Обороты (max_torque_rpm)", min_value=500, max_value=8000, value=2000, step=100)

            submitted = st.form_submit_button("Рассчитать стоимость")

        if submitted:
            row = pd.DataFrame([{
                "name": brand, "year": year, "km_driven": km_driven,
                "fuel": fuel, "seller_type": seller_type, "transmission": transmission,
                "owner": owner, "mileage": mileage, "engine": engine,
                "max_power": max_power, "torque": torque, "max_torque_rpm": max_torque_rpm,
                "seats": seats
            }])
            pred_price = preprocess_and_predict(row)[0]
            st.success(f"💰 Прогнозируемая стоимость автомобиля: **{pred_price:,.0f}**")

    else:
        uploaded_file = st.file_uploader("Загрузите CSV-файл с признаками автомобилей", type=["csv"])
        if uploaded_file is not None:
            df_up = pd.read_csv(uploaded_file)
            st.write("Предпросмотр загруженных данных:", df_up.head())
            try:
                preds = preprocess_and_predict(df_up)
                df_res = df_up.copy()
                df_res["predicted_price"] = np.round(preds, 0)
                st.success(f"Готово! Обработано объектов: {len(df_res)}")
                st.dataframe(df_res.head(20))
                csv_out = df_res.to_csv(index=False).encode("utf-8")
                st.download_button("📥 Скачать результат (CSV)", csv_out, "predictions.csv", "text/csv")
            except Exception as e:
                st.error(f"Ошибка при обработке файла: {e}")

# ВЕСА МОДЕЛИ
with tab3:
    st.subheader("Важность признаков (коэффициенты Ridge-регрессии)")
    ridge_step = bundle["model"].named_steps["Ridge"]
    coefs_df = pd.DataFrame({
        "Признак": bundle["feature_names"],
        "Коэффициент": ridge_step.coef_,
        "Модуль коэффициента": np.abs(ridge_step.coef_)
    }).sort_values("Модуль коэффициента", ascending=False)

    top_n = st.slider("Сколько самых важных признаков показать?", min_value=5, max_value=len(coefs_df), value=20)
    fig_weights = px.bar(
        coefs_df.head(top_n).sort_values("Коэффициент"),
        x="Коэффициент", y="Признак", orientation="h",
        title=f"Топ-{top_n} признаков по влиянию на цену (стандартизированные веса)",
        color="Коэффициент", color_continuous_scale="RdBu_r"
    )
    st.plotly_chart(fig_weights, use_container_width=True)
    with st.expander("Показать полную таблицу коэффициентов"):
        st.dataframe(coefs_df[["Признак", "Коэффициент"]], use_container_width=True)
