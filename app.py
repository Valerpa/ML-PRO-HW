from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import phik

TRAIN_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
TEST_URL = TRAIN_URL.replace("cars_train.csv", "cars_test.csv")
MODEL_PATH = Path(__file__).with_name("model.pickle")
RAW_COLUMNS = ["name", "year", "km_driven", "fuel", "seller_type", "transmission", "owner", "mileage", "engine", "max_power", "torque", "seats"]

import re

def normalize_car_features(df):
    df = df.copy()
    # Обработка числовых признаков
    for col in ["mileage", "engine", "max_power"]:
        df[col] = pd.to_numeric(
            df[col].astype("string").str.extract(
                r"(\d+(?:\.\d+)?)",
                expand=False
            ),
            errors="coerce"
        ).astype(float)

    # Обработка крутящего момента
    def parse_torque(value):
        if pd.isna(value):
            return np.nan, np.nan
        value = str(value).lower().strip().replace(",", "")

        match = re.search(r"\d+(?:\.\d+)?", value)
        if not match:
            return np.nan, np.nan

        torque = float(match.group())
        unit_part = value[match.end():].lstrip()
        if re.match(r'(kgm|kg-m|kgs)\b', unit_part):
            torque *= 9.80665
        elif re.search(r'\(kgm@\s*rpm\)', value):
            # Обнаруженные записи, уже представленные в Nm
            values_in_nm = {110, 115, 130, 145, 190}
            if torque not in values_in_nm:
                torque *= 9.80665
        rpm_match = re.search(
            r'(?:@|\bat\b|/)\s*(\d+(?:\.\d+)?)',
            value
        )
        if rpm_match:
            rpm = float(rpm_match.group(1))
        else:
            rpm_match = re.search(
                r"(\d+(?:\.\d+)?)\s*rpm",
                value
            )
            rpm = float(rpm_match.group(1)) if rpm_match else np.nan
        return torque, rpm

    # Разбиваем torque два числовых признака
    df[["torque", "max_torque_rpm"]] = pd.DataFrame(
        df["torque"].apply(parse_torque).tolist(),
        index=df.index
    ).astype(float)

    return df



def add_numeric_features(df, reference_year):
    df = df.copy()
    df["age"] = (reference_year - df["year"]).clip(lower=0)
    df["age_squared"] = df["age"] ** 2
    engine_liters = df["engine"].replace(0, np.nan) / 1000
    df["power_per_liter"] = df["max_power"] / engine_liters
    df["torque_per_liter"] = df["torque"] / engine_liters
    df["km_per_year"] = df["km_driven"] / (df["age"] + 1)
    return df



def add_categorical_features(df):
    df = df.copy()
    name = df["name"].str.lower()
    df["brand"] = df["name"].str.split().str[0]
    df["is_turbo"] = name.str.contains(r"\b(?:turbo|tsi|t-gdi|tjet)\b", regex=True, na=False).astype(int)
    df["is_sport"] = name.str.contains(r"\b(?:sport|sports|sportline)\b", regex=True, na=False).astype(int)
    df["name"] = df["name"].str.split().str[:2].str.join(" ")
    df["multiple_owners"] = df["owner"].isin(["Third Owner", "Fourth & Above Owner"]).astype(int)
    df["dealer_low_owners"] = (
        df["owner"].isin(["First Owner", "Second Owner"]) &
        (df["seller_type"] == "Trustmark Dealer")).astype(int)
    return df



def add_log_features(df):
    df = df.copy()
    for col in ["km_driven", "max_power", "engine", "torque"]:
        df[f"log_{col}"] = np.log1p(df[col])
    return df



@st.cache_data
def load_training_data():
    df = pd.read_csv(TRAIN_URL)
    df = df.drop_duplicates(subset=df.columns.drop("selling_price"), keep="first").reset_index(drop=True)
    df = normalize_car_features(df)
    medians = df.select_dtypes(include=np.number).median()
    df = df.fillna(medians)
    df[["engine", "seats"]] = df[["engine", "seats"]].astype(int)
    return df, medians.drop("selling_price", errors="ignore"), df["year"].max()


@st.cache_data
def load_test_data():
    _, medians, _ = load_training_data()
    df = normalize_car_features(pd.read_csv(TEST_URL))
    df = df.fillna(medians)
    df[["engine", "seats"]] = df[["engine", "seats"]].astype(int)
    return df


@st.cache_data
def calculate_phik(df):
    return df.phik_matrix()


@st.cache_resource
def load_model():
    with MODEL_PATH.open("rb") as file:
        obj = pickle.load(file)
    return obj if isinstance(obj, dict) else {"model": obj}


def preprocess(raw, medians, reference_year):
    missing = sorted(set(RAW_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError("Отсутствуют столбцы: " + ", ".join(missing))
    df = raw[RAW_COLUMNS].copy()
    for col in ["year", "km_driven", "seats"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["name", "fuel", "seller_type", "transmission", "owner"]:
        if df[col].isna().any():
            raise ValueError(f"Заполните пропуски в категориальном признаке {col}")
        df[col] = df[col].astype(str)
    df = normalize_car_features(df)
    df = df.fillna(pd.Series(medians))
    df[["engine", "seats"]] = df[["engine", "seats"]].astype(int)
    df = add_numeric_features(df, reference_year)
    df = add_categorical_features(df)
    df = add_log_features(df)
    return df


def show_plot(fig):
    st.pyplot(fig)
    plt.close(fig)


def eda_page():
    df, _, _ = load_training_data()
    st.header("Разведочный анализ данных")
    st.caption(f"Обучающая выборка после предобработки: {len(df)} автомобилей")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(df["selling_price"], ax=axes[0], bins=40)
    axes[0].set_title("Распределение цены")
    sns.histplot(np.log1p(df["selling_price"]), ax=axes[1], bins=40)
    axes[1].set_title("Распределение log(1 + цена)")
    fig.tight_layout()
    show_plot(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, title in zip(axes, ["year", "max_power"], ["Цена и год выпуска", "Цена и мощность"]):
        sns.scatterplot(data=df, x=col, y="selling_price", alpha=.35, ax=ax)
        ax.set_title(title)
    fig.tight_layout()
    show_plot(fig)
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Корреляция Пирсона")
    fig.tight_layout()
    show_plot(fig)
    st.subheader("Матрица корреляции Phik")
    if st.checkbox("Показать матрицу Phik", value=False):
        with st.spinner("Вычисление Phik..."):
            ph = calculate_phik(df)
        fig, ax = plt.subplots(figsize=(12, 12))
        sns.heatmap(ph, cmap="Blues", annot=True, fmt=".3f",  ax=ax)
        ax.set_title("Корреляция Phik")
        fig.tight_layout()
        show_plot(fig)


    st.subheader("Зависимость стоимости от категориальных признаков")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, col, title, xlabel in zip(
        axes, ["transmission", "owner"],
        ["Зависимость цены от типа коробки передач", "Зависимость цены от числа владельцев"],
        ["Тип коробки передач", "Категория владельца"]
    ):
        sns.boxplot(data=df, x=col, y="selling_price", ax=ax)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Стоимость (логарифмическая шкала)")
        ax.set_yscale("log")
        ax.tick_params(axis="x", labelrotation=30 if col == "owner" else 0)
    fig.tight_layout()
    show_plot(fig)


def prediction_page():
    st.header("Предсказание стоимости")
    st.write("Загрузите CSV в исходном формате датасета (до предобработки).")
    st.caption("Обязательные столбцы: " + ", ".join(RAW_COLUMNS))
    uploaded = st.file_uploader("CSV-файл", type=["csv"])
    if uploaded is None:
        return
    raw = pd.read_csv(uploaded)
    if raw.empty:
        st.warning("Файл не содержит объектов.")
        return
    st.dataframe(raw.head(10))
    if st.button("Предсказать стоимость", type="primary"):
        artifact = load_model()
        model = artifact["model"]
        if "medians" in artifact and "reference_year" in artifact:
            medians, reference_year = artifact["medians"], artifact["reference_year"]
        else:
            _, medians, reference_year = load_training_data()
        X = preprocess(raw, medians, reference_year)
        X = X.loc[:, list(model.feature_names_in_)]
        predictions = model.predict(X)
        result = raw.copy()
        result["predicted_price"] = predictions
        st.dataframe(result)
        st.download_button("Скачать прогнозы", result.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv")


def coefficients_page():
    st.header("Коэффициенты модели")
    model = load_model()["model"]
    pipeline = model.regressor_
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    weights = pd.DataFrame({"feature": names, "weight": np.ravel(pipeline.named_steps["ridge"].coef_)})
    weights["abs_weight"] = weights["weight"].abs()
    weights = weights.sort_values("abs_weight", ascending=False)
    count = st.slider("Количество признаков", 1, len(weights), min(20, len(weights)))
    top = weights.head(count).sort_values("weight")
    fig, ax = plt.subplots(figsize=(10, max(4, count * .32)))
    ax.barh(top["feature"], top["weight"], color=np.where(top["weight"] >= 0, "#2878b5", "#c44e52"))
    ax.axvline(0, color="black", linewidth=.8)
    ax.set_xlabel("Коэффициент Ridge")
    fig.tight_layout()
    show_plot(fig)
    st.caption("Коэффициенты относятся к log(1 + цена). Числовые признаки стандартизированы, бинарные и OHE - нет")
    st.dataframe(weights[["feature", "weight"]])


def main():
    st.set_page_config(page_title="Car Price Prediction", layout="wide")
    st.markdown("""
    <style>
        [data-testid="stSidebar"] p {
            font-size: 18px !important;
        }

        [data-testid="stSidebar"] label {
            font-size: 18px !important;
        }

        [data-testid="stSidebar"] h1 {
            font-size: 18px !important;
        }

        [data-testid="stSidebar"] h2 {
            font-size: 18px !important;
        }
    </style>
    """, unsafe_allow_html=True)
    st.title("Прогнозирование стоимости автомобилей")
    page = st.sidebar.radio("Раздел", ["EDA", "Предсказания", "Коэффициенты моделей"])
    try:
        {"EDA": eda_page, "Предсказания": prediction_page, "Коэффициенты моделей": coefficients_page}[page]()
    except Exception as exc:
        st.error(f"Не удалось выполнить операцию: {exc}")


if __name__ == "__main__":
    main()
