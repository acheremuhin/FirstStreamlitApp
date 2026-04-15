import os
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st


# ============================================================
# Настройки страницы
# ============================================================
st.set_page_config(
    page_title="Прогноз цены недвижимости",
    page_icon="🏠",
    layout="centered"
)

st.title("Прогноз цены недвижимости")
st.write(
    "Введите дату продажи и значения признаков. "
    "Приложение автоматически выберет модель по году и рассчитает прогноз цены."
)


# ============================================================
# Константы
# ============================================================
MODELS_DIR = "models"
SUPPORTED_PROPERTY_TYPES = ["house", "unit"]


# ============================================================
# Служебные функции
# ============================================================
def get_available_years(models_dir: str) -> list[int]:
    """
    Возвращает список доступных лет по именам файлов вида 2007.joblib.
    """
    if not os.path.exists(models_dir):
        return []

    years = []
    for filename in os.listdir(models_dir):
        if filename.endswith(".joblib"):
            name_without_ext = filename.replace(".joblib", "")
            if name_without_ext.isdigit():
                years.append(int(name_without_ext))

    return sorted(years)


@st.cache_resource
def load_model(year: int):
    """
    Загружает модель для указанного года.
    Кэширование нужно, чтобы не читать файл заново при каждом действии пользователя.
    """
    model_path = os.path.join(MODELS_DIR, f"{year}.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Файл модели не найден: {model_path}")

    return joblib.load(model_path)


def build_input_dataframe(
    postcode: str,
    property_type: str,
    bedrooms: int
) -> pd.DataFrame:
    """
    Формирует входной DataFrame в том виде, в котором его ожидает модель.
    """
    return pd.DataFrame(
        {
            "postcode": [postcode],
            "propertyType": [property_type],
            "bedrooms": [bedrooms],
        }
    )


# ============================================================
# Проверка наличия моделей
# ============================================================
available_years = get_available_years(MODELS_DIR)

if not available_years:
    st.error(
        "В папке models не найдено ни одной модели. "
        "Проверьте, что рядом с app.py существует папка models "
        "и в ней лежат файлы вида 2007.joblib, 2008.joblib и т.д."
    )
    st.stop()


min_year = min(available_years)
max_year = max(available_years)


# ============================================================
# Форма ввода
# ============================================================
with st.form("prediction_form"):
    sale_date = st.date_input(
        "Дата продажи",
        value=datetime(min_year, 1, 1).date(),
        min_value=datetime(min_year, 1, 1).date(),
        max_value=datetime(max_year, 12, 31).date()
    )

    postcode = st.text_input(
        "Postcode",
        value="2607",
        help="Введите почтовый индекс в том формате, в котором он использовался при обучении."
    )

    property_type = st.selectbox(
        "Тип недвижимости",
        options=SUPPORTED_PROPERTY_TYPES,
        index=0
    )

    bedrooms = st.number_input(
        "Количество спален",
        min_value=0,
        max_value=20,
        value=3,
        step=1
    )

    submit_button = st.form_submit_button("Рассчитать прогноз")


# ============================================================
# Расчет прогноза
# ============================================================
if submit_button:
    try:
        selected_year = sale_date.year

        if selected_year not in available_years:
            st.error(
                f"Для {selected_year} года модель отсутствует. "
                f"Доступные годы: {', '.join(map(str, available_years))}"
            )
            st.stop()

        model = load_model(selected_year)

        X_new = build_input_dataframe(
            postcode=postcode.strip(),
            property_type=property_type,
            bedrooms=int(bedrooms)
        )

        prediction = model.predict(X_new)[0]

        st.subheader("Результат")
        st.write(f"Год выбранной модели: **{selected_year}**")
        st.success(f"Прогнозируемая цена: **{prediction:,.2f}**")

        with st.expander("Показать входные данные"):
            st.dataframe(X_new, use_container_width=True)

    except FileNotFoundError as e:
        st.error(str(e))

    except Exception as e:
        st.error("Произошла ошибка при построении прогноза.")
        st.exception(e)


# ============================================================
# Информационный блок
# ============================================================
with st.expander("Информация о доступных моделях"):
    st.write(f"Доступные годы моделей: {', '.join(map(str, available_years))}")
    st.write(f"Папка с моделями: `{MODELS_DIR}`")