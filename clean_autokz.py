#!/usr/bin/env python3
"""Очистка данных о продажах автомобилей в Казахстане (январь-сентябрь 2019).

Запуск из командной строки:
    python clean_autokz.py autokz2019.csv autokz2019_clean.csv

Из Python / ноутбука:
    raw = pd.read_csv('autokz2019.csv', sep=';', decimal=',')
    df = clean_data(raw)
"""
import re
import sys

import numpy as np
import pandas as pd

# === CLEANING ===

# Столбцы без аналитической ценности (по заданию): Дилер, Тип платежа, Сегмент,
# Сегмент ЕПР (= «Сегментация Eng»), Локализация, Тип клиента, Модификация
DROP_COLUMNS = ['Наименование дилерского центра', 'Форма расчета', 'Сегмент',
                'Сегментация Eng', 'Локализация производства', 'Тип клиента', 'Модификация']

RENAME = {'Год': 'year', 'Месяц': 'month', 'Компания': 'company', 'Бренд': 'brand',
          'Модель': 'model', 'Год выпуска': 'production_year',
          'Страна-производитель': 'country', 'Вид топлива': 'fuel_type',
          'Объём двиг, л,': 'engine_volume', 'Коробка передач': 'transmission',
          'Тип привода': 'drive_type', 'Регион': 'region', 'Количество': 'quantity',
          'Цена, USD': 'price_usd', 'Продажа, USD': 'total_usd', 'Область': 'oblast',
          'Сегментация 2013': 'segment_2013', 'Класс 2013': 'class_2013'}

# Страны -> ISO 3166-1 alpha-3
COUNTRIES = {'Республика Казахстан': 'KAZ', 'Российская Федерация': 'RUS', 'Япония': 'JPN',
             'Турция': 'TUR', 'Таиланд': 'THA', 'США': 'USA', 'Германия': 'DEU', 'UK': 'GBR',
             'Китай': 'CHN', 'Узбекистан': 'UZB', 'Австрия': 'AUT', 'Швеция': 'SWE',
             'Корея': 'KOR', 'Нидерланды': 'NLD', 'Испания': 'ESP', 'Польша': 'POL',
             'Бельгия': 'BEL', 'Венгрия': 'HUN', 'Белоруссия': 'BLR'}

# Топливо: F - бензин, D - дизель, E - электро, HYB - гибрид
FUELS = {'бензин': 'F', 'дизель': 'D', 'электро': 'E', 'электричество': 'E', 'гибрид': 'HYB'}

# Привод. Бренд-названия полного привода (quattro, 4Motion) тоже сводим к 4WD.
# FWD/RWD сохраняем отдельно: так не теряется информация. 2WD оставлен для записей,
# где в источнике не указано, какая именно ось ведущая.
DRIVES = {**dict.fromkeys(['4wd', '4 wd', 'полный', 'awd', 'quattro', '4motion',
                           '4x4', '4х4'], '4WD'),   # вторая '4х4' - с кириллической «х»
          **dict.fromkeys(['ff', 'fwd', 'передний', 'передний (ff)'], 'FWD'),
          **dict.fromkeys(['rwd', 'задний'], 'RWD'),
          **dict.fromkeys(['2wd', '2 wd', '4x2', '4х2', '4х2.2'], '2WD')}

# Неявные дубликаты названий компаний (кириллица/латиница, опечатки, лишние слова)
COMPANIES = {'Mercur Autos': 'Mercur Auto',
             'Равон Моторс Казахстан': 'Ravon Motors Kazakhstan',
             'Ravon Motors Kazakstan': 'Ravon Motors Kazakhstan',
             'ММС Рус': 'MMC Rus', 'MMC RUS': 'MMC Rus',
             'Хино Моторс Казахстан': 'Hino Motors Kazakhstan',
             'Hino Motors': 'Hino Motors Kazakhstan',
             'Каспиан Моторс': 'Caspian Motors',
             'Автокапитал': 'Autokapital',
             'Автомир ГК': 'Автомир', 'Автомир-Центр': 'Автомир'}

MONTHS = dict(zip(['Январь', 'Февраль', 'Март', 'Апрель', 'Май', 'Июнь', 'Июль', 'Август',
                   'Сентябрь', 'Октябрь', 'Ноябрь', 'Декабрь'], range(1, 13)))

# Кириллические буквы, визуально совпадающие с латинскими (в данных они перемешаны)
LOOKALIKES = str.maketrans('АВЕКМНОРСТХ', 'ABEKMHOPCTX')


def normalize_transmission(value):
    """Сводит все обозначения коробки передач к 'Автомат' или 'Механика'."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip().upper().translate(LOOKALIKES)
    # Не коробка передач: пустышки, цифры без буквы, значения из соседнего столбца
    if re.fullmatch(r'\d*|#H/Д|4WD|TDI', text) or text.startswith('ПEPEД'):
        return np.nan
    # Механика: MT, 5MT, 6 MT, M/T, 5M, МКП, МКПП, «Мех.»
    if re.fullmatch(r'\d*\s*(MT|M/T|M)', text) or text.startswith(('MKП', 'MEX')):
        return 'Механика'
    # Остальное: AT, АКПП, CVT, DSG/DCT/PDK, AMT, Tiptronic, редуктор электромобиля
    return 'Автомат'


# Корректное положительное число: «1,6», «2», «0.5» (но не «0», «AT», «MT»)
POSITIVE_NUMBER = r'[1-9]\d*([.,]\d+)?|0[.,]\d*[1-9]\d*'


def fix_shifted_rows(df):
    """Возвращает на место значения в строках, где столбцы сдвинуты влево на один.

    Признак сдвига: в «Виде топлива» стоит число (это объём), а в «Объёме» - не число
    (там уже коробка передач). Так устроены 27 строк Renault Duster/Sandero:
    объём -> в топливе, коробка -> в объёме, а в «Коробке» дублируется привод.
    Топливо в таких строках не указано; для двигателей 1.6-2.0 л принимаем бензин.
    Строки UAZ 3741 с топливом «0» и нормальным объёмом 2,693 под правило не попадают.
    """
    fuel_is_number = df['fuel_type'].astype('string').str.fullmatch(POSITIVE_NUMBER).fillna(False).astype(bool)
    volume_is_number = df['engine_volume'].astype('string').str.fullmatch(POSITIVE_NUMBER).fillna(False).astype(bool)
    shifted = fuel_is_number & ~volume_is_number
    df.loc[shifted, 'transmission'] = df.loc[shifted, 'engine_volume']
    df.loc[shifted, 'engine_volume'] = df.loc[shifted, 'fuel_type']
    df.loc[shifted, 'fuel_type'] = 'бензин'
    return df


def clean_engine_volume(df):
    """Переводит объём двигателя в число (литры) и исправляет аномалии."""
    text = df['engine_volume'].astype('string').str.replace(',', '.', regex=False)
    # «400 Л.С.» (Jaguar I-Pace) и «88 KWH» (ANKAI) - мощность и ёмкость батареи электромобилей
    electric = text.str.contains(r'KWH|Л\.С', case=False, regex=True, na=False)
    # Берём первое число: так отбрасываются «L», «MPI», «GDI», «CRDI», «Turbo», «T», «G» и т. п.
    volume = pd.to_numeric(text.str.extract(r'(\d+(?:\.\d+)?)')[0], errors='coerce').astype(float)
    volume[electric | (volume == 0)] = np.nan
    df.loc[electric, 'fuel_type'] = 'электро'

    model = df['model'].str.strip().str.lower()
    # Niva: 2.7, 3.7 ... 26.7 - «протянутые» в Excel значения; настоящий объём 1.7 л
    volume[(df['brand'] == 'Chevrolet') & (model == 'niva')] = 1.7
    # Polo 8.7 л - та же ошибка, у Polo в данных 1.6 л
    volume[(df['brand'] == 'Volkswagen') & (model == 'polo') & (volume > 3)] = 1.6
    df['engine_volume'] = volume
    return df


def clean_data(raw_df, drop_duplicates=True):
    """Полный цикл очистки выгрузки о продажах автомобилей."""
    df = raw_df.dropna(how='all')
    # Дубликаты ищем ДО удаления столбцов: после него разные продажи стали бы неотличимы
    if drop_duplicates:
        df = df.drop_duplicates()
    df = df.drop(columns=DROP_COLUMNS).rename(columns=RENAME).copy()

    # Лишние пробелы и «#Н/Д» (ошибка Excel) в текстовых столбцах
    for column in df.columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            df[column] = df[column].str.strip().replace({'#Н/Д': np.nan})

    df['company'] = df['company'].replace(COMPANIES)

    df = fix_shifted_rows(df)
    df = clean_engine_volume(df)
    df['fuel_type'] = df['fuel_type'].str.lower().map(FUELS)
    df['transmission'] = df['transmission'].map(normalize_transmission)
    df['drive_type'] = df['drive_type'].str.lower().map(DRIVES)

    # Новая страна в будущих выгрузках не должна потеряться молча
    unknown = set(df['country'].dropna()) - set(COUNTRIES)
    assert not unknown, f'Добавьте коды стран: {unknown}'
    df['country'] = df['country'].map(COUNTRIES)

    # Каждое слово региона и области - с заглавной буквы
    for column in ['region', 'oblast']:
        df[column] = df[column].str.title()

    # Год выпуска приходит как '2 019' (с неразрывным пробелом)
    df['production_year'] = pd.to_numeric(
        df['production_year'].str.replace(r'\D', '', regex=True), errors='coerce').astype('Int64')

    for column in ['quantity', 'price_usd', 'total_usd']:
        df[column] = pd.to_numeric(df[column], errors='coerce')
    # Строки без количества имеют нулевую сумму: продажи не было
    df = df.dropna(subset=['quantity']).copy()
    df['quantity'] = df['quantity'].astype(int)
    # Аномалии не удаляем, а помечаем: возврат (-1) и оптовая сделка (10+ шт., например таксопарк)
    df['is_return'] = df['quantity'] < 0
    df['is_wholesale'] = df['quantity'] >= 10

    # Дата продажи: последний день месяца (у февраля - 28-е)
    sale_date = pd.to_datetime({'year': df['year'], 'month': df['month'].map(MONTHS), 'day': 1})
    df.insert(0, 'sale_date', sale_date + pd.offsets.MonthEnd(0))
    df = df.drop(columns=['year', 'month'])

    categories = ['fuel_type', 'transmission', 'drive_type', 'segment_2013', 'class_2013']
    df[categories] = df[categories].astype('category')
    return df.reset_index(drop=True)

# === CLI ===


if __name__ == '__main__':
    source = sys.argv[1] if len(sys.argv) > 1 else 'autokz2019.csv'
    target = sys.argv[2] if len(sys.argv) > 2 else 'autokz2019_clean.csv'
    raw = pd.read_csv(source, sep=';', decimal=',')   # ';' - разделитель, ',' - десятичный
    result = clean_data(raw)
    result.to_csv(target, index=False, encoding='utf-8-sig')
    print(f'Строк: {len(raw)} -> {len(result)}; столбцов: {len(result.columns)}; сохранено: {target}')
