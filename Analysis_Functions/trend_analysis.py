import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from scipy.stats import linregress, zscore

import pandas as pd
import numpy as np
from scipy.stats import zscore
from scipy.stats import linregress
import streamlit as st

def customer_product_trend_analysis(df):
    """
    Aktif müşteri-ürün çiftleri için trend analizi.
    - Sadece 1 aylık satış verisi olan çiftler ayrı listelenir ve son satış tarihleriyle birlikte gösterilir.
    - Hem uzun vadeli (ilk satıştan son satışa kadar) hem de son 24 ay için kısa vadeli trend hesaplanır ve sonuçlar tabloya eklenir.
    - Toplam kaç aylık satış olduğu da tabloya eklenir.
    """
    with st.expander("ℹ️ Hesaplama yöntemini görmek için tıklayın"):
        st.markdown("""
    **Trend Hesaplama Yöntemi:**

    - 2024 veya 2025 yıllarında en az 1 satışı olan **aktif müşteri-ürün çiftleri** bulunur.
    - Yalnızca **1 ay satış verisi** olanlar için trend hesaplanamaz.
    - Aylık periyotta her müşteri-ürün için **toplam satış miktarı** hesaplanır.
    - Trendin doğru hesaplanabilmesi için **logaritmik dönüşüm** uygulanır.
    - Her müşteri-ürün çifti için:
        - **Uzun vadeli** (tüm veri)
        - **Kısa vadeli** (son 24 ay)
        - **Eğilim (slope)** ve **volatilite (standart sapma)** hesaplanır.
    - Uzun vadeli slope ve volatilite değerleri **Z-score ile normalize** edilir.

    **Trend Sınıflandırma Kriterleri (Uzun Vadeli):**

    - Slope değeri küçükse ve volatilite düşükse → **Stable**
    - Slope yüksekse ve volatilite düşükse → **Increasing**
    - Slope negatifse ve volatilite düşükse → **Decreasing**
    - Diğer tüm durumlar → **Volatile**
    """)

    df_test3 = df.copy()

    # 1. 2024 veya 2025'te satışı olan müşteri-ürün çiftlerini bul
    mask_2024_2025 = df_test3[df_test3['Year'].isin([2024, 2025])]
    customer_product_pairs = mask_2024_2025[['CustomerName', 'ProductName']].drop_duplicates()

    # 2. Tüm yıllardan bu çiftlerin satışlarını al
    df_selected = df_test3.merge(customer_product_pairs, on=['CustomerName', 'ProductName'], how='inner')
    df_selected.sort_values(by="Date", ascending=True, inplace=True)
    df_selected['YearMonth'] = df_selected['Date'].dt.to_period('M').astype(str)

    # 3. Aylık satışları grupla
    monthly_sales = (
        df_selected
        .groupby(['YearMonth', 'CustomerCode', 'Product_Code'])
        .agg(Sale_Amount=('Sale_Amount', 'sum'))
        .reset_index()
    )
    monthly_sales['YearMonth'] = pd.to_datetime(monthly_sales['YearMonth'])
    monthly_sales['Sale_Amount_Log'] = np.log(monthly_sales['Sale_Amount'].replace(0, 1e-5))
    monthly_sales['Year'] = monthly_sales['YearMonth'].dt.year
    monthly_sales['Month'] = monthly_sales['YearMonth'].dt.month 
    monthly_sales.sort_values(by="YearMonth", ascending=True, inplace=True)
    name_map = df_selected[['CustomerCode', 'Product_Code', 'CustomerName', 'ProductName']].drop_duplicates()

    # 4. Yeterli verisi olan çiftleri ayır, sadece 1 aylık verisi olanları ayrı listele
    cleaned_data = []
    one_month_pairs = []
    for (customer_code, product_code), group in monthly_sales.groupby(['CustomerCode', 'Product_Code']):
        df_filtered = group.copy()
        if df_filtered.empty:
            continue
        if len(df_filtered) == 1:
            last_sale = df_filtered['YearMonth'].max()
            if last_sale.year not in [2024, 2025]:
                continue
            name_row = name_map[
                (name_map['CustomerCode'] == customer_code) &
                (name_map['Product_Code'] == product_code)
            ].iloc[0]
            one_month_pairs.append({
                "CustomerCode": customer_code,
                "Product_Code": product_code,
                "CustomerName": name_row['CustomerName'],
                "ProductName": name_row['ProductName'],
                "Last_Sale_Date": last_sale
            })
            continue
        if df_filtered['YearMonth'].max().year not in [2024, 2025]:
            continue
        df_filtered['CustomerCode'] = customer_code
        df_filtered['Product_Code'] = product_code
        cleaned_data.append(df_filtered)

    if not cleaned_data:
        st.warning("Yeterli temiz müşteri-ürün çifti bulunamadı.")
        if one_month_pairs:
            st.warning("Aşağıdaki müşteri-ürün çiftlerinde sadece 1 aylık satış verisi bulunduğu için trend hesaplanamaz:")
            st.dataframe(pd.DataFrame(one_month_pairs))
        return

    df_cleaned = pd.concat(cleaned_data, ignore_index=True)

    # 5. Uzun ve kısa vadeli trend ve volatilite hesapla
    trend_results = []
    for (customer_code, product_code), df_p in df_cleaned.groupby(['CustomerCode', 'Product_Code']):
        df_p_sorted = df_p.sort_values('YearMonth').copy()
        df_p_sorted['Month_Index'] = np.arange(len(df_p_sorted))
        df_p_sorted['Sale_Amount'] = df_p_sorted['Sale_Amount'].fillna(0)
        df_p_sorted.loc[df_p_sorted['Sale_Amount'] <= 0, 'Sale_Amount'] = 1e-5
        df_p_sorted['Sale_Amount_Log'] = np.log(df_p_sorted['Sale_Amount'])

        # Uzun vadeli trend (ilk satıştan son satışa kadar)
        if len(df_p_sorted) > 1:
            slope_long, _, _, _, _ = linregress(df_p_sorted['Month_Index'], df_p_sorted['Sale_Amount_Log'])
            std_long = df_p_sorted['Sale_Amount_Log'].std()
        else:
            slope_long, std_long = np.nan, np.nan

        # Kısa vadeli trend (son 24 ay)
        last_month = df_p_sorted['YearMonth'].max()
        min_month = last_month - pd.DateOffset(months=23)
        df_short = df_p_sorted[df_p_sorted['YearMonth'] >= min_month].copy()
        if len(df_short) > 1:
            df_short['Short_Month_Index'] = np.arange(len(df_short))
            slope_short, _, _, _, _ = linregress(df_short['Short_Month_Index'], df_short['Sale_Amount_Log'])
            std_short = df_short['Sale_Amount_Log'].std()
        else:
            slope_short, std_short = np.nan, np.nan

        total_months = len(df_p_sorted)

        trend_results.append({
            'CustomerCode': customer_code,
            'Product_Code': product_code,
            'Long_Term_Slope': slope_long,
            'Long_Term_Volatility': std_long,
            'Short_Term_Slope': slope_short,
            'Short_Term_Volatility': std_short,
            'Total_Month_Count': total_months
        })

    trend_df = pd.DataFrame(trend_results)
    if trend_df.empty:
        st.warning("Yeterli veri bulunamadığı için trend hesaplanamaz.")
        if one_month_pairs:
            st.warning("Aşağıdaki müşteri-ürün çiftlerinde sadece 1 aylık satış verisi bulunduğu için trend hesaplanamaz:")
            st.dataframe(pd.DataFrame(one_month_pairs))
        return
    trend_df = trend_df.merge(name_map, on=['CustomerCode', 'Product_Code'], how='left')

    # 6. Z-score ile normalize et (uzun vadeli trend için)
    trend_df["Long_Term_Slope_Z"] = zscore(trend_df["Long_Term_Slope"])
    trend_df["Long_Term_Volatility_Z"] = zscore(trend_df["Long_Term_Volatility"])

    # 7. Trend sınıflandır (uzun vadeli trend için)
    def classify_trend(row):
        if pd.isna(row["Long_Term_Slope_Z"]) or pd.isna(row["Long_Term_Volatility_Z"]):
            return "Yeterli veri yok"
        if -0.5 <= row["Long_Term_Slope_Z"] <= 0.5 and row["Long_Term_Volatility_Z"] < 0.5:
            return "Stable"
        elif row["Long_Term_Slope_Z"] > 1 and row["Long_Term_Volatility_Z"] < 1:
            return "Increasing"
        elif row["Long_Term_Slope_Z"] < -1 and row["Long_Term_Volatility_Z"] < 1:
            return "Decreasing"
        else:
            return "Volatile"

    trend_df["Long_Term_Trend_Type"] = trend_df.apply(classify_trend, axis=1)

    # 8. Kısa vadeli trend sınıflandırması
    def classify_short_trend(row):
        if pd.isna(row["Short_Term_Slope"]) or pd.isna(row["Short_Term_Volatility"]):
            return "Yeterli veri yok"
        if abs(row["Short_Term_Slope"]) < 0.01 and row["Short_Term_Volatility"] < 0.5:
            return "Stable"
        elif row["Short_Term_Slope"] > 0.01 and row["Short_Term_Volatility"] < 1:
            return "Increasing"
        elif row["Short_Term_Slope"] < -0.01 and row["Short_Term_Volatility"] < 1:
            return "Decreasing"
        else:
            return "Volatile"

    trend_df["Short_Term_Trend_Type"] = trend_df.apply(classify_short_trend, axis=1)
    trend_df = trend_df.sort_values(by='Long_Term_Slope', ascending=False)

    # 9. Son satış tarihi ekle
    last_sale_dates = (
      monthly_sales
      .groupby(['CustomerCode', 'Product_Code'])['YearMonth']
      .max()
      .reset_index()
      .rename(columns={'YearMonth': 'Last_Sale_Date'})
    )
    trend_df = trend_df.merge(last_sale_dates, on=['CustomerCode', 'Product_Code'], how='left')

    # 10. Görüntüleme ve çıktı
    trend_df2 = trend_df.drop(
        columns=["Long_Term_Slope", "Long_Term_Volatility", "Long_Term_Slope_Z", "Long_Term_Volatility_Z",
                 "Short_Term_Slope", "Short_Term_Volatility","Total_Month_Count"],
        errors='ignore'
    )
    st.markdown(
    "<h1 style='font-size: 24px; color: #000;'>📈 Müşteri-Ürün Bazında Trend Sınıflandırması (Uzun ve Kısa Vadeli)</h1>",
    unsafe_allow_html=True
    )
    st.markdown("Bu analiz kapsamında aktif satış yapan müşteri-ürün çiftleri için uzun ve kısa vadeli trendler hesaplanmıştır. Uzun süreli trend hesabında ilgili müşteri-ürün çiftine ait tüm satışlar dahil edilmişken, kısa süreli trend hesaplamasında son 2 yıla ait satış verileri esas alınmıştır.")
    trend_df2.rename(columns={
        'CustomerCode': 'Müşteri Kodu',
        'Product_Code': 'Ürün Kodu',
        'CustomerName': 'Müşteri Adı',
        'ProductName': 'Ürün Adı',
        'Long_Term_Trend_Type': 'Uzun Dönem Trend Tipi',
        'Short_Term_Trend_Type': 'Kısa Dönem Trend Tipi',
        'Last_Sale_Date': 'Son Satış Tarihi'
    }, inplace=True)
    def highlight_decreasing(val):
        if str(val).lower() == "decreasing" or str(val).lower() == "azalan":
            return "background-color: #ffb3b3"
        return ""

    styler = trend_df2.style.applymap(
        highlight_decreasing, 
        subset=['Uzun Dönem Trend Tipi', 'Kısa Dönem Trend Tipi']
    )
    st.write(styler)  # Burada st.dataframe(styler) değil st.write(styler) kullanılır!
    #st.dataframe(trend_df2)

    # Sadece 1 aylık verisi olan çiftler için uyarı tablosu
    if one_month_pairs:
        st.warning("Aşağıdaki müşteri-ürün çiftlerinde sadece 1 aylık satış verisi bulunduğu için trend hesaplanamaz:")
        one_month_pairs_df = pd.DataFrame(one_month_pairs)
        one_month_pairs_df.rename(columns={
            'CustomerCode': 'Müşteri Kodu',
            'Product_Code': 'Ürün Kodu',
            'CustomerName': 'Müşteri Adı',
            'ProductName': 'Ürün Adı',
            'Last_Sale_Date': 'Son Satış Tarihi'
        }, inplace=True)
        st.dataframe(one_month_pairs_df)

    trend_df.drop(columns=["Long_Term_Slope", "Long_Term_Volatility", "Long_Term_Slope_Z", "Long_Term_Volatility_Z"],inplace=True)
    trend_df.rename(columns={"Short_Term_Slope":"Slope", "Short_Term_Volatility":"Volatility"}, inplace=True)
    trend_df2.rename(columns={
    'Müşteri Kodu': 'CustomerCode',
    'Ürün Kodu': 'Product_Code',
    'Müşteri Adı': 'CustomerName',
    'Ürün Adı': 'ProductName',
    'Uzun Dönem Trend Tipi': 'Long_Term_Trend_Type',
    'Kısa Dönem Trend Tipi': 'Short_Term_Trend_Type',
    'Son Satış Tarihi': 'Last_Sale_Date'
    }, inplace=True)
    
    return trend_df2 ,trend_df

def product_trend_analysis(df_test):
    """
    Ürün bazında trend analizi:
    - Sadece 1 aylık satışı olan ürünler ayrı listelenir ve ürün adı ile son satış tarihi gösterilir.
    - Diğer ürünler için uzun vadeli (tüm satışlar) ve kısa vadeli (son 24 ay) trend hesaplanır ve tabloya eklenir.
    """
    cleaned_data = []
    one_month_products = []
    name_map = df_test[['Product_Code', 'ProductName']].drop_duplicates()
    df_test['Date'] = pd.to_datetime(df_test['Date'])

    # Her ürün için analiz
    for product_code, group in df_test.groupby('Product_Code'):
        group = group.copy()
        df_grouped = group.groupby('Date')['Sale_Amount'].sum().reset_index()
        if df_grouped.empty:
            continue
        if len(df_grouped) == 1:
            last_sale = df_grouped['Date'].max()
            # SADECE 2024 veya 2025'te satışı olanları al
            if last_sale.year not in [2024, 2025]:
                continue
            name_row = name_map[name_map['Product_Code'] == product_code].iloc[0]
            one_month_products.append({
                "Product_Code": product_code,
                "ProductName": name_row['ProductName'],
                "Last_Sale_Date": last_sale
            })
            continue

        # Sadece 2023 ve sonrası satışları olan ürünler
        if df_grouped['Date'].max().year not in [2024, 2025]:
            continue

        group['Product_Code'] = product_code
        cleaned_data.append(group)

    if not cleaned_data:
        st.warning("Yeterli veri yok.")
        if one_month_products:
            st.warning("Aşağıdaki ürünlerde sadece 1 aylık satış verisi bulunduğu için trend hesaplanamaz:")
            st.dataframe(pd.DataFrame(one_month_products))
        return

    df_cleaned = pd.concat(cleaned_data, ignore_index=True)

    # Trend hesaplama
    trend_results = []
    for product_code, df_p in df_cleaned.groupby('Product_Code'):
        df_p_sorted = df_p.sort_values('Date').copy()
        df_p_sorted['Month_Index'] = np.arange(len(df_p_sorted))
        df_p_sorted['Sale_Amount'] = df_p_sorted['Sale_Amount'].fillna(0)
        df_p_sorted.loc[df_p_sorted['Sale_Amount'] <= 0, 'Sale_Amount'] = 1e-5
        df_p_sorted['Sale_Amount_Log'] = np.log(df_p_sorted['Sale_Amount'])

        # Uzun vadeli trend (tüm satışlar)
        if len(df_p_sorted) > 1:
            slope_long, _, _, _, _ = linregress(df_p_sorted['Month_Index'], df_p_sorted['Sale_Amount_Log'])
            std_long = df_p_sorted['Sale_Amount_Log'].std()
        else:
            slope_long, std_long = np.nan, np.nan

        # Kısa vadeli trend (son 24 ay)
        last_month = df_p_sorted['Date'].max()
        min_month = last_month - pd.DateOffset(months=23)
        df_short = df_p_sorted[df_p_sorted['Date'] >= min_month].copy()
        if len(df_short) > 1:
            df_short['Short_Month_Index'] = np.arange(len(df_short))
            slope_short, _, _, _, _ = linregress(df_short['Short_Month_Index'], df_short['Sale_Amount_Log'])
            std_short = df_short['Sale_Amount_Log'].std()
        else:
            slope_short, std_short = np.nan, np.nan

        trend_results.append({
            'Product_Code': product_code,
            'Long_Term_Slope': slope_long,
            'Long_Term_Volatility': std_long,
            'Short_Term_Slope': slope_short,
            'Short_Term_Volatility': std_short
        })

    trend_df = pd.DataFrame(trend_results)
    trend_df = trend_df.merge(name_map, on='Product_Code', how='left')

    # Z-score ile normalize et (uzun vadeli trend için)
    trend_df["Long_Term_Slope_Z"] = zscore(trend_df["Long_Term_Slope"])
    trend_df["Long_Term_Volatility_Z"] = zscore(trend_df["Long_Term_Volatility"])

    # Uzun vadeli trend sınıflandırması
    def classify_long_trend(row):
        if pd.isna(row["Long_Term_Slope_Z"]) or pd.isna(row["Long_Term_Volatility_Z"]):
            return "Yeterli veri yok"
        if -0.5 <= row["Long_Term_Slope_Z"] <= 0.5 and row["Long_Term_Volatility_Z"] < 0.5:
            return "Stable"
        elif row["Long_Term_Slope_Z"] > 1 and row["Long_Term_Volatility_Z"] < 1:
            return "Decreasing"
        elif row["Long_Term_Slope_Z"] < -1 and row["Long_Term_Volatility_Z"] < 1:
            return "Increasing"
        else:
            return "Volatile"

    trend_df["Long_Term_Trend_Type"] = trend_df.apply(classify_long_trend, axis=1)

    # Kısa vadeli trend sınıflandırması
    def classify_short_trend(row):
        if pd.isna(row["Short_Term_Slope"]) or pd.isna(row["Short_Term_Volatility"]):
            return "Yeterli veri yok"
        if abs(row["Short_Term_Slope"]) < 0.01 and row["Short_Term_Volatility"] < 0.5:
            return "Stable"
        elif row["Short_Term_Slope"] > 0.01 and row["Short_Term_Volatility"] < 1:
            return "Decreasing"
        elif row["Short_Term_Slope"] < -0.01 and row["Short_Term_Volatility"] < 1:
            return "Increasing"
        else:
            return "Volatile"

    trend_df["Short_Term_Trend_Type"] = trend_df.apply(classify_short_trend, axis=1)

    # Son satış tarihi ekle
    last_sale_dates = (
        df_cleaned.groupby('Product_Code')['Date']
        .max()
        .reset_index()
        .rename(columns={'Date': 'Last_Sale_Date'})
    )
    trend_df = trend_df.merge(last_sale_dates, on='Product_Code', how='left')
    trend_df['Last_Sale_Date'] = trend_df['Last_Sale_Date'].dt.strftime('%Y-%m-%d')

    # Türkçe başlıklar
    rename_dict = {
        'Product_Code': 'Ürün Kodu',
        'ProductName': 'Ürün Adı',
        'Long_Term_Trend_Type': 'Uzun Dönem Trend Tipi',
        'Short_Term_Trend_Type': 'Kısa Dönem Trend Tipi',
        'Last_Sale_Date': 'Son Satış Tarihi'
    }
    display_cols = [
        'Product_Code', 'ProductName',
        'Long_Term_Trend_Type', 'Short_Term_Trend_Type', 'Last_Sale_Date'
    ]
    df_display = trend_df[display_cols].rename(columns=rename_dict)

    # Hücre bazında kırmızıya boyama (Pandas Styler)
    def highlight_decreasing(val):
        if str(val).lower() == "decreasing" or str(val).lower() == "azalan":
            return "background-color: #ffb3b3"
        return ""

    styler = df_display.style.applymap(
        highlight_decreasing, 
        subset=['Uzun Dönem Trend Tipi', 'Kısa Dönem Trend Tipi']
    )

    st.markdown(
        "<h1 style='font-size: 24px; color: #000;'>📈 Ürün Bazında Trend Sınıflandırması (Uzun ve Kısa Vadeli)</h1>",
        unsafe_allow_html=True
    )
    st.markdown("Bu analiz kapsamında aktif satış yapan ürünler için uzun ve kısa vadeli trendler hesaplanmıştır. Uzun süreli trend hesabında ilgili ürünlere ait tüm satışlar dahil edilmişken, kısa süreli trend hesaplamasında son 2 yıla ait satış verileri esas alınmıştır.")
    st.write(styler)  # Burada st.dataframe(styler) değil st.write(styler) kullanılır!

    # Sadece 1 aylık satışı olan ürünler için uyarı tablosu
    rename_one_month = {
        'Product_Code': 'Ürün Kodu',
        'ProductName': 'Ürün Adı',
        'Last_Sale_Date': 'Son Satış Tarihi'
    }
    if one_month_products:
        st.warning("Aşağıdaki ürünlerde sadece 1 aylık satış verisi bulunduğu için trend hesaplanamaz:")
        df_one_month = pd.DataFrame(one_month_products)
        df_one_month['Last_Sale_Date'] = pd.to_datetime(df_one_month['Last_Sale_Date']).dt.strftime('%Y-%m-%d')
        st.dataframe(df_one_month.rename(columns=rename_one_month))

    return trend_df 


def customer_trend_analysis(df_test):
    """
    Performs trend analysis on customer sales data over time and classifies customers based on their sales trends.
    This function groups the input DataFrame by customer and time (year, month), aggregates sales data, 
    and calculates the total revenue ("Toplam Ciro") for each customer per month. It then cleans the data 
    to include only customers with sufficient and recent sales history, computes the trend (slope) and 
    volatility (standard deviation) of the log-transformed total revenue over time for each customer, 
    and classifies customers into trend categories ("Stable", "Increasing", "Decreasing", "Volatile") 
    using Z-scores. The results are displayed in a Streamlit dataframe and returned as a DataFrame.
    Parameters
    ----------
    df_test : pandas.DataFrame
        Input DataFrame containing customer sales data. Must include at least the following columns:
        - 'CustomerCode': Unique identifier for each customer.
        - 'Year': Year of the sale.
        - 'Month': Month of the sale.
        - 'Sale_Amount': Quantity sold.
        - 'Unit_Price(TL)': Unit price in Turkish Lira.
        - 'Date': Date of the sale (datetime).
        Optionally, may include 'Order_Date' and other columns.
    Returns
    -------
    trend_df_customer : pandas.DataFrame
        DataFrame containing customer trend classification with the following columns:
        - 'CustomerCode': Customer identifier.
        - 'Trend_Type': Trend classification ('Stable', 'Increasing', 'Decreasing', 'Volatile').
        - 'Last_Sale_Date': Date of the last sale for each customer (YYYY-MM-DD format).
        - Additional columns: 'Slope', 'Volatility', 'Slope_Z', 'Volatility_Z' (not displayed).
    Notes
    -----
    - Displays a warning in Streamlit if there is insufficient clean customer data.
    - The function uses log transformation and linear regression to determine sales trends.
    - Trend classification is based on Z-scores of slope and volatility.
    - The function displays the results in a Streamlit dataframe and returns the full result DataFrame.
    """
    group_cols = ['CustomerCode', 'Year', 'Month']
    agg_dict = {'Sale_Amount': 'sum'}

    # Diğer sütunları ilk değer olarak ekle
    for col in df_test.columns:
        if col not in group_cols + ['Sale_Amount']:
            agg_dict[col] = 'first'

    # Müşteri-Yıl-Ay bazında veriyi grupla
    df_grouped = (
        df_test
        .groupby(group_cols, as_index=False)
        .agg(agg_dict)
    )

    df_grouped.sort_values(by="Date", ascending=True, inplace=True)

    # Order_Date yoksa oluştur
    if "Order_Date" not in df_grouped.columns:
        df_grouped["Order_Date"] = pd.to_datetime(
            df_grouped['Year'].astype(str) + '-' + df_grouped['Month'].astype(str).str.zfill(2) + '-01'
        )

    # Toplam ciro hesapla
    df_grouped['Toplam_Ciro'] = df_grouped['Unit_Price(TL)'] * df_grouped['Sale_Amount']

    # Müşteri adı eşleştirme için map
    name_map = df_grouped[['CustomerCode', 'CustomerName']].drop_duplicates()

    # Son satış tarihini bul
    last_sale_dates = (
        df_grouped.groupby('CustomerCode')['Date']
        .max()
        .reset_index()
        .rename(columns={'Date': 'Last_Sale_Date'})
    )

    # Sadece 1 aylık satışı olan müşterileri ayır
    one_month_customers = []
    cleaned_data = []
    for customer_code, group in df_grouped.groupby('CustomerCode'):
        df_filtered = group[group['Date'] >= '2013-01-01'].copy()
        if df_filtered.empty:
            continue
        if len(df_filtered) == 1:
            last_sale = df_filtered['Date'].max()
            # SADECE 2024 veya 2025'te satışı olanları al
            if last_sale.year not in [2024, 2025]:
                continue
            name_row = name_map[name_map['CustomerCode'] == customer_code].iloc[0]
            one_month_customers.append({
                    "CustomerCode": customer_code,
                    "CustomerName": name_row['CustomerName'],
                    "Last_Sale_Date": last_sale
            })
            continue
        if df_filtered['Date'].max().year not in [2024, 2025]:
            continue
        df_filtered['CustomerCode'] = customer_code
        cleaned_data.append(df_filtered)

    if not cleaned_data:
        st.warning("Yeterli temiz müşteri verisi bulunamadı.")
        if one_month_customers:
            st.warning("Aşağıdaki müşterilerde sadece 1 aylık satış verisi bulunduğu için trend hesaplanamaz:")
            st.dataframe(pd.DataFrame(one_month_customers))
        return

    df_cleaned = pd.concat(cleaned_data, ignore_index=True)

    # Her müşteri için uzun ve kısa vadeli trend ve volatilite hesapla
    trend_results = []
    for customer_code, df_p in df_cleaned.groupby('CustomerCode'):
        df_p_sorted = df_p.sort_values('Date').copy()
        df_p_sorted['Month_Index'] = np.arange(len(df_p_sorted))
        df_p_sorted['Toplam_Ciro'] = pd.to_numeric(df_p_sorted['Toplam_Ciro'], errors='coerce').fillna(0)
        df_p_sorted.loc[df_p_sorted['Toplam_Ciro'] <= 0, 'Toplam_Ciro'] = 1e-5
        df_p_sorted['Toplam_Ciro_Log'] = np.log(df_p_sorted['Toplam_Ciro'])
        df_p_sorted = df_p_sorted.dropna(subset=['Month_Index', 'Toplam_Ciro_Log'])

        # Uzun vadeli trend (tüm veriler)
        if len(df_p_sorted) > 1:
            slope_long, _, _, _, _ = linregress(df_p_sorted['Month_Index'], df_p_sorted['Toplam_Ciro_Log'])
            std_long = df_p_sorted['Toplam_Ciro_Log'].std()
        else:
            slope_long, std_long = np.nan, np.nan

        # Kısa vadeli trend (son 24 ay)
        last_month = df_p_sorted['Date'].max()
        min_month = last_month - pd.DateOffset(months=23)
        df_short = df_p_sorted[df_p_sorted['Date'] >= min_month].copy()
        if len(df_short) > 1:
            df_short['Short_Month_Index'] = np.arange(len(df_short))
            slope_short, _, _, _, _ = linregress(df_short['Short_Month_Index'], df_short['Toplam_Ciro_Log'])
            std_short = df_short['Toplam_Ciro_Log'].std()
        else:
            slope_short, std_short = np.nan, np.nan

        trend_results.append({
            'CustomerCode': customer_code,
            'Long_Term_Slope': slope_long,
            'Long_Term_Volatility': std_long,
            'Short_Term_Slope': slope_short,
            'Short_Term_Volatility': std_short
        })

    trend_df_customer = pd.DataFrame(trend_results)
    trend_df_customer = trend_df_customer.merge(name_map, on='CustomerCode', how='left')
    trend_df_customer = trend_df_customer.merge(last_sale_dates, on='CustomerCode', how='left')
    trend_df_customer['Last_Sale_Date'] = trend_df_customer['Last_Sale_Date'].dt.strftime('%Y-%m-%d')

    # Z-score ile eğim ve volatiliteyi normalize et (uzun vadeli trend için)
    trend_df_customer["Long_Term_Slope_Z"] = zscore(trend_df_customer["Long_Term_Slope"])
    trend_df_customer["Long_Term_Volatility_Z"] = zscore(trend_df_customer["Long_Term_Volatility"])

    # Uzun vadeli trend tipini sınıflandır
    def classify_trend(row):
        if -0.5 <= row["Long_Term_Slope_Z"] <= 0.5 and row["Long_Term_Volatility_Z"] < 0.5:
            return "Stable"
        elif row["Long_Term_Slope_Z"] > 1 and row["Long_Term_Volatility_Z"] < 1:
            return "Increasing"
        elif row["Long_Term_Slope_Z"] < -1 and row["Long_Term_Volatility_Z"] < 1:
            return "Decreasing"
        else:
            return "Volatile"

    trend_df_customer["Long_Term_Trend_Type"] = trend_df_customer.apply(classify_trend, axis=1)

    # Kısa vadeli trend tipini sınıflandır
    def classify_short_trend(row):
        if pd.isna(row["Short_Term_Slope"]) or pd.isna(row["Short_Term_Volatility"]):
            return "Yeterli veri yok"
        if abs(row["Short_Term_Slope"]) < 0.01 and row["Short_Term_Volatility"] < 0.5:
            return "Stable"
        elif row["Short_Term_Slope"] > 0.01 and row["Short_Term_Volatility"] < 1:
            return "Increasing"
        elif row["Short_Term_Slope"] < -0.01 and row["Short_Term_Volatility"] < 1:
            return "Decreasing"
        else:
            return "Volatile"

    trend_df_customer["Short_Term_Trend_Type"] = trend_df_customer.apply(classify_short_trend, axis=1)

    # Sonuç tablosunu hazırla ve göster
    display_cols = [
        'Müşteri Kodu', 'Müşteri Adı', 'Uzun Dönem Trend Tipi', 'Kısa Dönem Trend Tipi', 'Son Satış Tarihi'
    ]
    st.markdown(
    "<h1 style='font-size: 24px; color: #000;'>📈 Müşteri Trend Sınıflandırması (Uzun ve Kısa Vadeli)</h1>",
    unsafe_allow_html=True
    )
    st.markdown("Bu analizde toplam ciro bazında hem uzun vadeli (tüm satışlar) hem de kısa vadeli (son 24 ay) trendler hesaplanmıştır.")
    trend_df_customer.rename(columns={
        'CustomerCode': 'Müşteri Kodu',
        'CustomerName': 'Müşteri Adı',
        'Long_Term_Trend_Type': 'Uzun Dönem Trend Tipi',
        'Short_Term_Trend_Type': 'Kısa Dönem Trend Tipi',
        'Last_Sale_Date': 'Son Satış Tarihi'
    },inplace=True)
    def highlight_decreasing(val):
        if str(val).lower() == "decreasing" or str(val).lower() == "azalan":
            return "background-color: #ffb3b3"
        return ""
    trend_df_display = trend_df_customer[display_cols]
    styler = trend_df_display.style.applymap(
        highlight_decreasing, 
        subset=['Uzun Dönem Trend Tipi', 'Kısa Dönem Trend Tipi']
    )
    st.write(styler) 
    #st.dataframe(trend_df_customer[display_cols].sort_values(by='Uzun Dönem Trend Tipi'))

    # Sadece 1 aylık satışı olan müşteriler için uyarı tablosu
    if one_month_customers:
        st.warning("Aşağıdaki müşterilerde sadece 1 aylık satış verisi bulunduğu için trend hesaplanamaz:")
        df_one_month = pd.DataFrame(one_month_customers)
        df_one_month['Last_Sale_Date'] = df_one_month['Last_Sale_Date'].dt.strftime('%Y-%m-%d')
        df_one_month.rename(columns={
            'CustomerCode': 'Müşteri Kodu',
            'CustomerName': 'Müşteri Adı',
            'Last_Sale_Date': 'Son Satış Tarihi'
        },inplace=True)
        st.dataframe(df_one_month)

    return trend_df_customer
def customer_product_segmentation(trend_df_customer_product):
    """
    Segments customer-product pairs based on sales trends and visualizes the results using Streamlit.
    This function analyzes the trend data for each customer-product pair, segments them into various categories
    (such as growing, declining, stable, volatile, etc.) based on dynamic thresholds for slope and volatility,
    and displays the results as bar plots and data tables in a Streamlit app.
    Parameters:
        trend_df_customer_product (pd.DataFrame): 
            DataFrame containing trend analysis results for customer-product pairs.
            Expected columns include:
                - "CustomerCode": Unique identifier for the customer.
                - "CustomerName": Name of the customer.
                - "Product_Code": Unique identifier for the product.
                - "ProductName": Name of the product.
                - "Last_Sale_Date": Date of the last sale (string or datetime).
                - "Slope": Trend slope value for the customer-product pair.
                - "Volatility": Volatility value for the customer-product pair.
    Returns:
        None. The function outputs visualizations and tables directly to the Streamlit interface.
    """
    st.markdown(
        "<h1 style='font-size: 24px; color: #d32f2f;'>TREND SEGMENTASYONU </h1>",
        unsafe_allow_html=True
    )
    # Segment açıklamaları
    segment_descriptions = {
        " Büyüyen ve İstikrarlı": "🟢Büyüyen ve İstikrarlı : Satışları düzenli ve düşük riskle artan müşteri-ürün çiftleridir. Bu segmentte yer alan ürünler, müşteri bazında sürdürülebilir büyüme gösteriyor. Talep artışı istikrarlı, dalgalanma düşük.	Üretim planlamasında öncelik verilmeli, bu ürünler için kampanya veya stok önceliği tanınmalı.",
        " Riskli ama Popüler": "🟠Satışları artıyor ama yüksek dalgalanma gösteriyor.Talep artışı var ama düzenli değil. Belirli dönemlerde çok satıp sonra düşebiliyor. Risk barındırıyor.	Talep tahmini ve stok yönetimi dikkatli yapılmalı. Promosyonlar ve özel gün satışları göz önünde bulundurulmalı.",
        " Sabit ve Güvenilir": "🔵Ne artıyor ne azalıyor, istikrarlı ama durağan.Uzun vadede güvenilir ürünler, büyük satış artışı beklenmese de istikrarlı katkı sağlar.	Mevcut durum korunmalı, düşük maliyetli destekleyici promosyonlarla verimliliği artırılabilir.",
        " Churn Adayları": "🟡Satışları düşen ama dalgalanması düşük müşteri-ürün çiftleridir. Talep azalıyor, müşteri yavaş yavaş ürünü terk ediyor. Panik yok ama dikkat edilmeli.	Ürün revizyonu, ambalaj değişikliği veya müşteri özel kampanyaları planlanabilir.",
        " Müdahale Gereken Müşteri- Ürün Çiftleri": "🔴Bu segmentte yer alan müşteri-ürün çiftlerinde satış trendi belirgin şekilde düşüş gösterirken, aynı zamanda dönemsel dalgalanmalar (volatilite) da yüksektir. Yani hem azalan bir eğilim hem de öngörülemez dalgalı bir satış paterni mevcuttur.Bu durum, ürünün ya da müşterinin pazarındaki talep kaybının yanı sıra, fiyat/promosyon değişiklikleri, rekabet etkisi, tedarik sorunları veya müşteri özelinde ani sipariş değişimlerinden kaynaklanabilir.Özellikle hem eğimin (trendin) negatif hem de volatilitenin yüksek olması, beklenmedik gelir kayıplarına ve operasyonel planlamada zorluklara yol açabilir.",
        " En Çok Artış Gösterenler": "🔺Trend olarak en yüksek büyüme oranına sahip ilk 5 müşteri-ürün çiftidir.Hangi müşteri-ürün çiftlerinde ani ve hızlı yükselişler olduğunu gösterir.	Bu fırsatlar büyütülmeli, benzer ürün/müşteri profilleri analiz edilerek çarpan etkisi yaratılabilir.",
        " En Çok Düşüş Gösterenler": "🔻 Trend olarak en sert düşüş gösteren ilk 5 müşteri-ürün çiftidir.. Acil müdahale gerektirir, detay analiz yapılmalı."
    }

    st.markdown(
        "<h1 style='font-size: 24px; color: #000;'>📈Müşteri -Ürün Trend Segmentasyonu </h1>",
        unsafe_allow_html=True
    )
    st.markdown(
        "Aktif satışı olan müşteri-ürün çiftlerine ait kısa dönem trend , eğim ve değişkenlik değerleri baz alınarak ilgili segmentlere sınıflandırılmıştır."
    )
    with st.expander("📘Müşteri-Ürün Trend Segmentasyon Hesaplaması için tıklayınız"):
        st.markdown("""
    - Yalnızca **son satış tarihi 2024 Haziran ve sonrası** olan **aktif müşteri-ürün çiftleri** değerlendirmeye alınır.

    **📊 Dinamik Eşik Değerleri Hesaplanır:**
    - Ortalama ve standart sapmalar üzerinden eşikler oluşturulur:
        - `slope_mean = mean(slope)`
        - `slope_std = std(slope)`
        - `volatility_mean = mean(volatility)`
        - `slope_threshold_up = slope_mean + slope_std`
        - `slope_threshold_down = slope_mean - slope_std`
        - `volatility_threshold = volatility_mean`

    **📈 Segment Tanımları ve Kuralları:**

    - 🟢 **Büyüyen ve İstikrarlı**  
    `Slope > threshold_up` **ve** `Volatility ≤ threshold`

    - 🟠 **Riskli ama Popüler**  
    `Slope > threshold_up` **ve** `Volatility > threshold`

    - 🟡 **Churn Adayları**  
    `Slope < threshold_down` **ve** `Volatility ≤ threshold`

    - 🔴 **Müdahale Gereken Müşteri-Ürün Çiftleri**  
    `Slope < threshold_down` **ve** `Volatility > threshold`

    - 🔵 **Sabit ve Güvenilir**  
    `|Slope| < 0.01` **ve** `Volatility ≤ threshold`

    - 🔺 **En Çok Artış Gösterenler**  
    Slope’e göre sıralanır, **en yüksek 10** alınır

    - 🔻 **En Çok Düşüş Gösterenler**  
    Slope’e göre sıralanır, **en düşük 10** alınır
    """)
    # Filter for recent customer-product pairs (last sale date >= June 2024)
    trend_df_customer_product2 = trend_df_customer_product[trend_df_customer_product["Last_Sale_Date"] >= "2024-06"]

    # Create a combined label for plotting
    trend_df_customer_product2["Customer_Product"] = (
        trend_df_customer_product2["CustomerCode"].astype(str) + " | " + trend_df_customer_product2["Product_Code"].astype(str)
    )

    # --- Dynamic thresholds for segmentation ---
    slope_mean = trend_df_customer_product2["Slope"].mean()
    slope_std = trend_df_customer_product2["Slope"].std()
    volatility_mean = trend_df_customer_product2["Volatility"].mean()

    slope_threshold_up = slope_mean + slope_std
    slope_threshold_down = slope_mean - slope_std
    volatility_threshold = volatility_mean

    # --- Define segments based on slope and volatility ---
    top_growing = trend_df_customer_product2.sort_values("Slope", ascending=False).head(10)
    top_declining = trend_df_customer_product2.sort_values("Slope", ascending=True).head(10)

    stable_rising = trend_df_customer_product2[
        (trend_df_customer_product2["Slope"] > slope_threshold_up) &
        (trend_df_customer_product2["Volatility"] <= volatility_threshold)
    ]
    stable_rising = stable_rising.sort_values("Slope", ascending=False).head(10)

    volatile_rising = trend_df_customer_product2[
        (trend_df_customer_product2["Slope"] > slope_threshold_up) &
        (trend_df_customer_product2["Volatility"] > volatility_threshold)
    ]
    volatile_rising = volatile_rising.sort_values("Slope", ascending=False).head(10)
    stable_falling = trend_df_customer_product2[
        (trend_df_customer_product2["Slope"] < slope_threshold_down) &
        (trend_df_customer_product2["Volatility"] <= volatility_threshold)
    ]
    stable_falling = stable_falling.sort_values("Slope", ascending=True).head(10)

    volatile_falling = trend_df_customer_product2[
        (trend_df_customer_product2["Slope"] < slope_threshold_down) &
        (trend_df_customer_product2["Volatility"] > volatility_threshold)
    ]
    volatile_falling = volatile_falling.sort_values("Slope", ascending=True).head(10)
    stable_products = trend_df_customer_product2[
        (trend_df_customer_product2["Volatility"] <= volatility_threshold) &
        (trend_df_customer_product2["Slope"].abs() < 0.01)
    ]
    stable_products = stable_products.sort_values("Slope", ascending=True).head(10)

    # --- Segment mapping for display ---
    segment_mapping = {
        " Büyüyen ve İstikrarlı": stable_rising,
        " Riskli ama Popüler": volatile_rising,
        " Churn Adayları": stable_falling,
        " Müdahale Gereken Müşteri- Ürün Çiftleri": volatile_falling,
        " Sabit ve Güvenilir": stable_products,
        " En Çok Artış Gösterenler": top_growing,
        " En Çok Düşüş Gösterenler": top_declining
    }

    # --- Plot and display each segment ---
    for title, df in segment_mapping.items():
        st.markdown(
            f"<div style='font-size:22px; font-weight:bold; color:#000; margin-top:24px'>{title}</div>",
            unsafe_allow_html=True
        )
        st.markdown(
            f"<div style='font-size:14px; color:#444; margin-bottom:10px'>{segment_descriptions.get(title, '')}</div>",
            unsafe_allow_html=True
        )
        if df.empty:
            st.info("Bu segmentte görüntülenecek veri bulunamadı.")
            continue

        # Sort for better visualization
        sorted_df = df.sort_values('Slope', ascending=False)
        fig, ax = plt.subplots(figsize=(12, max(4, len(sorted_df) * 0.4)))
        sns.barplot(data=sorted_df, y='Customer_Product', x='Slope', ax=ax, palette='coolwarm')
        ax.set_xlabel("Trend Eğim (Slope)")
        ax.set_ylabel("Müşteri | Ürün")
        ax.set_title(title)
        ax.grid(True)
        st.pyplot(fig)

        # Optionally show the data table for the segment
        with st.expander("📄 Veriyi Göster"):
            display_columns = [
                "CustomerCode", "CustomerName",
                "Product_Code", "ProductName",
                "Last_Sale_Date"
            ]
            display_df = sorted_df[display_columns].reset_index(drop=True)
            display_df.rename(columns={
                "CustomerCode": "Müşteri Kodu",
                "CustomerName": "Müşteri Adı",
                "Product_Code": "Ürün Kodu",
                "ProductName": "Ürün Adı",
                "Last_Sale_Date": "Son Satış Tarihi"
            }, inplace=True)

            st.dataframe(display_df)
    return segment_mapping

# Ürün trend segmentasyonu fonksiyonu: Ürünleri eğim ve volatiliteye göre segmentlere ayırır ve Streamlit ile görselleştirir.
def product_segmentation(trend_df_product):
    """
    Segments products based on their sales trend and volatility, and visualizes each segment using Streamlit.
    This function analyzes a DataFrame containing product trend data, segments products into various categories
    (such as stable rising, volatile rising, stable falling, volatile falling, stable products, top growing, and top declining)
    based on dynamic thresholds calculated from the data. It then displays bar plots and data tables for each segment
    using Streamlit.
    Parameters:
        trend_df_product (pd.DataFrame): 
            DataFrame containing product trend analysis results. 
            Expected columns include:
                - "Product_Code": Unique identifier for each product.
                - "ProductName": Name of the product.
                - "Last_Sale_Date": Date of the last sale (should be in a comparable date format).
                - "Short_Term_Slope": Trend slope value for the product.
                - "Short_Term_Volatility": Volatility measure for the product.
    Returns:
        None: The function displays visualizations and tables in the Streamlit app, but does not return a value.
    Notes:
        - Only products with "Last_Sale_Date" >= "2024-06-01" are considered.
        - Dynamic thresholds for segmentation are computed using the mean and standard deviation of "Short_Term_Slope" and the mean of "Short_Term_Volatility".
        - Each segment is visualized with a bar plot and an expandable data table.
    """

    # Segment açıklamaları
    segment_descriptions = {
        " Büyüyen ve İstikrarlı": "🟢 Satışları artıyor ama yüksek dalgalanma gösteriyor.Talep artışı var ama düzenli değil. Belirli dönemlerde çok satıp sonra düşebiliyor. Risk barındırıyor. Talep tahmini ve stok yönetimi dikkatli yapılmalı. Promosyonlar ve özel gün satışları göz önünde bulundurulmalı",
        " Riskli ama Popüler": "🟠 Satışları artıyor ama yüksek dalgalanma gösteriyor.Talep artışı var ama düzenli değil. Belirli dönemlerde çok satıp sonra düşebiliyor. Risk barındırıyor. Talep tahmini ve stok yönetimi dikkatli yapılmalı. Promosyonlar ve özel gün satışları göz önünde bulundurulmalı.",
        " Sabit ve Güvenilir": "🔵 Ne artıyor ne azalıyor, istikrarlı ama durağan. Uzun vadede güvenilir katkı sağlar. Mevcut durum korunmalı.",
        " Churn Adayları": "🟡 Satışları düşen ama dalgalanması düşük. Talep azalıyor, müşteri ürünü terk ediyor. Ürün revizyonu veya kampanya planlanabilir.",
        " Müdahale Gereken Ürünler": "🔴 🔴Bu segmentte yer alan müşteri-ürün çiftlerinde satış trendi belirgin şekilde düşüş gösterirken, aynı zamanda dönemsel dalgalanmalar (volatilite) da yüksektir. Yani hem azalan bir eğilim hem de öngörülemez dalgalı bir satış paterni mevcuttur.Bu durum, ürünün ya da müşterinin pazarındaki talep kaybının yanı sıra, fiyat/promosyon değişiklikleri, rekabet etkisi, tedarik sorunları veya müşteri özelinde ani sipariş değişimlerinden kaynaklanabilir.Özellikle hem eğimin (trendin) negatif hem de volatilitenin yüksek olması, beklenmedik gelir kayıplarına ve operasyonel planlamada zorluklara yol açabilir.",
        " En Çok Artış Gösterenler": "🔺 Trend olarak en yüksek büyüme oranına sahip ilk 5. Fırsatlar büyütülmeli, benzer profiller analiz edilmeli.",
        " En Çok Düşüş Gösterenler": "🔻 Trend olarak en sert düşüş gösteren ilk 5. Acil müdahale gerektirir, detay analiz yapılmalı."
    }

    st.markdown(
        "<h1 style='font-size: 24px; color: #000;'>📈Ürün Trend Segmentasyonu</h1>",
        unsafe_allow_html=True
    )
    st.markdown(
        "Aktif satışı olan ürünlere ait kısa dönem trend , eğim ve değişkenlik değerleri baz alınarak ilgili segmentlere sınıflandırılmıştır."
    )
    with st.expander("📘 Ürün Trend Segmentasyon Hesaplaması için tıklayınız"):
        st.markdown("""
    - Yalnızca **son satış tarihi 2024 Haziran ve sonrası** olan **aktif ürünler** değerlendirmeye alınır.

    **📊 Dinamik Eşik Değerleri Hesaplanır:**
    - Ortalama ve standart sapmalar üzerinden eşikler oluşturulur:
        - `slope_mean = mean(slope)`
        - `slope_std = std(slope)`
        - `volatility_mean = mean(volatility)`
        - `slope_threshold_up = slope_mean + slope_std`
        - `slope_threshold_down = slope_mean - slope_std`
        - `volatility_threshold = volatility_mean`

    **📈 Segment Tanımları ve Kuralları:**

    - 🟢 **Büyüyen ve İstikrarlı**  
    `Slope > threshold_up` **ve** `Volatility ≤ threshold`

    - 🟠 **Riskli ama Popüler**  
    `Slope > threshold_up` **ve** `Volatility > threshold`

    - 🟡 **Churn Adayları**  
    `Slope < threshold_down` **ve** `Volatility ≤ threshold`

    - 🔴 **Müdahale Gereken Ürünler**  
    `Slope < threshold_down` **ve** `Volatility > threshold`

    - 🔵 **Sabit ve Güvenilir**  
    `|Slope| < 0.01` **ve** `Volatility ≤ threshold`

    - 🔺 **En Çok Artış Gösterenler**  
    Slope’e göre sıralanır, **en yüksek 10** alınır

    - 🔻 **En Çok Düşüş Gösterenler**  
    Slope’e göre sıralanır, **en düşük 10** alınır
    """)

    trend_df_product2 = trend_df_product[trend_df_product["Last_Sale_Date"] >= "2024-06-01"]

    # 🔧 Dinamik eşikler
    slope_mean = trend_df_product2["Short_Term_Slope"].mean()
    slope_std = trend_df_product2["Short_Term_Slope"].std()
    volatility_mean = trend_df_product2["Short_Term_Volatility"].mean()

    slope_threshold_up = slope_mean + slope_std
    slope_threshold_down = slope_mean - slope_std
    volatility_threshold = volatility_mean

    # Segmentler
    top_growing = trend_df_product2.sort_values("Short_Term_Slope", ascending=False).head(5)
    top_declining = trend_df_product2.sort_values("Short_Term_Slope", ascending=True).head(5)

    stable_rising = trend_df_product2[
        (trend_df_product2["Short_Term_Slope"] > slope_threshold_up) &
        (trend_df_product2["Short_Term_Volatility"] <= volatility_threshold)
    ]
    stable_rising = stable_rising.sort_values("Short_Term_Slope", ascending=False).head(10)
    volatile_rising = trend_df_product2[
        (trend_df_product2["Short_Term_Slope"] > slope_threshold_up) &
        (trend_df_product2["Short_Term_Volatility"] > volatility_threshold)
    ]
    volatile_rising = volatile_rising.sort_values("Short_Term_Slope", ascending=False).head(10)
    stable_falling = trend_df_product2[
        (trend_df_product2["Short_Term_Slope"] < slope_threshold_down) &
        (trend_df_product2["Short_Term_Volatility"] <= volatility_threshold)
    ]
    stable_falling = stable_falling.sort_values("Short_Term_Slope", ascending=True).head(10)
    volatile_falling = trend_df_product2[
        (trend_df_product2["Short_Term_Slope"] < slope_threshold_down) &
        (trend_df_product2["Short_Term_Volatility"] > volatility_threshold)
    ]
    volatile_falling = volatile_falling.sort_values("Short_Term_Slope", ascending=True).head(10)
    stable_products = trend_df_product2[
        (trend_df_product2["Short_Term_Volatility"] <= volatility_threshold) &
        (trend_df_product2["Short_Term_Slope"].abs() < 0.01)
    ]
    stable_products = stable_products.sort_values("Short_Term_Slope", ascending=True).head(10)

    # Segment eşleşmeleri
    segment_mapping = {
        " Büyüyen ve İstikrarlı": stable_rising,
        " Riskli ama Popüler": volatile_rising,
        " Churn Adayları": stable_falling,
        " Müdahale Gereken Ürünler": volatile_falling,
        " Sabit ve Güvenilir": stable_products,
        " En Çok Artış Gösterenler": top_growing,
        " En Çok Düşüş Gösterenler": top_declining
    }
    # Her segmenti çiz ve göster
    for title, df in segment_mapping.items():
        st.markdown(
            f"<div style='font-size:22px; font-weight:bold; color:#000; margin-top:24px'>{title}</div>",
            unsafe_allow_html=True
        )
        st.markdown(
            f"<div style='font-size:16px; color:#444; margin-bottom:10px'>{segment_descriptions.get(title, '')}</div>",
            unsafe_allow_html=True
        )
        if df.empty:
            st.info("Bu segmentte görüntülenecek veri bulunamadı.")
            continue

        sorted_df = df.sort_values("Short_Term_Slope", ascending=False)
        rename_dict = {
        "Product_Code": "Ürün Kodu",
        "ProductName": "Ürün Adı",
        "Last_Sale_Date": "Son Satış Tarihi",
        "Short_Term_Slope": "Kısa Dönem Eğim",
        "Short_Term_Volatility": "Kısa Dönem Volatilite"
        }
        sorted_df.rename(columns=rename_dict, inplace=True)

        fig, ax = plt.subplots(figsize=(12, max(4, len(sorted_df) * 0.4)))
        sns.barplot(data=sorted_df, y='Ürün Kodu', x="Kısa Dönem Eğim", ax=ax, palette='coolwarm')
        ax.set_xlabel("Trend Eğim (Kısa Dönem Eğim)")
        ax.set_ylabel("Ürün")
        ax.set_title(title)
        ax.grid(True)
        st.pyplot(fig)
        
        # Opsiyonel: tabloyu da göster
        with st.expander("📄 Veriyi Göster"):
            display_columns = [
                "Ürün Kodu", "Ürün Adı",
                "Son Satış Tarihi"
            ]
            display_df = sorted_df[display_columns].reset_index(drop=True)
            st.dataframe(display_df)
    return segment_mapping

# Customer segmentation function for product trends (duplicate of product_segmentation, can be customized for customer-based segmentation)
def customer_segmentation(trend_df_product):
    """
    Segments products based on their sales trend and volatility, and visualizes each segment using Streamlit.
    This function analyzes a DataFrame containing product trend data, segments the products into various categories 
    such as stable rising, volatile rising, stable falling, volatile falling, stable products, top growing, and 
    top declining based on dynamic thresholds for slope and volatility. It then displays the results in Streamlit 
    with bar plots and expandable data tables for each segment.
    Parameters:
        trend_df_product (pd.DataFrame): 
            DataFrame containing product trend information. 
            Expected columns include:
                - "Product_Code": Unique identifier for the product.
                - "ProductName": Name of the product.
                - "Last_Sale_Date": Date of the last sale (should be in a comparable date format).
                - "Slope": Trend slope value for the product.
                - "Volatility": Volatility measure for the product.
    Returns:
        None: 
            The function outputs visualizations and tables directly to the Streamlit app.
    """
    st.header("📈Ürün Trend Segmentasyonu")
    trend_df_product2 = trend_df_product[trend_df_product["Last_Sale_Date"] >= "2024-06-01"]
    
    # 🔧 Dynamic thresholds for segmentation
    slope_mean = trend_df_product2["Slope"].mean()
    slope_std = trend_df_product2["Slope"].std()
    volatility_mean = trend_df_product2["Volatility"].mean()

    slope_threshold_up = slope_mean + slope_std
    slope_threshold_down = slope_mean - slope_std
    volatility_threshold = volatility_mean

    # Segments
    top_growing = trend_df_product2.sort_values("Slope", ascending=False).head(5)
    top_declining = trend_df_product2.sort_values("Slope", ascending=True).head(5)

    stable_rising = trend_df_product2[
        (trend_df_product2["Slope"] > slope_threshold_up) &
        (trend_df_product2["Volatility"] <= volatility_threshold)
    ]
    volatile_rising = trend_df_product2[
        (trend_df_product2["Slope"] > slope_threshold_up) &
        (trend_df_product2["Volatility"] > volatility_threshold)
    ]
    stable_falling = trend_df_product2[
        (trend_df_product2["Slope"] < slope_threshold_down) &
        (trend_df_product2["Volatility"] <= volatility_threshold)
    ]
    volatile_falling = trend_df_product2[
        (trend_df_product2["Slope"] < slope_threshold_down) &
        (trend_df_product2["Volatility"] > volatility_threshold)
    ]
    stable_products = trend_df_product2[
        (trend_df_product2["Volatility"] <= volatility_threshold) &
        (trend_df_product2["Slope"].abs() < 0.01)
    ]

    # Segment mapping for display
    segment_mapping = {
        " Büyüyen ve İstikrarlı": stable_rising,
        " Riskli ama Popüler": volatile_rising,
        " Churn Adayları": stable_falling,
        " Müdahale Gereken Ürünler": volatile_falling,
        " Sabit ve Güvenilir": stable_products,
        " En Çok Artış Gösterenler": top_growing,
        " En Çok Düşüş Gösterenler": top_declining
    }

    # Plot and display each segment
    for title, df in segment_mapping.items():
        st.subheader(title)
        if df.empty:
            st.info("Bu segmentte görüntülenecek veri bulunamadı.")
            continue

        sorted_df = df.sort_values('Slope', ascending=False)
        fig, ax = plt.subplots(figsize=(12, max(4, len(sorted_df) * 0.4)))
        sns.barplot(data=sorted_df, y='Product_Code', x='Slope', ax=ax, palette='coolwarm')
        ax.set_xlabel("Trend Eğim (Slope)")
        ax.set_ylabel("Ürün")
        ax.set_title(title)
        ax.grid(True)
        st.pyplot(fig)

        # Optionally: show the data table for the segment
        with st.expander("📄 Veriyi Göster"):
            display_columns = [
                "Product_Code", "ProductName",
                "Last_Sale_Date"
            ]
            display_df = sorted_df[display_columns].reset_index(drop=True)
            st.dataframe(display_df)
