import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

def plot_heatmap(data, x_label, y_label, title, cmap='YlGnBu'):
  """Display a heatmap in Streamlit."""
  fig, ax = plt.subplots(figsize=(30, 20))
  sns.heatmap(data, cmap=cmap, annot=True, fmt=".1f", linewidths=0.1, ax=ax)
  ax.set_xlabel(x_label)
  ax.set_ylabel(y_label)
  ax.set_title(title, fontsize=16)
  plt.tight_layout()
  st.pyplot(fig)
  st.markdown(f"## {title}")

def analyze_seasonality(row, df_filtered):
  if not np.issubdtype(df_filtered['Date'].dtype, np.datetime64):
    df_filtered['Date'] = pd.to_datetime(df_filtered['Date'])
  product_code = row.get('Product_Code', row.name)
  product_sales = df_filtered[df_filtered['Product_Code'] == product_code]
  month_count = product_sales['Date'].dt.to_period('M').nunique()
  if month_count < 3:
    return "Yeterli veri bulunamamıştır"
  seasons = ['Kış', 'İlkbahar', 'Yaz', 'Sonbahar']
  sales = {s: row.get(s, 0) for s in seasons}
  max_val = max(sales.values())
  if max_val == 0:
    return "Hiç satış yok"
  max_seasons = [s for s, v in sales.items() if v == max_val and v > 0]
  zero_seasons = [s for s, v in sales.items() if v == 0]
  sorted_sales = sorted(sales.items(), key=lambda x: x[1], reverse=True)
  close_seasons = []
  if len(sorted_sales) > 1 and sorted_sales[1][1] > 0:
    if abs(sorted_sales[0][1] - sorted_sales[1][1]) / max(sorted_sales[0][1], 1) < 0.1:
      close_seasons = [sorted_sales[0][0], sorted_sales[1][0]]
  min_season, min_val = sorted_sales[-1]
  avg_val = np.mean([v for v in sales.values() if v > 0])
  if close_seasons and min_val < 0.6 * avg_val:
    result = f"{' ve '.join(close_seasons)} ürünü, {min_season}da az satan"
  elif close_seasons:
    result = f"{' ve '.join(close_seasons)} ürünü"
  elif len(max_seasons) == 1:
    result = f"{max_seasons[0]} ürünü"
  else:
    result = f"{' ve '.join(max_seasons)} ürünü"
  if len(zero_seasons) == 1 and len(max_seasons) == 1:
    result = f"{max_seasons[0]}nda çok satan, {zero_seasons[0]}nda hiç satmayan"
  elif zero_seasons:
    result += f" ({', '.join(zero_seasons)}nde hiç satış yok)"
  return result


def get_first_last_sale_dates(df):
  last_sale_dates = df.groupby('Product_Code')['Date'].max().reset_index().rename(columns={'Date': 'Product_Last_Sale_Date'})
  first_sale_dates = df.groupby('Product_Code')['Date'].min().reset_index().rename(columns={'Date': 'Product_First_Sale_Date'})
  return last_sale_dates, first_sale_dates

def add_product_names(df_filtered):
  return df_filtered[['Product_Code', 'ProductName']].drop_duplicates()

def add_customer_names(df_filtered):
  return df_filtered[['CustomerCode', 'CustomerName']].drop_duplicates()

def prepare_seasonality(df_filtered, last_sale_dates, first_sale_dates):
    seasonality = df_filtered.groupby(['Product_Code', 'Season'])['Sale_Amount'].sum().unstack(fill_value=0)
    seasonality = seasonality.reset_index()  # <-- Bunu ekle!
    seasonality = seasonality.merge(last_sale_dates, on='Product_Code', how='left')
    seasonality = seasonality.merge(first_sale_dates, on='Product_Code', how='left')
    product_names = add_product_names(df_filtered)
    seasonality = seasonality.merge(product_names, on='Product_Code', how='left')
    seasonality['Analiz Sonucu'] = seasonality.apply(analyze_seasonality, axis=1, args=(df_filtered,))
    return seasonality

def prepare_special_day(df_filtered, last_sale_dates, first_sale_dates):
    # Satış toplamı (müşteri-ürün-özel gün bazında)
    special_day = (
        df_filtered.groupby(['CustomerCode', 'Product_Code', 'Special_Day'])['Sale_Amount']
        .sum()
        .unstack(fill_value=0)
        .reset_index()
    )

    # Müşteri-ürün-özel gün bazında ay sayısı
    months = (
        df_filtered.groupby(['CustomerCode', 'Product_Code', 'Special_Day'])['Date']
        .apply(lambda x: x.dt.to_period('M').nunique())
        .unstack(fill_value=0)
        .reset_index()
    )
    months = months.rename(
        columns={
            True: 'True_months',
            False: 'False_months'
        }
    )

    # special_day ile months'u birleştir
    special_day = pd.merge(special_day, months, on=['CustomerCode', 'Product_Code'], how='left')
    special_day['True_months'] = special_day['True_months'].fillna(0).astype(int)
    special_day['False_months'] = special_day['False_months'].fillna(0).astype(int)

    # Ürün bilgileri ekle
    special_day = special_day.merge(last_sale_dates, on='Product_Code', how='left')
    special_day = special_day.merge(first_sale_dates, on='Product_Code', how='left')

    # Analiz Sonucu sütununu doğrudan burada hesapla
    def calc_special_day_result(row):
        vals = {True: row.get(True, 0), False: row.get(False, 0)}
        true_months = row.get('True_months', 0)
        false_months = row.get('False_months', 0)

        # Hiç satış yoksa
        if (pd.isna(vals[True]) or vals[True] == 0) and (pd.isna(vals[False]) or vals[False] == 0):
            return "Hiç Özel Gün Satışı Yok"
        if (vals[False] == 0 or pd.isna(vals[False])) and (vals[True] > 0):
            return "Sadece Özel Günde satılanlar"
        if (vals[True] == 0 or pd.isna(vals[True])) and (vals[False] > 0):
            return "Hiç Özel Gün Satışı Yok"

        true_avg = vals[True] / true_months if true_months > 0 else 0
        false_avg = vals[False] / false_months if false_months > 0 else 0

        if false_avg > true_avg:
            return "Özel Günlerde Azalış"
        elif false_avg < true_avg:
            return "Özel Günlerde Artış"
        else:
            return "Fark Yok"

    special_day['Analiz Sonucu'] = special_day.apply(calc_special_day_result, axis=1)
    special_day.drop(columns=['True_months', 'False_months'], inplace=True)
    product_names = add_product_names(df_filtered)
    special_day = special_day.merge(product_names, on='Product_Code', how='left')
    customer_names = add_customer_names(df_filtered)
    special_day = special_day.merge(customer_names, on='CustomerCode', how='left')
    print(special_day.columns)
    return special_day

def prepare_channel(df_filtered, last_sale_dates, first_sale_dates):
  channel = df_filtered.groupby(['Product_Code', 'Channel'])['Sale_Amount'].sum().unstack()
  channel = channel.merge(last_sale_dates, on='Product_Code', how='left')
  channel = channel.merge(first_sale_dates, on='Product_Code', how='left')
  return channel

def prepare_price_std(df_filtered, last_sale_dates, first_sale_dates):
  #st.markdown("<h2 style='font-size: 18px; color: #000;'>Bu analizde ürünlere ait fiyatların değişkenlik oranları ölçülmüştür.</h2>", unsafe_allow_html=True)
  price_std = df_filtered.groupby('Product_Code')['Unit_Price(TL)'].std().reset_index().rename(columns={'Unit_Price(TL)': 'Price_STD'})
  price_std = price_std.merge(last_sale_dates, on='Product_Code', how='left')
  price_std = price_std.merge(first_sale_dates, on='Product_Code', how='left')
  return price_std

def prepare_price_std2(df_filtered):
  #st.markdown("<h2 style='font-size: 18px; color: #000;'>Bu analizde müşteri-ürün çiftlerine ait fiyatların değişkenlik oranları ölçülmüştür.</h2>", unsafe_allow_html=True)
  return df_filtered.groupby(['CustomerCode', 'Product_Code'])['Unit_Price(TL)'].std().reset_index().rename(columns={'Unit_Price(TL)': 'Price_STD2'})

def display_analysis(title, subtitle, df):
  st.markdown(f"<h2 style='font-size: 20px; color: #d32f2f;'>{title}</h2>", unsafe_allow_html=True)
  st.markdown(f"<h3 style='font-size: 18px; color: #000;'>{subtitle}</h3>", unsafe_allow_html=True)
  st.dataframe(df)

def check_seasonality_specialday_channel_price(df, option=None):
    last_sale_dates, first_sale_dates = get_first_last_sale_dates(df)
    df = df.merge(last_sale_dates, on='Product_Code', how='left')
    df = df.merge(first_sale_dates, on='Product_Code', how='left')
    df_filtered = df[df['Product_Last_Sale_Date'] >= "2024-01-01"]

    subtitle = "Bu analizde sadece 2024-2025 yıllarında aktif satışı olan ürünler yer almaktadır."

    # Eğer ihracat ise seasonality ve special_day analizlerini gösterme
    if option in ["İhracat-Dipsos/Sachet", "İhracat-Diğer Ürünler"]:
        channel = prepare_channel(df_filtered, last_sale_dates, first_sale_dates)
        price_std = prepare_price_std(df_filtered, last_sale_dates, first_sale_dates)
        price_std2 = prepare_price_std2(df_filtered)
        # display_analysis("Ürün Bazında Kanal Etkisi", subtitle, channel)
        # display_analysis("Ürün Bazında Fiyat Etkisi :", subtitle, price_std2)
        return price_std2
    else:
        seasonality = prepare_seasonality(df_filtered, last_sale_dates, first_sale_dates)
        print("seasonality columns:", seasonality.columns)
        print("last_sale_dates columns:", last_sale_dates.columns)
        print(seasonality['Product_Code'].dtype)
        print(last_sale_dates['Product_Code'].dtype)
        special_day = prepare_special_day(df_filtered, last_sale_dates, first_sale_dates)
        channel = prepare_channel(df_filtered, last_sale_dates, first_sale_dates)
        price_std = prepare_price_std(df_filtered, last_sale_dates, first_sale_dates)
        price_std2 = prepare_price_std2(df_filtered)
        #display_analysis("Ürün Bazında Mevsimsellik Etkisi : ", subtitle, seasonality)
        #display_analysis("Ürün Bazında Özel Gün Etkisi", subtitle, special_day)
        # display_analysis("Ürün Bazında Kanal Etkisi", subtitle, channel)
        #display_analysis("Ürün Bazında Fiyat Etkisi :", subtitle, price_std2)
        return price_std2

def check_price_and_sales(combined_df_customer_product, price_std2, p_thresh=0.8, c_thresh=0.8):
    """
    Analyze price volatility and sales fluctuation for customer-product pairs using dynamic thresholds.
    Returns categorized DataFrame.
    """
    merged_df = pd.merge(combined_df_customer_product, price_std2, on=["CustomerCode", "Product_Code"], how="left")
    merged_df.sort_values(by=["Last_Sale_Date", "Price_STD2"], ascending=True, inplace=True)
    merged_df.drop_duplicates(subset=["CustomerCode", "Product_Code"], inplace=True)
    merged_df["Customer_Product"] = merged_df["CustomerCode"] + "-" + merged_df["Product_Code"]

    # 🔹 Dinamik eşik değerleri buradan alınır
    price_high = merged_df["Price_STD2"].quantile(p_thresh)
    coef_high = merged_df["coef_var"].quantile(c_thresh)
    price_median = merged_df["Price_STD2"].quantile(0.5)
    coef_median = merged_df["coef_var"].quantile(0.5)

    # 🔹 Dinamik categorization fonksiyonu
    def categorize_dynamic(row):
        if row["Price_STD2"] > price_high and row["coef_var"] > coef_high:
            return "Yüksek Risk"
        elif row["Price_STD2"] > price_median and row["coef_var"] > coef_median:
            return "Fiyat Dalgalı"
        else:
            return "Dengeli"

    merged_df["Kategori"] = merged_df.apply(categorize_dynamic, axis=1)

    st.markdown("<h1 style='font-size: 24px; color: #d32f2f;'>Fiyat Değişimlerinin Satışa Etkisi Analizi</h1>", unsafe_allow_html=True)
    st.markdown("Bu analizde 2024 ve 2025 yıllarında aktif satışı olan ürünler bazında hazırlanmıştır.Satışlardaki değişim oranlarının fiyatlardaki değişim oranlarına bağlılığı incelenmiştir.")
    st.markdown("➤Yüksek Risk :Hem ürün fiyatında hem de satış miktarında yüksek dalgalanma gözlemleniyor.Bu, fiyat istikrarsızlığı ve satış öngörülemezliği anlamına gelir.")
    st.markdown("➤Fiyat Dalgalı :Ürün fiyatında belirgin dalgalanma var, ancak satış dalgalanması orta seviyede.Fiyat değişiklikleri satışlara tam olarak yansımamış olabilir.")
    st.markdown("➤Dengeli :Hem fiyat hem de satış miktarı istikrarlı.Fiyat ve satışlar arasında büyük bir oynaklık yok.")
    with st.expander("📊 Fiyat ve Satış Değişkenliği Segmentasyon Kuralları"):
      st.markdown(f"""
      Her müşteri-ürün çifti için:

      - **Fiyat değişkenliği** → `Price_STD2` (fiyatların standart sapması)  
      - **Satış değişkenliği** → `coef_var` (satış miktarlarının varyasyon katsayısı)

      Bu iki metriğe göre segmentasyon yapılır. Eşikler, ilgili kolonların dağılımına göre **dinamik olarak** belirlenir:

      ---

      🔴 **Yüksek Risk**  
      • `Price_STD2 > {p_thresh * 100:.0f}. yüzdelik dilim` **ve** `coef_var > {c_thresh * 100:.0f}. yüzdelik dilim`  
      • **Anlamı:** Fiyat **ve** satışlar en dalgalı %20’lik dilimde. Öngörülemezlik yüksek.

      🟠 **Fiyat Dalgalı**  
      • `Price_STD2 > medyan` **ve** `coef_var > medyan`  
      • **Anlamı:** Fiyatlar ve satışlar orta-üst seviyede dalgalanıyor. Denge kırılgan.

      🟢 **Dengeli**  
      • Diğer tüm durumlar  
      • **Anlamı:** Hem fiyatlar hem satışlar stabil. Risk düşük.
      """)
    merged_df.rename(columns={
        "CustomerCode": "Müşteri Kodu",
        "CustomerName": "Müşteri Adı",
        "Product_Code": "Ürün Kodu",
        "ProductName": "Ürün Adı",
        "Last_Sale_Date": "Son Satış Tarihi"
    }, inplace=True)
    def highlight_fiyat_dalgalı(val):
      if val == "Yüksek Risk":
          return "background-color: #FFB3B3"
      return ""
    display_df = merged_df[["Müşteri Kodu", "Müşteri Adı", "Ürün Kodu", "Ürün Adı", "Son Satış Tarihi", "Kategori"]]

    # Styler ile 'Kategori' sütununda koşullu renklendirme uygula
    styled = display_df.style.applymap(highlight_fiyat_dalgalı, subset=["Kategori"])

    st.write(styled)


    merged_df.sort_values(by=["Price_STD2", "coef_var"], ascending=True, inplace=True)
    merged_df.rename(columns={
      "Müşteri Kodu": "CustomerCode",
      "Müşteri Adı": "CustomerName",
      "Ürün Kodu": "Product_Code",
      "Ürün Adı": "ProductName",
      "Son Satış Tarihi": "Last_Sale_Date"
    }, inplace=True)
    return merged_df[["CustomerCode", "CustomerName", "Product_Code", "ProductName", "Price_STD2", "coef_var", "Last_Sale_Date", "Kategori"]]
