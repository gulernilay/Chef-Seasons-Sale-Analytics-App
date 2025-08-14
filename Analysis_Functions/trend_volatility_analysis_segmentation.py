import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt 
import streamlit as st 

def classify_segment(row):
    """
    Classifies a customer-product pair into a segment based on sales volatility (coefficient of variation),
    trend (slope), and recency of last sale.
    Parameters:
        row (pd.Series): A row containing 'Last_Sale_Date', 'coef_var', and 'Slope' fields.
    Returns:
        str: Segment label for the customer-product pair.
    """
    today = pd.to_datetime('today')  # Get today's date
    try:
        last_sale = pd.to_datetime(row['Last_Sale_Date'])  # Parse last sale date
    except:
        # If date parsing fails, return missing data segment
        return "Veri Eksikliği Olan Müşteri - Ürünler"
    cv = row['coef_var']  # Coefficient of variation (volatility)
    slope = row['Slope']  # Trend slope
    # If last sale was more than 180 days ago, mark as inactive
    if (today - last_sale).days > 180:
        return "Pasif Durumdaki Müşteri - Ürünler"
    # Low volatility
    if cv <= 0.01:
        if slope > 0:
            return "Stabil Büyüyen Müşteri - Ürünler"
        elif slope < 0:
            return "Stabil Düşüş Gösteren Müşteri - Ürünler"
        else:
            return "Sabit Satış Trendine Sahip Müşteri - Ürünler"
    # Moderate volatility
    elif cv <= 0.5:
        if slope > 0:
            return "İstikrarlı Büyüyen Müşteri - Ürünler"
        elif slope < 0:
            return "İstikrarlı Düşüş Gösteren Müşteri - Ürünler"
        else:
            return "İstikrarlı Stabil Müşteri - Ürünler"
    # High volatility
    else:
        if slope > 0:
            return "Dalgalı Ancak Büyüyen Müşteri - Ürünler"
        elif slope < 0:
            return "Dalgalı ve Düşüş Gösteren Müşteri - Ürünler"
        else:
            return "Dalgalı Stabil Müşteri - Ürünler"
    # Fallback for undefined cases
    return "Tanımlanamayan Ürünler"


def combine_trend_volatility_results(trend_df_customer_product, volatility_df_customer_product, df_clean):
    """
    Combines trend and volatility analysis results for customer-product pairs, enriches with customer and product names,
    applies segmentation, and displays the results in a Streamlit dataframe.

    Args:
        trend_df_customer_product (pd.DataFrame): DataFrame containing trend analysis results for each customer-product pair.
        volatility_df_customer_product (pd.DataFrame): DataFrame containing volatility analysis results for each customer-product pair.
        df_clean (pd.DataFrame): Cleaned DataFrame containing customer and product information.

    Returns:
        pd.DataFrame: Combined DataFrame with trend, volatility, customer/product info, and segmentation results.

    Notes:
        - The function merges trend and volatility data on 'CustomerCode' and 'Product_Code'.
        - Customer and product names are added from df_clean.
        - Segmentation is performed using the classify_segment function.
        - The results are displayed using Streamlit's dataframe component.
    """

    # Segment açıklamaları
    segment_descriptions = {
        "Stabil Büyüyen Müşteri - Ürünler": "Satışları düşük dalgalanma ile düzenli artan çiftlerdir. Güvenli büyüme alanıdır, yatırım ve kapasite artırımı düşünülebilir.",
        "Stabil Düşüş Gösteren Müşteri - Ürünler": "Satışları düşük dalgalanma ile düzenli azalan çiftlerdir. Önlem (kampanya, müşteri ziyareti, ürün revizyonu) alınmalıdır.",
        "Sabit Satış Trendine Sahip Müşteri - Ürünler": "Satışları düşük dalgalanma ve değişmeyen trend gösterir. Öngörülebilir ve planlaması kolay segmenttir.",
        "İstikrarlı Büyüyen Müşteri - Ürünler": "Orta düzeyde dalgalanma ile büyüyen çiftlerdir. Fırsatları büyütmek için destekleyici aksiyonlar alınabilir.",
        "İstikrarlı Düşüş Gösteren Müşteri - Ürünler": "Orta düzeyde dalgalanma ile düşüşte olan çiftlerdir. Kaybı önlemek için hızlı aksiyon alınmalıdır.",
        "İstikrarlı Stabil Müşteri - Ürünler": "Orta dalgalanma, değişmeyen trend. Düşük riskli, stabil katkı sağlayan segmenttir.",
        "Dalgalı Ancak Büyüyen Müşteri - Ürünler": "Yüksek dalgalanma ile büyüyen çiftlerdir. Fırsat ve risk bir aradadır; stok ve finansal planlama dikkat gerektirir.",
        "Dalgalı ve Düşüş Gösteren Müşteri - Ürünler": "Yüksek dalgalanma ve düşüşte olan çiftlerdir. En riskli segmenttir, gerekirse ürün/müşteri portföyü gözden geçirilmelidir.",
        "Dalgalı Stabil Müşteri - Ürünler": "Yüksek dalgalanma, değişmeyen trend. Öngörülmesi zor, dikkatle izlenmesi gereken segmenttir.",
        "Pasif Durumdaki Müşteri - Ürünler": "Son 6 aydır satış olmayan çiftlerdir. Müşteri kaybı veya ürünün pazardan çekilmesi riski değerlendirilmelidir.",
        "Veri Eksikliği Olan Müşteri - Ürünler": "Analiz için yeterli veri olmayan çiftlerdir. Veri kalitesini artırmak için süreçler gözden geçirilmelidir.",
        "Tanımlanamayan Ürünler": "Segment kurallarına uymayan veya eksik verili müşteri-ürün çiftleri."
    }

    # Merge trend and volatility results on customer and product codes
    combined_df_customer_product = pd.merge(
        trend_df_customer_product, 
        volatility_df_customer_product, 
        on=['CustomerCode', 'Product_Code'], 
        how='left'
    )
    # Prepare customer and product name info from cleaned data
    customer_product_info = df_clean[['CustomerCode', 'CustomerName', 'Product_Code', 'ProductName']].drop_duplicates()

    # Merge customer and product names into the combined dataframe
    combined_df_customer_product = pd.merge(
        combined_df_customer_product, 
        customer_product_info, 
        on=['CustomerCode', 'Product_Code'], 
        how='left'
    )
    # Apply segmentation using classify_segment function
    combined_df_customer_product['Segment'] = combined_df_customer_product.apply(classify_segment, axis=1)
    combined_df_customer_product['Segment_Refined'] = combined_df_customer_product.apply(classify_segment, axis=1)
    # Copy refined segment to main segment column
    combined_df_customer_product['Segment'] = combined_df_customer_product['Segment_Refined'].copy()

    # Sort by segment for better display
    combined_df_customer_product.sort_values(by="Segment", ascending=False, inplace=True)

    return combined_df_customer_product