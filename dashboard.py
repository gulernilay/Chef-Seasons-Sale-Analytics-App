# import libraries 
import os
import streamlit as st
import pandas as pd
from Analysis_Functions.Adet_Ciro_Bazında_EnCokSatanlar import yil_ay_bazinda_en_cok_satan_urunler
from Analysis_Functions.Aylık_Yıllık_Ciro_Büyüme_Oranı import ciro_buyume_orani_analizi
from Analysis_Functions.Ciro_Büyüme_Oranı import (
    aylik_en_yuksek_ciroya_sahip_3_musteri,
    aylik_en_yuksek_ciroya_sahip_3_ürün,
    düzenlisiparişverenler_aralıklı_müşteriler_ürünler,
    düzenlisiparişverenler_aralıklımüşteriler,
    düzenlisiparişverenler_aralıklıürünler,
)
from Analysis_Functions.Yıllık_Satış_Rakamları import yıllık_satış_rakamları
from Analysis_Functions.seasonality_channel_price_specialday_analysis import (
    check_seasonality_specialday_channel_price,
    check_price_and_sales,
)
from Analysis_Functions.macroeconomic_analysis import macroeconomic_parameters
from Analysis_Functions.top_3_customer_product_sales_by_month_year import top_3_customer_product_sales_by_month_year
from Analysis_Functions.plot_top10 import (
    plot_top10_products_per_year,
    plot_top10_productsandcustomers_per_year,
)
from Analysis_Functions.plot_top_products_by_season import plot_top_products_by_season
from Analysis_Functions.prepare_data import preprocessing
from Analysis_Functions.seasonal_sales_by_year import seasonal_sales_by_year
from Analysis_Functions.top5_products_per_season import top5_products_per_season
from Analysis_Functions.plot_top_selling_product_customer_by_season import plot_top_selling_product_customer_by_season
from Analysis_Functions.total_sales_and_trend_line import total_sales_and_trend_line
from Analysis_Functions.sales_volatility import sales_volatility
# from Analysis_Modules.ay_bazlı_analiz import ay_bazlı_analiz
from Analysis_Functions.sales_revenue import sales_revenue_product,sales_revenue_product_customer
from Analysis_Functions.trend_analysis import (
    customer_product_trend_analysis,
    product_trend_analysis,
    customer_trend_analysis,
    customer_product_segmentation,
    product_segmentation,
    customer_segmentation,
)
from Analysis_Functions.volatility_analysis import volatility_analysis
from Analysis_Functions.trend_volatility_analysis_segmentation import combine_trend_volatility_results
from Analysis_Functions.database import get_sales_data
from Analysis_Functions.AgingFactor import aging_factor_analysis
from Analysis_Functions.Aylık_Değişim_Oranı import rate_of_change_per_month
from dotenv import load_dotenv

# Sayfa arka planı ve kenar boşlukları için renkli stil
st.markdown(
    """
    <style>
    body {
        background-color: #e6ffe3 !important;
    }
    .stApp {
        background: linear-gradient(120deg, #e6ffe3 0%, #e6fff9 100%);
    }
    .block-container {
        background-color: white;
        border-radius: 18px;
        box-shadow: 0 4px 24px rgba(44, 62, 80, 0.08);
        padding: 2rem 2rem 2rem 2rem;
        margin-top: 30px;
        max-width: 900px;
        margin-bottom: 30px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Sabit logo üstte ve ortada
st.markdown(
    """
    <div style="display: flex; justify-content: center; margin-bottom: 30px; margin-top: 0px;">
        <img src="https://chefseasons.com/static/images/logo-tr.png" alt="Logo" width="300">
    </div>
    """,
    unsafe_allow_html=True
)

# Header başlığı
st.markdown(
    """
    <div style="display: flex; align-items: center; justify-content: center; margin-bottom: 50px;">
        <h1 style="display:inline; color:#2E4053;font-size: 38px;">Chef Seasons Satış Analiz Dashboardu</h1>
    </div>
    """,
    unsafe_allow_html=True
)
#Login Screen 
def login():
    username = st.text_input("Kullanıcı Adı")
    password = st.text_input("Parola", type="password")
    if st.button("Giriş"):
        username_env = os.getenv("AUTH_USERNAME")
        password_env = os.getenv("AUTH_PASSWORD")

        if username == username_env and password == password_env:
            st.session_state["authenticated"] = True
            st.success("Giriş başarılı!")
            st.rerun()
        else:
            st.error("Hatalı kullanıcı adı veya parola")
# Check Login 
if not st.session_state.get("authenticated", False):
    login()
    st.stop()


# Choose the analysis type 
st.markdown(
    """
    <style>
    .selectbox-label {
        color: #000;
        font-weight: bold;
        font-size: 18px;
        margin-bottom: 0px !important;
        margin-top: 0px !important;
        padding-bottom: 0px !important;
    }
    div[data-baseweb="select"] {
        margin-top: -18px !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)
st.markdown(
    "<span class='selectbox-label'>Yapmak istediğiniz analizi seçiniz:</span>",
    unsafe_allow_html=True
)
option = st.selectbox(
    "",  # Boş bırakıyoruz, başlığı yukarıda verdik
    ("Yurtiçi -Dipsos/Sachet", "Yurtiçi-Diğer Ürünler", "İhracat-Dipsos/Sachet", "İhracat-Diğer Ürünler","Tüm Ürünler")
)
#st.write("Seçiminiz:", option)
# Kullanıcı dosya yüklemeden önce veritabanından çekmek için:
if st.button("Analiz Et ve Sonuçları Göster"):
    df_raw2 = get_sales_data(option)
    #st.dataframe(df_raw2)
    # Sonrasında df_raw ile analizlerine devam edebilirsin
    df_raw=pd.DataFrame(df_raw2)
    df_clean = preprocessing(df_raw)
    
    st.markdown(
    "<h1 style='font-size: 24px; color: #d32f2f;'>TREND ANALİZİ SONUÇLARI</h1>",
    unsafe_allow_html=True
    )
    st.markdown("Bu analiz 2024 ve 2025 yıllarında aktif satışı olan müşteri-ürün grupları bazında yapılmıştır. Müşteri -ürün grupları dört farklı trend eğilimi grubuna sınıflandırılmıştır : Trendi Artan ,Trendi Azalan, Trendi Düz ve Trendi Belirsiz.")
    musteri_ürün,slope_volatility_df=customer_product_trend_analysis(df_clean)
    ürün=product_trend_analysis(df_clean)
    musteri=customer_trend_analysis(df_clean)
    segment_mapping=customer_product_segmentation(slope_volatility_df)
    segment_mapping2=product_segmentation(ürün) 
    #customer_segmentation(musteri)
    volatility_df_customer_product, volatility_df_product = volatility_analysis(df_clean)
    trend_volatility=combine_trend_volatility_results(slope_volatility_df,volatility_df_customer_product,df_clean) 
    price_std=check_seasonality_specialday_channel_price(df_clean,option)  
    check_price_and_sales(trend_volatility,price_std)
    st.markdown("-------------------------------------------------")
    # Müşteri-Ürün Sipariş Yoğunluğu ve Düzenlilik Analizi
    st.markdown(
    "<h1 style='font-size: 24px; color: #d32f2f;'>Müşteri-Ürün Sipariş Yoğunluğu ve Düzenlilik Analizi</h1>",
    unsafe_allow_html=True
    )
    st.markdown(
        "Son satışı 2024 ve 2025 yıllarında olan müşteri-ürün gruplarının yaşam süresi boyunca ilgili üründen ne kadar sipariş verildiği hesaplanmıştır. "
        "Bu analizde, her müşterinin ilgili üründe yaşam süresi boyunca verdiği sipariş sayısı değerlendirilmiştir. "
        "Müşteri, yaşam süresi boyunca ilgili ürünü **tüm olası ayların %80'inden fazlasında sipariş verdiyse**, **“Düzenli Sipariş Edilen Müşteri-Ürün Grubu”** olarak etiketlenmiştir."
    )
    siparis_kategorileri_mu = düzenlisiparişverenler_aralıklı_müşteriler_ürünler(df_clean)
    st.markdown(
    "<h2 style='font-size: 20px; color: #000;'>Düzenli Siparişi Olan Müşteri-Ürün Grupları</h2>",
    unsafe_allow_html=True
    )
    st.markdown(
    "Bu analiz, müşteri-ürün bazında sipariş düzenliliğini ve yoğunluğunu ölçerek, şirketimizin sürdürülebilir büyüme ve müşteri sadakati stratejilerine ışık tutmaktadır. "
    "Müşterilerin belirli ürünlerdeki sipariş alışkanlıkları, tüm satış yaşam döngüsü boyunca incelenmiş ve düzenli sipariş veren segmentler üst yönetim için raporlanmıştır."
    )
    st.dataframe(siparis_kategorileri_mu[siparis_kategorileri_mu["Category"] == "Düzenli Sipariş Verenler"])
    st.markdown(
    "<h2 style='font-size: 20px; color: #000;'>Aralıklı Siparişi Olan Müşteri-Ürün Grupları</h2>",
    unsafe_allow_html=True
    )
    st.dataframe(siparis_kategorileri_mu[siparis_kategorileri_mu["Category"] == "Aralıklı Sipariş Verenler"])

    # Müşteri Sipariş Yoğunluğu ve Düzenlilik Analizi
    #st.markdown(
    #"<h1 style='font-size: 24px; color: #d32f2f;'>Müşteri Sipariş Yoğunluğu ve Düzenlilik Analizi</h1>",
    #unsafe_allow_html=True
    #)
    #st.markdown(
    #    "Son satışı 2024 ve 2025 yıllarında olan müşterilerin yaşam süresi boyunca ne kadar sipariş verdiği hesaplanmıştır. "
    #    "Bu analizde, her müşterinin yaşam süresi boyunca verdiği sipariş sayısı değerlendirilmiştir. "
    #    "Müşteri, yaşam süresi boyunca **tüm olası ayların %80'inden fazlasında sipariş verdiyse**, **“Düzenli Sipariş Veren Müşteri”** olarak etiketlenmiştir."
    #)
    #siparis_kategorileri_m = düzenlisiparişverenler_aralıklımüşteriler(df_clean)
    #st.markdown(
    #"<h2 style='font-size: 20px; color: #000;'>Düzenli Siparişi Olan Müşteriler</h2>",
    #unsafe_allow_html=True
    #)
    #st.dataframe(siparis_kategorileri_m[siparis_kategorileri_m["Category"] == "Düzenli Sipariş Verenler"])
    #st.markdown(
    #"<h2 style='font-size: 20px; color: #000;'>Aralıklı Siparişi Olan Müşteriler</h2>",
    #unsafe_allow_html=True
    #)
    #st.dataframe(siparis_kategorileri_m[siparis_kategorileri_m["Category"] == "Aralıklı Sipariş Verenler"])

    # Ürün Sipariş Yoğunluğu ve Düzenlilik Analizi
    st.markdown(
    "<h1 style='font-size: 24px; color: #d32f2f;'>Ürün Sipariş Yoğunluğu ve Düzenlilik Analizi</h1>",
    unsafe_allow_html=True
    )
    st.markdown(
        "Son satışı 2024 ve 2025 yıllarında olan ürünlerin yaşam süresi boyunca ne kadar sipariş verildiği hesaplanmıştır. "
        "Bu analizde, yaşam süresi boyunca verilen sipariş sayısı değerlendirilmiştir. "
        "Ürün, yaşam süresi boyunca **tüm olası ayların %80'inden fazlasında sipariş aldıysa**, **“Düzenli Sipariş Verilen Ürün”** olarak etiketlenmiştir."
    )
    siparis_kategorileri_u = düzenlisiparişverenler_aralıklıürünler(df_clean)
    st.markdown(
    "<h2 style='font-size: 20px; color: #000;'>Düzenli Siparişi Olan Ürünler</h2>",
    unsafe_allow_html=True
    )
    st.dataframe(siparis_kategorileri_u[siparis_kategorileri_u["Category"] == "Düzenli Sipariş Verilenler"])
    st.markdown(
    "<h2 style='font-size: 20px; color: #000;'>Aralıklı Siparişi Olan Ürünler</h2>",
    unsafe_allow_html=True
    )
    st.dataframe(siparis_kategorileri_u[siparis_kategorileri_u["Category"] == "Aralıklı Sipariş Verilenler"])

       
    # Kullanım:
    st.markdown(
    "<h1 style='font-size: 24px; color: #d32f2f;'>Yıl-Ay Bazında Satış Rakamları</h1>",
    unsafe_allow_html=True
    )
    st.markdown("2024 ve 2025 yıllarında aktif satışı olan müşteri-ürün grupları verilerini içermektedir.")
    monthly_sales = yıllık_satış_rakamları(df_clean)
    st.write(monthly_sales)
    
    # Kullanım:
    #st.markdown(
    #"<h1 style='font-size: 24px; color: #d32f2f;'>Yıl-Ay Bazında Adet&Ciro Bazında En Çok Satan Ürünler</h1>",
    #unsafe_allow_html=True
    #)
    #st.markdown("Bu analizde ilgili yıl ve ay kapsamında adet bazında en çok satan ürün ve ciro bazında en çok satan ürünler belirlenmiştir.")
    #sonuc = yil_ay_bazinda_en_cok_satan_urunler(df_clean)
    #st.write(sonuc)
    #st.markdown("-------------------------------------------------") 
    # Customer-Product Performance Matrix

    st.markdown(
    "<h1 style='font-size: 24px; color: #d32f2f;'>Müşteri-Ürün Performans Analizi</h1>",
    unsafe_allow_html=True
    )
    st.markdown("2024 ve 2025 yıllarında satışı bulunan müşteri ürünler için hazırlanmıştır.Ürün her satış işleminde ortalama ne kadar para kazandırıyor sorusunun cevabını verir.")
    st.markdown("➤Az Satan – Az Kazandıran (Low Sales – Low Revenue):Hem satış adedi hem de satış başına ortalama gelir düşük olan gruplardır.Portföyde gözden geçirilmesi gereken, gerekirse elden çıkarılabilecek ürün/müşteri gruplarıdır.Kaynakların bu segmentten daha verimli segmentlere kaydırılması düşünülebilir.")
    st.markdown("➤Az Satan – Çok Kazandıran (Low Sales – High Revenue):Satış adedi düşük, fakat satış başına ortalama gelir yüksek olan gruplardır.Niş veya premium ürün/müşteri segmentleridir.Bu segmentteki ürünlerin pazarlama ve satış potansiyeli artırılabilir.")
    st.markdown("➤Çok Satan – Az Kazandıran (High Sales – Low Revenue):Satış adedi yüksek, ancak satış başına ortalama gelir düşük olan gruplardır.Fiyatlandırma stratejileri gözden geçirilmeli, kârlılığı artıracak aksiyonlar alınmalıdır.Maliyet optimizasyonu ve promosyonların etkinliği analiz edilmelidir.Hacimden gelen avantajlar korunmalı, ancak kâr marjı artırılmaya çalışılmalıdır.")
    st.markdown("➤Çok Satan – Çok Kazandıran (High Sales – High Revenue):Hem satış adedi yüksek hem de satış başına ortalama gelir yüksek olan ürün/müşteri-ürün gruplarıdır.Şirketin ana gelir ve büyüme motorlarıdır.Bu segmentteki ürün ve müşterilere özel koruma, sadakat ve çapraz satış stratejileri geliştirilmelidir.Stok ve tedarik zinciri yönetiminde öncelik verilmelidir.") 
    
    
    sales_revenue_product_customer(df_clean)


    
    
