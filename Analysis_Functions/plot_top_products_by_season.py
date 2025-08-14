import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import ScalarFormatter

def plot_top_products_by_season(df, years=[2024, 2025]):
    """
    Her yıl için sezon bazında en çok satan 5 ürünü tablo olarak döndürür.
    Returns:
        Dict[int, pd.DataFrame]: Yıl → DataFrame eşleşmesi
    """
    result_tables = {}
    df_filtered = df[df['Year'].isin(years)].copy()

    for year in years:
        year_df = df_filtered[df_filtered['Year'] == year]
        sales = year_df.groupby(['Season', 'ProductName'])['Sale_Amount'].sum().reset_index()
        top_products = (
            sales.groupby('Season')
            .apply(lambda x: x.sort_values('Sale_Amount', ascending=False).head(5))
            .reset_index(drop=True)
        )
        result_tables[year] = top_products

    return result_tables