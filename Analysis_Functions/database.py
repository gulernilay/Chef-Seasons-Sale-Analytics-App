import pandas as pd
import pyodbc
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()  # .env dosyasını yükle

def get_sales_data(option):
    server = os.getenv('DB_SERVER')
    database = os.getenv('DB_NAME')
    username = os.getenv('DB_USER')
    password = os.getenv('DB_PASSWORD')

    today = datetime.today().strftime('%Y-%m-%d')

    conn_str = (
        'DRIVER={ODBC Driver 17 for SQL Server};'
        f'SERVER={server};'
        f'DATABASE={database};'
        f'UID={username};'
        f'PWD={password}'
    )

    try:
        conn = pyodbc.connect(conn_str)

        if option == "Yurtiçi -Dipsos/Sachet":
            query = f"EXEC abc_satis_tahmin @sachet = 1, @satis = 'yici', @startDate = '2013-01-01', @endDate = '{today}'"
        elif option == "Yurtiçi-Diğer Ürünler":
            query = f"EXEC abc_satis_tahmin @sachet = 0, @satis = 'yici', @startDate = '2013-01-01', @endDate = '{today}'"
        elif option == "İhracat-Dipsos/Sachet":
            query = f"EXEC abc_satis_tahmin @sachet = 1, @satis = 'ydisi', @startDate = '2013-01-01', @endDate = '{today}'"
        elif option == "İhracat-Diğer Ürünler":
            query = f"EXEC abc_satis_tahmin @sachet = 0, @satis = 'ydisi', @startDate = '2013-01-01', @endDate = '{today}'"
        else:
            query = f"EXEC abc_satis_tahmin @sachet = 2, @satis = 'hepsi', @startDate = '2013-01-01', @endDate = '{today}'"

        df = pd.read_sql(query, conn)
        conn.close()
        return df, None

    except Exception as e:
        return None, str(e)
