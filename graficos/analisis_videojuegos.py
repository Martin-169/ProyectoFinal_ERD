import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import os

# Configuración general de estilo
sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# Crear carpetas si no existen
os.makedirs("graficos", exist_ok=True)

def cargar_datos(ruta):

    #Carga el dataset de videojuegos desde un archivo CSV. 
    print("Cargando datos...")
    datos = pd.read_csv(ruta)
    print("Datos cargados correctamente.")
    print("Número de registros:", len(datos))
    print("Columnas disponibles:", list(datos.columns))
    return datos

def limpiar_datos(datos):

    print("\nIniciando proceso de limpieza...")

    # Copia para no modificar el original
    datos_limpios = datos.copy()

    # Eliminar filas sin año
    datos_limpios = datos_limpios.dropna(subset=["Year"])

    # Convertir año a entero
    datos_limpios["Year"] = pd.to_numeric(datos_limpios["Year"], errors="coerce")
    datos_limpios = datos_limpios.dropna(subset=["Year"])
    datos_limpios["Year"] = datos_limpios["Year"].astype(int)

    # Eliminar duplicados
    antes = len(datos_limpios)
    datos_limpios = datos_limpios.drop_duplicates()
    despues = len(datos_limpios)
    print(f"Filas eliminadas por duplicados: {antes - despues}")

    # Rellenar ventas nulas con 0
    columnas_ventas = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"]
    for col in columnas_ventas:
        if col in datos_limpios.columns:
            datos_limpios[col] = datos_limpios[col].fillna(0)

    print("Limpieza completada.")
    return datos_limpios

def estadisticas_basicas(datos):

    print("\nEstadísticas descriptivas de las ventas globales:")
    print(datos["Global_Sales"].describe())

    print("\nVentas globales medias por plataforma:")
    print(datos.groupby("Platform")["Global_Sales"].mean().sort_values(ascending=False).head(10))

    print("\nVentas globales medias por género:")
    print(datos.groupby("Genre")["Global_Sales"].mean().sort_values(ascending=False).head(10))

def grafico_barras_ventas_por_plataforma(datos):

    ventas_plataforma = datos.groupby("Platform")["Global_Sales"].sum().sort_values(ascending=False).head(10)

    plt.figure()
    sns.barplot(x=ventas_plataforma.index, y=ventas_plataforma.values, palette="viridis")
    plt.title("Ventas globales totales por plataforma (Top 10)")
    plt.xlabel("Plataforma")
    plt.ylabel("Ventas globales (millones)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    ruta = "graficos/ventas_por_plataforma.png"
    plt.savefig(ruta)
    plt.close()
    print(f"Gráfico guardado en {ruta}")

def grafico_lineas_ventas_por_anio(datos):

    ventas_anio = datos.groupby("Year")["Global_Sales"].sum()

    plt.figure()
    sns.lineplot(x=ventas_anio.index, y=ventas_anio.values, marker="o")
    plt.title("Evolución de las ventas globales de videojuegos por año")
    plt.xlabel("Año")
    plt.ylabel("Ventas globales (millones)")
    plt.tight_layout()
    ruta = "graficos/ventas_por_anio.png"
    plt.savefig(ruta)
    plt.close()
    print(f"Gráfico guardado en {ruta}")

def grafico_histograma_ventas_globales(datos):

    plt.figure()
    sns.histplot(datos["Global_Sales"], bins=50, kde=True, color="skyblue")
    plt.title("Histograma de ventas globales de videojuegos")
    plt.xlabel("Ventas globales (millones)")
    plt.ylabel("Frecuencia")
    plt.tight_layout()
    ruta = "graficos/histograma_ventas_globales.png"
    plt.savefig(ruta)
    plt.close()
    print(f"Gráfico guardado en {ruta}")

def grafico_dispersion_na_vs_eu(datos):

    plt.figure()
    sns.scatterplot(x="NA_Sales", y="EU_Sales", data=datos, alpha=0.5)
    plt.title("Relación entre ventas en Norteamérica y Europa")
    plt.xlabel("Ventas NA (millones)")
    plt.ylabel("Ventas EU (millones)")
    plt.tight_layout()
    ruta = "graficos/dispersion_na_vs_eu.png"
    plt.savefig(ruta)
    plt.close()
    print(f"Gráfico guardado en {ruta}")

def grafico_boxplot_ventas_por_genero(datos):

    plt.figure()
    sns.boxplot(x="Genre", y="Global_Sales", data=datos)
    plt.title("Distribución de ventas globales por género")
    plt.xlabel("Género")
    plt.ylabel("Ventas globales (millones)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    ruta = "graficos/boxplot_ventas_por_genero.png"
    plt.savefig(ruta)
    plt.close()
    print(f"Gráfico guardado en {ruta}")

def comparacion_plataformas_por_anio(datos, anio_inicio=2000, anio_fin=2015):

    datos_rango = datos[(datos["Year"] >= anio_inicio) & (datos["Year"] <= anio_fin)]
    ventas_plataforma_anio = datos_rango.groupby(["Year", "Platform"])["Global_Sales"].sum().reset_index()

    plt.figure()
    sns.lineplot(data=ventas_plataforma_anio, x="Year", y="Global_Sales", hue="Platform")
    plt.title(f"Comparación de ventas por plataforma ({anio_inicio}-{anio_fin})")
    plt.xlabel("Año")
    plt.ylabel("Ventas globales (millones)")
    plt.legend(title="Plataforma", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    ruta = "graficos/comparacion_plataformas_por_anio.png"
    plt.savefig(ruta)
    plt.close()
    print(f"Gráfico guardado en {ruta}")

def prediccion_simple_tendencia(datos):

    import numpy as np

    ventas_anio = datos.groupby("Year")["Global_Sales"].sum().reset_index()
    x = ventas_anio["Year"].values
    y = ventas_anio["Global_Sales"].values

    coeficientes = np.polyfit(x, y, 1)
    pendiente, intercepto = coeficientes
    print("\nModelo lineal simple de ventas globales por año:")
    print(f"Pendiente: {pendiente:.4f}, Intercepto: {intercepto:.4f}")

    anios_futuros = [2021, 2022, 2023, 2024, 2025]
    predicciones = [pendiente * anio + intercepto for anio in anios_futuros]

    for anio, pred in zip(anios_futuros, predicciones):
        print(f"Predicción de ventas globales para {anio}: {pred:.2f} millones (hipótesis simple)")

    plt.figure()
    plt.scatter(x, y, label="Ventas reales")
    plt.plot(x, pendiente * x + intercepto, color="red", label="Tendencia lineal")
    plt.title("Tendencia de ventas globales de videojuegos por año")
    plt.xlabel("Año")
    plt.ylabel("Ventas globales (millones)")
    plt.legend()
    plt.tight_layout()
    ruta = "graficos/tendencia_ventas_globales.png"
    plt.savefig(ruta)
    plt.close()
    print(f"Gráfico de tendencia guardado en {ruta}")

def main():
    ruta_csv = "datos/vgsales.csv"
    datos = cargar_datos(ruta_csv)

    datos_limpios = limpiar_datos(datos)

    estadisticas_basicas(datos_limpios)

    grafico_barras_ventas_por_plataforma(datos_limpios)
    grafico_lineas_ventas_por_anio(datos_limpios)
    grafico_histograma_ventas_globales(datos_limpios)
    grafico_dispersion_na_vs_eu(datos_limpios)
    grafico_boxplot_ventas_por_genero(datos_limpios)

    comparacion_plataformas_por_anio(datos_limpios, anio_inicio=2000, anio_fin=2015)

    prediccion_simple_tendencia(datos_limpios)

if __name__ == "__main__":
    main()
