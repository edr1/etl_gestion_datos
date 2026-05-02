#!/usr/bin/env python
# coding: utf-8

# In[ ]:


get_ipython().system('pip install pandas sqlalchemy psycopg2-binary python-dotenv')
get_ipython().system('pip install polyfuzz networkx pyvis')


# In[ ]:





# ## Indice
# 
# - [PASO 1: EXTRACCIÓN DE DATOS](#PASO_1__EXTRACCION_DE_DATOS)
# - [1.1. Análisis Exploratorio](#1.1.-Analisis_Exploratorio)
# - [1.2. Análisis de Calidad de datasets](#1.2.-Analisis_de_Calidad_de_datasets)
#     - [1.2.1. Formato de fechas incompatibles](#1.2.1.-Formato_de_fechas_incompatibles_(DATE))
#     - [1.2.2. Código del producto inválido](#1.2.2.-Codigo_del_producto_invalido_(PCODE))
#     - [1.2.3. Número de cliente con representaciones heterogéneas](#1.2.3.-Numero_de_cliente_con_representaciones_heterogeneas_(CUSTNUM))
#     - [1.2.4. Cantidad del producto con valores heterogéneos](#1.2.4.-Cantidad_del_producto_con_valores_heterogeneos_(QTY))
#     - [1.2.5. Tipo de producto con errores ortográficos](#1.2.5.-Tipo_de_producto_con_errores_ortograficos_(CATALOG))
#     - [1.2.6. Proveedores de productos com sinónimos de sufijos legales](#1.2.6.-Proveedores_de_productos_con_sinonimos_de_sufijos_legales_(SUPPLIER))
# - [PASO 2: TRANSFORMACIÓN DE DATOS](#PASO_2:_TRANSFORMACION_DE_DATOS)
# - [PASO 3: CARGA DE DATOS](#PASO_3:_CARGA_DE_DATOS)
# 
#       
# 
# 
# 

# # PASO_1:_EXTRACCION_DE_DATOS
# [Inicio](#Indice)

# In[289]:


# ============================================================
#  PIPELINE ETL - COMPLETO
#  Extracción → Transformación → Carga (PostgreSQL)
# ============================================================

import pandas as pd
import numpy as np
import re
import os
import warnings
from pathlib import Path
from datetime import datetime
from polyfuzz import PolyFuzz
from polyfuzz.models import TFIDF
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

pd.options.display.float_format = '{:.2f}'.format
warnings.filterwarnings("ignore")
BASE_DIR = Path().resolve()


# ─────────────────────────────────────────────
#  PASO 1: EXTRACCIÓN DE DATOS
# ─────────────────────────────────────────────
def extract():
    print("============================================================")
    print("  PASO 1: EXTRACCIÓN DE DATOS")
    print("============================================================")
    # ── Catalog Orders
    df_cat = pd.read_csv("Catalog_Orders.txt")
    df_cat.columns = df_cat.columns.str.strip().str.upper()
    print(f"\n[Catalog_Orders]\tDimension: {df_cat.shape[0]} filas × {df_cat.shape[1]} columnas")
    display(df_cat.head(5))
    # ── Web Orders
    df_web = pd.read_csv("Web_orders.txt", sep=";",
                         names=["ID", "INV", "PCODE", "DATE", "CATALOG", "QTY", "CUSTNUM"],
                         skiprows=1)
    df_web.columns = df_web.columns.str.strip().str.upper()
    print(f"[Web_orders]\t\tDimension: {df_web.shape[0]} filas × {df_web.shape[1]} columnas")
    display(df_web.head(5))
    # ── Products
    df_prod = pd.read_csv("products.txt")
    df_prod.columns = df_prod.columns.str.strip().str.upper()
    print(f"[Products]\t\tDimension: {df_prod.shape[0]} filas × {df_prod.shape[1]} columnas")
    display(df_prod.head(5))
    return df_cat, df_web, df_prod

df_cat, df_web, df_prod = extract()


# ## 1.1.-Analisis_Exploratorio
# 
# [Inicio](#Indice)

# In[291]:


# ─────────────────────────────────────────────
def eda(df_cat, df_web, df_prod):
    print("\n============================================================")
    print("  PASO 2: ANÁLISIS EXPLORATORIO DE DATOS (EDA)")
    print("=============================================================")
    for name, df in [("Catalog_Orders", df_cat), ("Web_orders", df_web), ("Products", df_prod)]:
        print(f"\n{'─'*60}")
        print(f"  Dataset: {name}")
        print(f"{'─'*60}\n")
        print(f"  Tipos de datos:\n  {'─'*25}")
        print(df.dtypes)
        print(f"\n  Valores nulos por columna:\n  {'─'*25}")
        nulls = df.isnull().sum()
        print(f"{nulls[nulls > 0] if nulls.sum() > 0 else '    Ninguno'}")
        print(f"\n  Valores vacios por columna:\n  {'─'*25}")
        vacios = df.apply(lambda x: x.astype(str).str.strip() == '').sum()
        print(f"{vacios[vacios > 0] if vacios.sum() > 0 else '    Ninguno'}")
        print(f"\n  Valores únicos por columna:\n  {'─'*30}")
        for col in df.columns:
            print(f"    {col:20s}: {df[col].nunique()} únicos")
        print(f"\n Estadísticas numéricas ({name}):\n  {'─'*40}")
        numeric_cols = df.select_dtypes(include=[np.number])
        desc = df.describe(include=[np.number])
        # Solo varianza de columnas numéricas
        desc.loc['var'] = numeric_cols.var()
        desc.loc['range'] = numeric_cols.max() - numeric_cols.min()
        display(desc)
        print(f"\n Estadísticas categóricas ({name}):\n  {'─'*40}")
        display(df.describe(include=["object"]))

eda(df_cat, df_web, df_prod)    


# In[292]:


import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="dark", rc={
    "figure.facecolor": "#0d0d0d", 
    "axes.facecolor": "#0d0d0d", 
    "axes.labelcolor": "#888888",  # Color de etiquetas X e Y
    "axes.edgecolor": "#444444",   # Color de las líneas de los ejes
    "xtick.color": "#888888",      # Color de los números en X
    "ytick.color": "#888888",      # Color de los números en Y
    "text.color": "#FFFFFF",       # Color del título y texto general
    "axes.grid": True, 
    "grid.alpha": 0.1
})

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 15))
plt.subplots_adjust(hspace=0.8)
#------------------ CATALOG
cat_prod_type_counts = df_cat['CATALOG'].value_counts().head(10).reset_index(); cat_prod_type_counts['Source'] = 'Catalog Orders'
top_categories = cat_prod_type_counts['CATALOG'].tolist()
web_prod_type_counts = df_web[df_web['CATALOG'].isin(top_categories)]['CATALOG'].value_counts().reset_index(); 
web_prod_type_counts['Source'] = 'Web Orders'
prod_type_df = pd.concat([cat_prod_type_counts, web_prod_type_counts])

sns.barplot(data=prod_type_df,x='CATALOG',y='count',hue='Source',hue_order=['Catalog Orders', 'Web Orders'],order=top_categories,
            palette={'Catalog Orders':'#1c61ab','Web Orders':'#23a075'}, edgecolor='black', width=0.7, ax=ax1)
ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha='right')
ax1.set_title('PEDIDOS POR TIPO PRODUCTO (CATALOG)', loc='left', pad=40)
ax1.set_xlabel('Tipo Producto'); ax1.set_ylabel('Pedidos')
ax1.legend(loc='upper left', bbox_to_anchor=(0, 1.2), frameon=False, fontsize=12)
#------------------ DATE_YEAR
df_cat['DATE_YEAR'] = pd.to_datetime(df_cat['DATE'], format='%m/%y/%d %H:%M:%S', errors='coerce').dt.year
cat_date_counts = df_cat['DATE_YEAR'].value_counts().sort_index().reset_index(); cat_date_counts['Source'] = 'Catalog Orders'
df_web['DATE_YEAR'] = pd.to_datetime(df_web['DATE'], format='%d/%m/%Y %H:%M:%S', errors='coerce').dt.year
web_date_counts = df_web['DATE_YEAR'].value_counts().sort_index().reset_index(); web_date_counts['Source'] = 'Web Orders'
date_orders_df = pd.concat([cat_date_counts, web_date_counts])

sns.barplot(data=date_orders_df,x='DATE_YEAR',y='count',hue='Source',hue_order=['Catalog Orders', 'Web Orders'],
            palette={'Catalog Orders':'#1c61ab','Web Orders':'#23a075'}, edgecolor='black', width=0.7, ax=ax2)
ax2.set_title('PEDIDOS POR AÑO (DATE)', loc='left', pad=40)
ax2.set_xlabel('Año'); ax2.set_ylabel('Pedidos')
ax2.legend(loc='upper left', bbox_to_anchor=(0, 1.2), frameon=False, fontsize=12)
#------------------- QTY
df_cat['QTY_NORM'] = pd.to_numeric(df_cat['QTY'], errors='coerce')
df_web['QTY_NORM'] = pd.to_numeric(df_web['QTY'], errors='coerce')
cat_qty_counts = df_cat['QTY_NORM'].value_counts().reset_index(); cat_qty_counts['Source'] = 'Catalog Orders'
web_qty_counts = df_web['QTY_NORM'].value_counts().reset_index(); web_qty_counts['Source'] = 'Web Orders'
prod_qty_df = pd.concat([cat_qty_counts, web_qty_counts])

sns.barplot(data=prod_qty_df,x='QTY_NORM',y='count',hue='Source',hue_order=['Catalog Orders', 'Web Orders'],
            palette={'Catalog Orders':'#1c61ab','Web Orders':'#23a075'}, edgecolor='black', width=0.7, ax=ax3)
ax3.set_title('PEDIDOS POR CANTIDAD PRODUCTO (QTY)', loc='left', pad=40)
ax3.set_xlabel('Cantidad Producto'); ax3.set_ylabel('Pedidos')
ax3.legend(loc='upper left', bbox_to_anchor=(0, 1.2), frameon=False, fontsize=12)
#--------------------
sns.despine() 
plt.show()


# ## 1.2.-Analisis_de_Calidad_de_datasets
# 

# ### 1.2.1.-Formato_de_fechas_incompatibles_(DATE)
# [Inicio](#Indice)

# In[293]:


#----------------------------------------------------------------------------
#-------- CAMPO DATE: FORMATO DE FECHAS INCOMPATIBLES
#----------------------------------------------------------------------------

# Catálogo de patrones 
DATE_PATTERNS: dict[str, tuple[str, str | None]] = {
    "M/YY/D":    (r"^\d{1,2}/\d{2}/\d{1,2}(\s00:00:00)?$",  "%m/%y/%d"),
    "D/M/YYYY":  (r"^\d{1,2}/\d{1,2}/\d{4}(\s00:00:00)?$",  "%d/%m/%Y"),
    "MM/DD/YYYY":(r"^\d{1,2}/\d{1,2}/\d{4}(\s00:00:00)?$",  "%m/%d/%Y"),
    "YYYY-MM-DD":(r"^\d{4}-\d{2}-\d{2}$",                    "%Y-%m-%d"),
    "DD-MM-YYYY":(r"^\d{2}-\d{2}-\d{4}$",                    "%d-%m-%Y"),
    "MM-DD-YYYY":(r"^\d{2}-\d{2}-\d{4}$",                    "%m-%d-%Y"),
    "DD/MM/YY":  (r"^\d{1,2}/\d{1,2}/\d{2}(\s00:00:00)?$",  "%d/%m/%y"),
}
MATCH_THRESHOLD = 0.95

# Regex match para validar fomato de fecha
def match_patterns(series: pd.Series,patterns: dict = DATE_PATTERNS) -> dict:
    n = series.dropna().shape[0]
    results = {}
    for name, (regex, fmt) in patterns.items():
        count = series.dropna().str.match(regex).sum()
        pct   = count / n if n > 0 else 0.0
        results[name] = {
            "count":        int(count),
            "pct":          round(pct * 100, 1),
            "is_candidate": pct >= MATCH_THRESHOLD,
            "fmt":          fmt,
        }
    return results

# Desambiguación semántica
def disambiguate(series: pd.Series, candidates: list[str]) -> str | None:
    clean = (series.dropna().astype(str).str.replace(r'\s+00:00:00$','',regex=True).str.strip())
    # Extraer los tres componentes numéricos
    extracted = clean.str.extract(r'^(\d+)[/\-](\d+)[/\-](\d+)$')
    if extracted.empty:
        return candidates[0]

    p1 = pd.to_numeric(extracted[0], errors='coerce')
    p2 = pd.to_numeric(extracted[1], errors='coerce')
    p3 = pd.to_numeric(extracted[2], errors='coerce')
    p1_max = int(p1.max()) if p1.notna().any() else 0
    p2_max = int(p2.max()) if p2.notna().any() else 0
    p3_max = int(p3.max()) if p3.notna().any() else 0

    # Regla 1: p2 con valores > 31 → es el año → M/YY/D
    if p2_max > 31 and "M/YY/D" in candidates:
        return "M/YY/D"
    # Regla 2: p3 con 4 dígitos (> 999) → es YYYY → p1=D, p2=M
    if p3_max > 999 and "D/M/YYYY" in candidates:
        # Confirmar: si p1 max > 12, p1 es el día → D/M/YYYY
        if p1_max > 12:
            return "D/M/YYYY"
        # Si p1_max ≤ 12 es ambiguo D/M o M/D, pero D/M/YYYY es el más común
        # en datos europeos — se señala la ambigüedad pero se elige D/M/YYYY
        return "D/M/YYYY ⚠ ambiguo con MM/DD/YYYY"
    # Regla 3: p1 max > 12 → solo puede ser el día → D/M/...
    if p1_max > 12:
        matches_with_d_first = [c for c in candidates if c.startswith("D/")]
        return matches_with_d_first[0] if matches_with_d_first else candidates[0]
    return None


def detect_date_format(series: pd.Series,name: str = "campo",patterns: dict = DATE_PATTERNS,verbose: bool = True) -> str | None:
    if verbose:
        print(f"\n{'─'*55}")
        print(f"  {name}  ({series.notna().sum()} valores no nulos)")
        print(f"{'─'*55}")
        print(f"  {'Patrón':<15} {'Coincide':>8}  {'%':>6}  {'Estado'}")
        print(f"  {'─'*15} {'─'*8}  {'─'*6}  {'─'*20}")

    # Paso 1: match por regex
    results  = match_patterns(series, patterns)
    candidates = [n for n, v in results.items() if v["is_candidate"]]
    if verbose:
        for pat_name, vals in results.items():
            status = "✓ candidato" if vals["is_candidate"] else ""
            print(f"  {pat_name:<15} {vals['count']:>8}  {vals['pct']:>5.1f}%  {status}")

    # Paso 2: desambiguar si hay más de un candidato
    if len(candidates) == 0:
        detected = None
        note = "✗ NINGÚN patrón supera el umbral"
    elif len(candidates) == 1:
        detected = candidates[0]
        note = f"✓ formato detectado: {detected}"
    else:
        # Verificar si los candidatos comparten el mismo regex (ambigüedad estructural)
        regexes = [patterns[c][0] for c in candidates]
        if len(set(regexes)) < len(candidates):
            detected = disambiguate(series, candidates)
            note = f"⚠ ambigüedad → desambiguado: {detected}"
        else:
            detected = candidates[0]
            note = f"⚠ múltiples candidatos distintos: {candidates}"
    if verbose:
        print(f"\n  {note}")

    return detected


def validate_date_format(datasets: dict[str, pd.Series],patterns: dict = DATE_PATTERNS) -> pd.DataFrame:
    print("\n============================================================")
    print("  PASO 2.1: ANÁLISIS DE FORMATO DE FECHAS (DATE) ")
    print("=============================================================")
    rows = []
    detected_formats = {}
    for ds_name, series in datasets.items():
        fmt = detect_date_format(series, name=ds_name, verbose=True)
        sample = series.dropna().iloc[0] if series.notna().any() else "—"
        detected_formats[ds_name] = fmt
        rows.append({"Dataset": ds_name, "Formato": fmt, "Ejemplo": sample})

    return pd.DataFrame(rows)


summary = validate_date_format({"Catalog_Orders": df_cat["DATE"], "Web_Orders": df_web["DATE"]})
print("\n Ejemplos:")
print(summary.to_string(index=False))


# ### 1.2.2.-Codigo_del_producto_invalido_(PCODE)
# [Inicio](#Indice)

# In[294]:


#----------------------------------------------------------------------------
#-------- CAMPO PCODE: ERRORES TIPOGRÁFICOS E INTEGRIDAD
#----------------------------------------------------------------------------
def validate_product_code (df_cat,df_web, df_prod):
    # Conjunto de PCODEs válidos (referencia en Products)
    VALID_PCODES = set(df_prod['PCODE'].str.strip())
    print("\n============================================================")
    print("  PASO 2.1: ANÁLISIS DE CODIGO PRODUCTO (PCODE) ")
    print("=============================================================")
    for name, df in [("Catalog_Orders", df_cat), ("Web_Orders", df_web)]:
        pcodes = df['PCODE'].astype(str).str.strip()
         # Patrón esperado: 2 letras mayúsculas + 4 dígitos
        valid_pattern = pcodes.str.match(r'^[A-Z]{2}\d{4}$')
        invalid_pattern = ~valid_pattern
         # Error específico: letra O en lugar de dígito 0
        o_error = pcodes.str.match(r'^[A-Z]{2}\d*O\d*$')
         # Prefijo en minúsculas
        lowercase_prefix = pcodes.str.match(r'^[a-z]{2}\d{4}$')
         # Caracteres especiales
        special_chars = pcodes.str.contains(r'[^A-Za-z0-9]', na=False)
         # Integridad referencial: PCODE no existe en Products
        not_in_products = ~pcodes.isin(VALID_PCODES)
        print(f"\n{'─'*55}")
        print(f" {name} — errores en PCODE:")
        print(f"{'─'*55}")
        print(f"  * Patrón inválido [A-Z]{{2}}\\d{{4}}: {invalid_pattern.sum()} filas")
        print(f"  * Letra O en lugar de 0   : {o_error.sum()} filas")
        print(f"  * Prefijo en minúsculas   : {lowercase_prefix.sum()} filas")
        print(f"  * Caracteres especiales   : {special_chars.sum()} filas")
        print(f"  * No existe en Products.txt   : {not_in_products.sum()} filas  ← INTEGRIDAD REFERENCIAL")
        # Mostrar ejemplos de cada tipo
        if invalid_pattern.sum() > 0:
            print(f"\n  Patrón inválido: {df[invalid_pattern]['PCODE'].unique()[:10].tolist()}")
        if o_error.sum() > 0:
            print(f"  Letra O en lugar de 0: {df[o_error]['PCODE'].unique()[:8].tolist()}")
        if lowercase_prefix.sum() > 0:
            print(f"  Prefijo en minúsculas: {df[lowercase_prefix]['PCODE'].unique()[:5].tolist()}")
        if special_chars.sum() > 0:
            print(f"  Caracteres especiales: {df[special_chars]['PCODE'].unique()[:5].tolist()}")
        pcodes_not_in_products_counts = df[not_in_products]['PCODE'].value_counts()
        pcodes_not_in_products_lst = list(pcodes_not_in_products_counts.head(100).items())
        print(f"  PCODEs no existentes en Products {len(pcodes_not_in_products_counts)}:\n  {pcodes_not_in_products_lst}")

validate_product_code (df_cat,df_web,df_prod)


# ### 1.2.3.-Numero_de_cliente_con_representaciones_heterogeneas_(CUSTNUM)
# [Inicio](#Indice)

# In[295]:


#----------------------------------------------------------------------------
#-------- CAMPO CUSTNUM: REPRESENTACIONES HETEROGENEAS
#----------------------------------------------------------------------------
def validate_customer_number (df_cat,df_web, df_prod):
    print("\n============================================================")
    print("  PASO 2.1: ANÁLISIS DE NÚMERO CLIENTE (CUSTNUM) ")
    print("=============================================================")
    # Catalog: numérico
    cat_cust_numeric = pd.to_numeric(df_cat['CUSTNUM'], errors='coerce').notna().sum()
    print(f"\n{'─'*60} \nCatalog_Orders — representaciones heterogéneas en CUSTNUM:\n{'─'*60}")
    print(f"\n  Catalog custnum — valores numéricos : {cat_cust_numeric} / {len(df_cat)}")
    print(f"""  Catalog custnum — rango: {pd.to_numeric(df_cat['CUSTNUM'], errors='coerce').min():.0f} – {pd.to_numeric(df_cat['CUSTNUM'], errors='coerce').max():.0f}""")

    # Web: texto con patrón "Apellido, Título Nombre"
    pattern_name = r'^[A-Za-z\-]+,\s*(Mr\.|Ms\.|Mrs\.|Dr\.)?\s*.+'
    web_name_pattern = df_web['CUSTNUM'].str.match(pattern_name, na=False).sum()
    print(f"\n{'─'*60} \nWeb_Orders — representaciones heterogéneas en CUSTNUM:\n{'─'*60}")
    print(f"\n  Web CUSTNUM — patrón 'Apellido, Título Nombre': {web_name_pattern} / {len(df_web)}")
    print(f"  Web CUSTNUM — clientes únicos: {df_web['CUSTNUM'].nunique()}")
    unique_values = pd.Series(df_web['CUSTNUM'].unique()).sort_values()
    unique_values_lst = list(unique_values.head(20).items())
    print(f"  {unique_values_lst}")

validate_customer_number (df_cat,df_web, df_prod)


# ### 1.2.4.-Cantidad_del_producto_con_valores_heterogeneos_(QTY)
# [Inicio](#Indice)

# In[296]:


#----------------------------------------------------------------------------
#-------- CAMPO QTY: VALORES HETEROGENEOS
#----------------------------------------------------------------------------
def validate_product_quantity(catalog,web):
    print("\n============================================================")
    print("  PASO 2.1: ANÁLISIS DE CANTIDAD DEL PRODUCTO (QTY) ")
    print("=============================================================")
    for name, df in [("Catalog_Orders", catalog), ("Web_Orders", web)]:
        qty = pd.to_numeric(df['QTY'], errors='coerce')
        print(f"\n{'─'*60} \n{name} — valores heterogéneas en QTY. Tipo de dato: {df['QTY'].dtype}:\n{'─'*60}")
        # Valores no numéricos
        non_numeric = df['QTY'].apply(
            lambda x: not str(x).strip().replace('.','',1).lstrip('-').isdigit()
            if pd.notna(x) else False
        ).sum()
        vacios = df['QTY'].apply(lambda x: str(x).strip() == '').sum()
        qty_lst = list(df['QTY'].value_counts(dropna=False).items())
        print(f"  Valores únicos : {qty_lst}")
        print(f"  No numéricos   : {non_numeric}")
        print(f"  Vacios   : {non_numeric}")

validate_product_quantity(df_cat,df_web)            


# ### 1.2.5.-Tipo_de_producto_con_errores_ortograficos_(CATALOG)
# [Inicio](#Indice)

# In[297]:


#----------------------------------------------------------------------------
#-------- CAMPO CATALOG: VALORES NO PERMITIDOS Y ERRORES DE ORTOGRAFÍA
#----------------------------------------------------------------------------

from pyvis.network import Network
from IPython.display import display, IFrame
import seaborn as sns
import matplotlib.pyplot as plt
from polyfuzz.models import TFIDF

def plot_interactive_product_types(df_results):
    group_counts = df_results['Group'].value_counts()
    noisy_groups = group_counts[group_counts > 0].index
    df_filtered = df_results[df_results['Group'].isin(noisy_groups)]
    net = Network(height="600px", width="100%", bgcolor="#222222", font_color="white", notebook=True, cdn_resources='remote')
    for _, row in df_filtered.iterrows():
        source = row['Group']
        target = row['From']
        net.add_node(source, label=source, color="#00ffcc", size=20)
        if source != target:
            net.add_node(target, label=target, color="#ff9900", size=12)
            grosor_fino = row['Similarity']*2 
            net.add_edge(source, target, width=grosor_fino, title=f"Similitud: {row['Similarity']:.2f}")
    net.show("prod_types_map.html")
    return IFrame(src="prod_types_map.html", width="100%", height="650px")

def plot_group_product_types(results):
    plt.figure(figsize=(10, 4))
    #sns.set_style("whitegrid")
    # Top 10 grupos para visualizar Grupos de proveedores con mayor variantes
    top_groups = results['Group'].value_counts().head(10).reset_index()
    top_groups.columns = ['Grupo Principal', 'Num_Variantes']
    ax = sns.barplot(data=top_groups, y='Grupo Principal', x='Num_Variantes', palette='viridis', width=0.8)
    for i in ax.containers:
        ax.bar_label(i, padding=3)
    plt.title(f"Top 10 Grupos de Suppliers con más variantes", fontsize=12, pad=20)
    plt.xlabel("Cantidad de variantes detectadas")
    plt.ylabel("Proveedor Principal")
    sns.despine(left=True, bottom=True) 
    plt.show()

"""
    Detecta automáticamente grupos de valores similares en el campo CATALOG
    usando PolyFuzz con el modelo TF-IDF (n-gramas de caracteres).
    Args:
        df              : DataFrame fuente (Catalog_Orders o combinado)
        column          : nombre de la columna a analizar (default: 'CATALOG')
        sim_threshold   : similitud mínima para incluir en el resultado (default: 0.5)
        group_threshold : similitud mínima para PolyFuzz.group() (default: 0.5)

    Returns:
        pd.DataFrame con columnas: From, To, Similarity, Group, Frequency
"""

def analyze_product_types(df, column, sim_threshold:float=0.85, group_threshold:float=0.5):
    unique_raw = df[column].unique().tolist()
    unique_list = [
            v for v in df[column].unique()
            if isinstance(v, str)       # ← excluye np.nan (que es float)
            and v.strip() != ''         # ← excluye strings vacíos / espacios
            and len(v.strip()) >= 3     # ← excluye strings demasiado cortos
    ]
    print(f"Valores únicos (raw):   {len(unique_list)}")
    # PolyFuzz TF-IDF. TFIDF(min_similarity=0): retorna el mejor match aunque la similitud sea baja
    print("[PolyFuzz TF-IDF] Calculando similitudes…")
    model = PolyFuzz(TFIDF(min_similarity=0))
    model.match(unique_list, unique_list)
    # group(): agrupa cadenas similares automáticamente. Link_min_similarity=0.5: umbral para formar el cluster
    model.group(link_min_similarity=group_threshold)
    results = model.get_matches()
    # Enriquecer con frecuencia
    freq = df[column].value_counts()
    results['Frequency'] = results['From'].map(freq).fillna(0).astype(int)
    print("\n[Grupos semánticos descubiertos]")
    print(f"  {'Grupo (base)':<20}  {'Miembros'}")
    print(f"  {'─'*20}  {'─'*50}")
    for g, gdf in results.groupby('Group'):
        members = sorted(gdf['From'].tolist())
        if len(members) > 1:
            variants = [m for m in members if m != g]
            print(f"  {g:<20}  base + variantes: {variants}")
    # Filtrar para retornar solo pares con variantes ────────────────
    # NOTA: con TF-IDF en auto-match, Similarity = 1.0 para todos (self-match).
    # El criterio útil es: From != Group (es una variante, no el canonical)
    # El umbral sim_threshold se aplica para excluir ruido sin relación
    duplicates = results[(results['Similarity'] >= sim_threshold) &(results['From'] != results['Group'])].copy()
    print(f"\n[Resultado] {len(duplicates)} pares variante→canonical encontrados")
    return duplicates

# Combinar Tipos de Productos (CATALOG) de ambos datasets de ordener
df_orders = pd.concat([df_cat[['CATALOG']], df_web[['CATALOG']]],ignore_index=True)
df_dup_product_types = analyze_product_types(df_orders, 'CATALOG')
print(df_dup_product_types.head(5))
plot_group_product_types(df_dup_product_types)
display(plot_interactive_product_types(df_dup_product_types)) 


# ### 1.2.6.-Proveedores_de_productos_con_sinonimos_de_sufijos_legales_(SUPPLIER)
# [Inicio](#Indice)

# In[298]:


#----------------------------------------------------------------------------------
#-------- CAMPO SUPPLIER: IDENTIFICAR GRUPOS DE SUPPLIERS CON EL MISMO PREFIJO BASE
#----------------------------------------------------------------------------------

from pyvis.network import Network
from IPython.display import display, IFrame
import seaborn as sns
import matplotlib.pyplot as plt
from polyfuzz.models import TFIDF

def plot_interactive_suppliers(df_results):
    group_counts = df_results['Group'].value_counts()
    noisy_groups = group_counts[group_counts > 0].index
    df_filtered = df_results[df_results['Group'].isin(noisy_groups)]
    net = Network(height="600px", width="100%", bgcolor="#222222", font_color="white", notebook=True, cdn_resources='remote')
    for _, row in df_filtered.iterrows():
        source = row['Group']
        target = row['From']
        net.add_node(source, label=source, color="#00ffcc", size=20)
        if source != target:
            net.add_node(target, label=target, color="#ff9900", size=12)
            grosor_fino = row['Similarity']*2 
            net.add_edge(source, target, width=grosor_fino, title=f"Similitud: {row['Similarity']:.2f}")
    net.show("supplier_map.html")
    return IFrame(src="supplier_map.html", width="100%", height="650px")

def plot_group_suppliers(results):
    plt.figure(figsize=(10, 6))
    # Top 10 grupos para visualizar Grupos de proveedores con mayor variantes
    top_groups = results['Group'].value_counts().head(100).reset_index()
    top_groups.columns = ['Grupo Principal', 'Num_Variantes']
    ax = sns.barplot(data=top_groups, y='Grupo Principal', x='Num_Variantes', palette='viridis')
    for i in ax.containers:
        ax.bar_label(i, padding=3)
    plt.title(f"Top 10 Grupos de Suppliers con más variantes", fontsize=12, pad=20)
    plt.xlabel("Cantidad de variantes detectadas")
    plt.ylabel("Proveedor Principal")
    sns.despine(left=True, bottom=True) # Quita bordes innecesarios
    plt.show()

def analyze_suppliers(df, column, sim_threshold: float=0.85, group_threshold:float=0.5):
    print("\n============================================================")
    print("  PASO 2.1: ANÁLISIS DE PROVEEDORES ")
    print("=============================================================")
    unique_list = df[column].unique().tolist()
    unique_list = [
        v for v in df[column].unique()
        if isinstance(v, str)       # ← excluye np.nan (que es float)
        and v.strip() != ''         # ← excluye strings vacíos / espacios
        and len(v.strip()) >= 3     # ← excluye strings demasiado cortos
    ]
    # Modelo PolyFuzz usa TF-IDF para encontrar similitudes gramaticales. Retorna el mejor match aunque la similitud sea baja
    print("[PolyFuzz TF-IDF] Calculando similitudes…")
    model = PolyFuzz(TFIDF(min_similarity=0))
    model.match(unique_list, unique_list)
    # Crear columna 'Group' en los matches basada en la similitud. Agrupa cadenas similares automáticamente
    # link_min_similarity=0.5: umbral para formar el cluster
    model.group(link_min_similarity=group_threshold)
    results = model.get_matches()
    # Enriquecer con frecuencia
    freq = df[column].value_counts()
    results['Frequency'] = results['From'].map(freq).fillna(0).astype(int)
    print("\n[Grupos semánticos descubiertos]")
    print(f"  {'Grupo (base)':<20}  {'Miembros'}")
    print(f"  {'─'*20}  {'─'*50}")
    for g, gdf in results.groupby('Group'):
        members = sorted(gdf['From'].tolist())
        if len(members) > 1:
            variants = [m for m in members if m != g]
            print(f"  {g:<20}  base + variantes: {variants}")
    # Filtrar para retornar solo pares con variantes ────────────────
    # NOTA: con TF-IDF en auto-match, Similarity = 1.0 para todos (self-match).
    # El criterio útil es: From != Group (es una variante, no el canonical)
    #duplicates = results[(results['Similarity'] >= 0.85) &(results['From'] != results['Group'])]
    duplicates = results[(results['Similarity'] >= sim_threshold) &(results['From'] != results['Group'])].copy()
    print(f"\n[Resultado] {len(duplicates)} pares variante→canonical encontrados")
    return duplicates

df_dup_suppliers = analyze_suppliers(df_prod, 'SUPPLIER')
plot_group_suppliers(df_dup_suppliers)
display(plot_interactive_suppliers(df_dup_suppliers)) 


# 

# # PASO_2:_TRANSFORMACION_DE_DATOS
# [Inicio](#Indice)

# In[299]:


# ─────────────────────────────────────────────
#  PASO 2: TRANSFORMACIÓN DE DATOS
# ─────────────────────────────────────────────

# ══════════════════════════════════════════════════════════════════
#  T1. NORMALIZACIÓN DE FECHAS (DATE)
#      Problema: Catalog usa M/YY/D, Web usa D/M/YYYY → formatos distintos
#      Solución: parsear cada fuente con su formato real y estandarizar a datetime
# ══════════════════════════════════════════════════════════════════
def transform_dates(df_cat: pd.DataFrame, df_web: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n============================================================")
    print("  T1: NORMALIZACIÓN DE FECHAS (DATE)")
    print("============================================================")

    # Catalog: formato M/YY/D HH:MM:SS (ej. 1/98/3 00:00:00 = 03-Jan-1998)
    df_cat = df_cat.copy()
    df_cat['DATE'] = pd.to_datetime(
        df_cat['DATE'].astype(str).str.strip(),
        format='%m/%y/%d %H:%M:%S',
        errors='coerce'
    )
    cat_nulls = df_cat['DATE'].isna().sum()
    print(f"  [Catalog_Orders] Fechas inválidas tras parseo: {cat_nulls}")

    # Web: formato D/M/YYYY HH:MM:SS (ej. 15/03/2001 00:00:00)
    df_web = df_web.copy()
    df_web['DATE'] = pd.to_datetime(
        df_web['DATE'].astype(str).str.strip(),
        format='%d/%m/%Y %H:%M:%S',
        errors='coerce'
    )
    web_nulls = df_web['DATE'].isna().sum()
    print(f"  [Web_Orders]     Fechas inválidas tras parseo: {web_nulls}")

    # Imputar fechas nulas con la mediana del dataset
    for name, df in [("Catalog", df_cat), ("Web", df_web)]:
        nulos = df['DATE'].isna().sum()
        if nulos > 0:
            fechas_validas = df['DATE'].dropna().sort_values()
            if len(fechas_validas) == 0:
                print(f"  [{name}] ⚠ Todas las fechas son nulas — no se puede imputar mediana")
                continue
            mediana = fechas_validas.iloc[len(fechas_validas) // 2]
            df['DATE'] = df['DATE'].fillna(mediana)
            print(f"  [{name}] {nulos} fechas nulas imputadas con mediana: {mediana.date()}")

    print(f"\n  ✓ Catalog rango fechas: {df_cat['DATE'].min().date()} → {df_cat['DATE'].max().date()}")
    print(f"  ✓ Web rango fechas:     {df_web['DATE'].min().date()} → {df_web['DATE'].max().date()}")
    return df_cat, df_web


# ══════════════════════════════════════════════════════════════════
#  T2. NORMALIZACIÓN DE PCODE (Código de Producto)
#      Problemas: letra 'O' en lugar de '0', prefijo en minúsculas,
#                 caracteres especiales, PCODEs inexistentes en Products
#      Solución: corrección tipográfica + validación referencial
# ══════════════════════════════════════════════════════════════════
def transform_pcode(df_cat: pd.DataFrame, df_web: pd.DataFrame,
                    df_prod: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n============================================================")
    print("  T2: NORMALIZACIÓN DE PCODE (Código de Producto)")
    print("============================================================")

    VALID_PCODES = set(df_prod['PCODE'].astype(str).str.strip().str.upper())

    def fix_pcode(series: pd.Series) -> pd.Series:
        s = series.astype(str).str.strip()
        # Paso 1: Convertir a mayúsculas
        s = s.str.upper()
        # Paso 2: Eliminar caracteres especiales (conservar solo A-Z y dígitos)
        s = s.str.replace(r'[^A-Z0-9]', '', regex=True)
        # Paso 3: Reemplazar 'O' por '0' en la parte numérica (posiciones 2-5)
        def fix_o(val):
            if isinstance(val, str) and len(val) >= 6:
                prefix = val[:2]
                suffix = val[2:]
                suffix = suffix.replace('O', '0')
                return prefix + suffix
            return val
        s = s.apply(fix_o)
        return s

    for name, df in [("Catalog_Orders", df_cat), ("Web_Orders", df_web)]:
        original = df['PCODE'].copy()
        df['PCODE'] = fix_pcode(df['PCODE'])
        # Marcar los que siguen sin existir en Products como NaN
        not_valid = ~df['PCODE'].isin(VALID_PCODES)
        invalidos = not_valid.sum()
        df.loc[not_valid, 'PCODE'] = np.nan
        corregidos = (original != df['PCODE']).sum()
        print(f"  [{name}] PCODEs corregidos tipográficamente: {corregidos}")
        print(f"  [{name}] PCODEs inválidos (→ NaN, sin match en Products): {invalidos}")

    print(f"\n  ✓ Catalog PCODEs nulos tras limpieza: {df_cat['PCODE'].isna().sum()}")
    print(f"  ✓ Web PCODEs nulos tras limpieza:     {df_web['PCODE'].isna().sum()}")
    return df_cat, df_web


# ══════════════════════════════════════════════════════════════════
#  T3. NORMALIZACIÓN DE QTY (Cantidad)
#      Problema: mezcla de enteros y texto no numérico
#      Solución: coerción numérica, valores negativos → abs, nulos → mediana
# ══════════════════════════════════════════════════════════════════
def transform_qty(df_cat: pd.DataFrame, df_web: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n============================================================")
    print("  T3: NORMALIZACIÓN DE QTY (Cantidad de Producto)")
    print("============================================================")

    for name, df in [("Catalog_Orders", df_cat), ("Web_Orders", df_web)]:
        original_non_numeric = df['QTY'].apply(
            lambda x: not str(x).strip().lstrip('-').replace('.', '', 1).isdigit()
            if pd.notna(x) else False
        ).sum()
        # Convertir a numérico
        df['QTY'] = pd.to_numeric(df['QTY'], errors='coerce')
        # Valores negativos: convertir a positivo (asumimos error de signo)
        negativos = (df['QTY'] < 0).sum()
        df['QTY'] = df['QTY'].abs()
        # Valores nulos: imputar con mediana
        nulos = df['QTY'].isna().sum()
        mediana_qty = df['QTY'].median()
        df['QTY'] = df['QTY'].fillna(mediana_qty).astype(int)
        print(f"  [{name}] No numéricos coercionados: {original_non_numeric}")
        print(f"  [{name}] Negativos → abs:           {negativos}")
        print(f"  [{name}] Nulos → mediana ({mediana_qty:.0f}):    {nulos}")

    print(f"\n  ✓ QTY Catalog: min={df_cat['QTY'].min()}, max={df_cat['QTY'].max()}, dtype={df_cat['QTY'].dtype}")
    print(f"  ✓ QTY Web:     min={df_web['QTY'].min()}, max={df_web['QTY'].max()}, dtype={df_web['QTY'].dtype}")
    return df_cat, df_web


# ══════════════════════════════════════════════════════════════════
#  T4. NORMALIZACIÓN DE CATALOG (Tipo de Producto)
#      Problema: errores ortográficos y variantes del mismo tipo
#      Solución: PolyFuzz TF-IDF para mapear variantes al canónico
# ══════════════════════════════════════════════════════════════════
def build_catalog_map(df_cat: pd.DataFrame, df_web: pd.DataFrame,
                      sim_threshold: float = 0.80,
                      group_threshold: float = 0.50) -> dict:
    """
    Construye un diccionario {variante → canónico} para la columna CATALOG.
    """
    all_vals = pd.concat([df_cat['CATALOG'], df_web['CATALOG']]).dropna().unique().tolist()
    unique_list = [v for v in all_vals
                   if isinstance(v, str) and v.strip() != '' and len(v.strip()) >= 3]

    model = PolyFuzz(TFIDF(min_similarity=0))
    model.match(unique_list, unique_list)
    model.group(link_min_similarity=group_threshold)
    results = model.get_matches()

    # Crear mapa: variante → grupo canónico
    catalog_map = {}
    for _, row in results.iterrows():
        if row['Similarity'] >= sim_threshold and row['From'] != row['Group']:
            catalog_map[row['From']] = row['Group']

    print(f"  PolyFuzz detectó {len(catalog_map)} variantes a normalizar en CATALOG")
    return catalog_map


def transform_catalog(df_cat: pd.DataFrame, df_web: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n============================================================")
    print("  T4: NORMALIZACIÓN DE CATALOG (Tipo de Producto)")
    print("============================================================")

    # ── Mapa automático generado por PolyFuzz
    catalog_map = build_catalog_map(df_cat, df_web)
    print(catalog_map)
    for name, df in [("Catalog_Orders", df_cat), ("Web_Orders", df_web)]:
        before = df['CATALOG'].copy()
        df['CATALOG'] = df['CATALOG'].astype(str).str.strip()
        df['CATALOG'] = df['CATALOG'].replace(catalog_map)
        df['CATALOG'] = df['CATALOG'].replace({'nan': np.nan, '': np.nan})
        changed = (before != df['CATALOG']).sum()
        print(f"  [{name}] Valores normalizados: {changed}")
        print(f"  [{name}] Valores únicos resultantes: {sorted(df['CATALOG'].dropna().unique())}")

    return df_cat, df_web

# ══════════════════════════════════════════════════════════════════
#  T5. NORMALIZACIÓN DE CUSTNUM (Número de Cliente)
#      Problema: Catalog tiene int, Web tiene "Apellido, Título Nombre"
#      Solución:
#        - Catalog: CUSTNUM numérico → usado directamente como CUSTOMER_ID
#        - Web: parsear nombre → asignar ID numérico que no colisione
#        - DIM_CUSTOMER: unión de ambas fuentes (Catalog con campos NULL)
# ══════════════════════════════════════════════════════════════════
def transform_custnum(df_cat: pd.DataFrame, df_web: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("\n============================================================")
    print("  T5: NORMALIZACIÓN DE CUSTNUM + TABLA DIM_CUSTOMER")
    print("============================================================")

    # ── CATALOG: CUSTNUM ya es numérico → se usa directamente como CUSTOMER_ID
    df_cat = df_cat.copy()
    df_cat['CUSTNUM'] = pd.to_numeric(df_cat['CUSTNUM'], errors='coerce').astype('Int64')

    # Clientes únicos de Catalog (solo tienen ID, sin datos de nombre)
    cat_ids = df_cat['CUSTNUM'].dropna().unique()
    dim_cat_customers = pd.DataFrame({
        'CUSTOMER_ID':       pd.array(sorted(cat_ids), dtype='Int64'),
        'CUSTOMER_NAME_RAW': np.nan,
        'LAST_NAME':         np.nan,
        'TITLE':             np.nan,
        'FIRST_NAME':        np.nan,
        'SOURCE':            'CATALOG'
    })
    print(f"  [Catalog_Orders] Clientes únicos: {len(dim_cat_customers)}")

    # ── WEB: parsear "Apellido, Título Nombre" → (last_name, title, first_name)
    df_web = df_web.copy()

    def parse_customer_name(val):
        """Parsea 'Smith, Mr. John' → (apellido, título, nombre)"""
        if pd.isna(val) or str(val).strip() == '':
            return (np.nan, np.nan, np.nan)
        val = str(val).strip()
        parts = val.split(',', 1)
        last_name  = parts[0].strip() if parts else np.nan
        first_full = parts[1].strip() if len(parts) > 1 else ''
        title_match = re.match(r'^(Mr\.|Ms\.|Mrs\.|Dr\.)\s*(.*)', first_full)
        if title_match:
            title      = title_match.group(1)
            first_name = title_match.group(2).strip()
        else:
            title      = np.nan
            first_name = first_full.strip()
        return (last_name, title, first_name)

    parsed = df_web['CUSTNUM'].apply(parse_customer_name)
    df_web['LAST_NAME']  = [p[0] for p in parsed]
    df_web['TITLE']      = [p[1] for p in parsed]
    df_web['FIRST_NAME'] = [p[2] for p in parsed]

    # Clientes únicos de Web (el nombre raw es la clave natural)
    web_unique = (
        df_web[['CUSTNUM', 'LAST_NAME', 'TITLE', 'FIRST_NAME']]
        .drop_duplicates(subset=['CUSTNUM'])
        .reset_index(drop=True)
    )

    # Asignar CUSTOMER_ID a Web: empieza en max(Catalog IDs) + 1 para no colisionar
    max_cat_id = int(df_cat['CUSTNUM'].dropna().max()) if df_cat['CUSTNUM'].notna().any() else 0
    web_unique.insert(0, 'CUSTOMER_ID', range(max_cat_id + 1, max_cat_id + 1 + len(web_unique)))
    web_unique = web_unique.rename(columns={'CUSTNUM': 'CUSTOMER_NAME_RAW'})
    web_unique['SOURCE'] = 'WEB'
    print(f"  [Web_Orders]     Clientes únicos: {len(web_unique)}")

    # Mapear nombre → CUSTOMER_ID numérico en df_web
    name_to_id = dict(zip(web_unique['CUSTOMER_NAME_RAW'], web_unique['CUSTOMER_ID']))
    df_web['CUSTNUM'] = df_web['CUSTNUM'].map(name_to_id).astype('Int64')
    df_web = df_web.drop(columns=['LAST_NAME', 'TITLE', 'FIRST_NAME'])

    # ── DIM_CUSTOMER: unión de clientes Catalog + Web
    dim_customer = pd.concat([dim_cat_customers, web_unique], ignore_index=True)

    print(f"\n  ✓ DIM_CUSTOMER total: {len(dim_customer)} clientes")
    print(f"    · Catalog (solo ID):  {len(dim_cat_customers)}")
    print(f"    · Web (con nombre):   {len(web_unique)}")
    print(f"\n  Muestra DIM_CUSTOMER (Catalog):")
    display(dim_customer[dim_customer['SOURCE'] == 'CATALOG'].head(3))
    print(f"\n  Muestra DIM_CUSTOMER (Web):")
    display(dim_customer[dim_customer['SOURCE'] == 'WEB'].head(3))

    return df_cat, df_web, dim_customer


# ══════════════════════════════════════════════════════════════════
#  T6. NORMALIZACIÓN DE PRODUCTS (Proveedores)
#      Problema: SUPPLIER con sinónimos de sufijos legales (Ltd, Limited, Corp…)
#      Solución: PolyFuzz para agrupar variantes del mismo proveedor
# ══════════════════════════════════════════════════════════════════
def transform_suppliers(df_prod: pd.DataFrame,
                         sim_threshold: float = 0.85,
                         group_threshold: float = 0.50) -> pd.DataFrame:
    print("\n============================================================")
    print("  T6: NORMALIZACIÓN DE SUPPLIER (Proveedores)")
    print("============================================================")
    df_prod = df_prod.copy()

    unique_list = [v for v in df_prod['SUPPLIER'].dropna().unique()
                   if isinstance(v, str) and v.strip() != '' and len(v.strip()) >= 3]

    model = PolyFuzz(TFIDF(min_similarity=0))
    model.match(unique_list, unique_list)
    model.group(link_min_similarity=group_threshold)
    results = model.get_matches()

    supplier_map = {}
    for _, row in results.iterrows():
        if row['Similarity'] >= sim_threshold and row['From'] != row['Group']:
            supplier_map[row['From']] = row['Group']

    before = df_prod['SUPPLIER'].copy()
    df_prod['SUPPLIER'] = df_prod['SUPPLIER'].replace(supplier_map)
    changed = (before != df_prod['SUPPLIER']).sum()
    print(f"  [Products] Proveedores normalizados: {changed} de {len(df_prod)}")
    print(f"  [Products] Proveedores únicos antes: {before.nunique()}, después: {df_prod['SUPPLIER'].nunique()}")
    return df_prod


# ══════════════════════════════════════════════════════════════════
#  T7. INTEGRACIÓN: FACT_SALES + DIM_PRODUCT + DIM_CATALOG
#      Unifica Catalog_Orders + Web_Orders, hace JOIN con Products
#      para obtener price y cost, y calcula métricas financieras:
#        revenue    = price × qty
#        total_cost = cost  × qty
#        profit     = revenue - total_cost
#
#  DIM_PRODUCT enriquecida con: product_type (TYPE) y product_description (DESCRIP)
#  DIM_CATALOG nueva dimensión: catalog_id + catalog_description (campo CATALOG)
# ══════════════════════════════════════════════════════════════════
def integrate(df_cat: pd.DataFrame, df_web: pd.DataFrame,
              df_prod: pd.DataFrame, dim_customer: pd.DataFrame):
    print("\n============================================================")
    print("  T7: INTEGRACIÓN → FACT_SALES + DIM_PRODUCT + DIM_CATALOG")
    print("============================================================")

    # ── Estandarizar columnas de Catalog_Orders
    df_cat_std = df_cat.rename(columns={
        'ID':      'ORDER_ID',
        'INV':     'INV',
        'PCODE':   'PCODE',
        'DATE':    'ORDER_DATE',
        'CATALOG': 'CATALOG_DESC',   # se usará para FK a DIM_CATALOG
        'QTY':     'QTY',
        'CUSTNUM': 'CUSTOMER_ID'
    }).copy()
    df_cat_std['SOURCE'] = 'CATALOG'

    # ── Estandarizar columnas de Web_Orders
    df_web_std = df_web.rename(columns={
        'ID':      'ORDER_ID',
        'INV':     'INV',
        'PCODE':   'PCODE',
        'DATE':    'ORDER_DATE',
        'CATALOG': 'CATALOG_DESC',
        'QTY':     'QTY',
        'CUSTNUM': 'CUSTOMER_ID'
    }).copy()
    df_web_std['SOURCE'] = 'WEB'

    # ── Unión vertical de ambas fuentes de pedidos
    orders = pd.concat([df_cat_std, df_web_std], ignore_index=True)
    orders['ORDER_DATE']  = pd.to_datetime(orders['ORDER_DATE'])
    orders['QTY']         = orders['QTY'].astype('Int64')
    orders['CUSTOMER_ID'] = orders['CUSTOMER_ID'].astype('Int64')

    # Eliminar duplicados exactos antes del JOIN
    n_before = len(orders)
    orders = orders.drop_duplicates(subset=['ORDER_ID', 'INV', 'PCODE', 'ORDER_DATE', 'CUSTOMER_ID'])
    print(f"  Duplicados eliminados: {n_before - len(orders)}")

    # ────────────────────────────────────────────────────────────────
    #  DIM_CATALOG: valores únicos del campo CATALOG (ya normalizado
    #  por T4) de ambas fuentes de pedidos.
    #  catalog_id          → surrogate key numérico
    #  catalog_description → valor canónico del campo CATALOG
    # ────────────────────────────────────────────────────────────────
    catalogs = (
        orders['CATALOG_DESC']
        .dropna()
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )
    dim_catalog = pd.DataFrame({
        'CATALOG_ID':          range(1, len(catalogs) + 1),
        'CATALOG_DESCRIPTION': catalogs.values
    })
    print(f"\n  ✓ DIM_CATALOG   : {len(dim_catalog)} categorías únicas")
    display(dim_catalog)

    # Mapear CATALOG_DESC → CATALOG_ID en orders (FK hacia dim_catalog)
    cat_desc_to_id = dict(zip(dim_catalog['CATALOG_DESCRIPTION'], dim_catalog['CATALOG_ID']))
    orders['CATALOG_ID'] = orders['CATALOG_DESC'].map(cat_desc_to_id).astype('Int64')

    # ────────────────────────────────────────────────────────────────
    #  DIM_PRODUCT enriquecida:
    #    product_id          → surrogate key
    #    pcode               → código natural (NK)
    #    product_type        → TYPE   de products.txt
    #    product_description → DESCRIP de products.txt
    #    supplier            → SUPPLIER (ya normalizado por T6)
    #    price               → PRICE
    #    cost                → COST
    # ────────────────────────────────────────────────────────────────
    dim_product = df_prod.copy()
    dim_product = dim_product.rename(columns={
        'PCODE':    'PCODE',
        'TYPE':     'PRODUCT_TYPE',
        'DESCRIP':  'PRODUCT_DESCRIPTION',
        'SUPPLIER': 'SUPPLIER',
        'PRICE':    'PRICE',
        'COST':     'COST',
    })
    # Descartar columnas sobrantes del archivo (ID original, etc.)
    keep_cols = ['PCODE', 'PRODUCT_TYPE', 'PRODUCT_DESCRIPTION', 'SUPPLIER', 'PRICE', 'COST']
    dim_product = dim_product[[c for c in keep_cols if c in dim_product.columns]]

    if 'COST' not in dim_product.columns:
        dim_product['COST'] = (dim_product['PRICE'] * 0.60).round(2)
        print("  ⚠ COST no encontrado en Products → estimado como 60% de PRICE")

    dim_product = dim_product.drop_duplicates(subset=['PCODE'])
    dim_product.insert(0, 'PRODUCT_ID', range(1, len(dim_product) + 1))

    # ── JOIN: orders ← dim_product (traer PRICE y COST por PCODE)
    price_ref = dim_product[['PCODE', 'PRICE', 'COST']].dropna(subset=['PCODE'])
    fact = orders.merge(price_ref, on='PCODE', how='left')

    # ── Campos calculados
    fact['REVENUE']    = (fact['PRICE'] * fact['QTY']).round(2)
    fact['TOTAL_COST'] = (fact['COST']  * fact['QTY']).round(2)
    fact['PROFIT']     = (fact['REVENUE'] - fact['TOTAL_COST']).round(2)

    n_sin_precio = fact['PRICE'].isna().sum()
    if n_sin_precio > 0:
        print(f"  ⚠ {n_sin_precio} filas sin PRICE (PCODE sin match en Products) → métricas NaN")

    # ── Columnas finales de FACT_SALES
    #    CATALOG_DESC se reemplaza por CATALOG_ID (FK a DIM_CATALOG)
    fact_sales = fact[[
        'ORDER_ID', 'INV', 'PCODE', 'ORDER_DATE',
        'CATALOG_ID', 'QTY', 'CUSTOMER_ID', 'SOURCE',
        'PRICE', 'COST', 'REVENUE', 'TOTAL_COST', 'PROFIT'
    ]].copy()
    fact_sales.insert(0, 'FACT_ID', range(1, len(fact_sales) + 1))

    print(f"\n  ✓ FACT_SALES    : {len(fact_sales)} filas × {len(fact_sales.columns)} columnas")
    print(f"  ✓ DIM_PRODUCT   : {len(dim_product)} filas × {len(dim_product.columns)} columnas")
    print(f"  ✓ DIM_CATALOG   : {len(dim_catalog)} filas × {len(dim_catalog.columns)} columnas")
    print(f"  ✓ DIM_CUSTOMER  : {len(dim_customer)} filas × {len(dim_customer.columns)} columnas")
    print(f"\n  Resumen financiero:")
    print(f"    Revenue total  : $ {fact_sales['REVENUE'].sum():>12,.2f}")
    print(f"    Costo total    : $ {fact_sales['TOTAL_COST'].sum():>12,.2f}")
    print(f"    Profit total   : $ {fact_sales['PROFIT'].sum():>12,.2f}")
    print("\n  Muestra FACT_SALES:")
    display(fact_sales.head(5))
    print("\n  Muestra DIM_PRODUCT:")
    display(dim_product.head(5))

    return fact_sales, dim_product, dim_catalog, dim_customer


# ─────────────────────────────────────────────
#  ORQUESTADOR DE TRANSFORMACIÓN
# ─────────────────────────────────────────────
def transform(df_cat, df_web, df_prod):
    print("\n============================================================")
    print("  PASO 2: TRANSFORMACIÓN DE DATOS")
    print("============================================================")

    # T1: Fechas
    df_cat, df_web = transform_dates(df_cat, df_web)
    # T2: Código de producto
    df_cat, df_web = transform_pcode(df_cat, df_web, df_prod)
    # T3: Cantidad
    df_cat, df_web = transform_qty(df_cat, df_web)
    # T4: Tipo de producto
    df_cat, df_web = transform_catalog(df_cat, df_web)
    # T5: Número de cliente
    df_cat, df_web, dim_customer = transform_custnum(df_cat, df_web)
    # T6: Proveedores
    df_prod = transform_suppliers(df_prod)
    # T7: Integración
    fact_sales, dim_product, dim_catalog, dim_customer = integrate(df_cat, df_web, df_prod, dim_customer)

    print("\n============================================================")
    print("  ✓ TRANSFORMACIÓN COMPLETADA")
    print("============================================================")
    return fact_sales, dim_product, dim_catalog, dim_customer


fact_sales, dim_product, dim_catalog, dim_customer = transform(df_cat, df_web, df_prod)


# In[ ]:





# # PASO_3:_CARGA_DE_DATOS
# [Inicio](#Indice)

# In[303]:


# ─────────────────────────────────────────────
#  PASO 3: CARGA EN POSTGRESQL (Data Warehouse)
# ─────────────────────────────────────────────

def get_engine():
    """
    Lee las credenciales de PostgreSQL desde variables de entorno (.env):
        PG_HOST, PG_PORT, PG_DB, PG_USER, PG_PASSWORD
    """
    host     = os.getenv("PG_HOST", "10.8.0.13")
    port     = os.getenv("PG_PORT", "5432")
    db       = os.getenv("PG_DB",   "dw_sales")
    user     = os.getenv("PG_USER", "hive")
    password = os.getenv("PG_PASSWORD", "password")
    url = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"
    engine = create_engine(url, echo=False)
    return engine


DDL_SCHEMA = """
-- ── Esquema del Data Warehouse ──────────────────────────────────
CREATE SCHEMA IF NOT EXISTS dw;

-- Tabla dimensión: Catálogo (categoría de los pedidos)
CREATE TABLE IF NOT EXISTS dw.dim_catalog (
    catalog_id          SERIAL PRIMARY KEY,
    catalog_description VARCHAR(100) NOT NULL UNIQUE
);

-- Tabla dimensión: Productos (enriquecida con tipo y descripción)
CREATE TABLE IF NOT EXISTS dw.dim_product (
    product_id          SERIAL PRIMARY KEY,
    pcode               VARCHAR(10)   NOT NULL UNIQUE,
    product_type        VARCHAR(100),
    product_description VARCHAR(255),
    supplier            VARCHAR(255),
    price               NUMERIC(10,2),
    cost                NUMERIC(10,2)
);

-- Tabla dimensión: Clientes (Catalog con solo ID, Web con nombre completo)
CREATE TABLE IF NOT EXISTS dw.dim_customer (
    customer_id       INTEGER PRIMARY KEY,
    customer_name_raw VARCHAR(255),
    last_name         VARCHAR(100),
    title             VARCHAR(10),
    first_name        VARCHAR(100),
    source            VARCHAR(10) CHECK (source IN ('CATALOG', 'WEB'))
);

-- Tabla de hechos: Ventas con métricas calculadas
CREATE TABLE IF NOT EXISTS dw.fact_sales (
    fact_id      SERIAL PRIMARY KEY,
    order_id     VARCHAR(50),
    inv          VARCHAR(50),
    pcode        VARCHAR(10)   REFERENCES dw.dim_product(pcode),
    order_date   DATE,
    catalog_id   INTEGER       REFERENCES dw.dim_catalog(catalog_id),
    qty          INTEGER,
    customer_id  INTEGER       REFERENCES dw.dim_customer(customer_id),
    source       VARCHAR(10)   CHECK (source IN ('CATALOG', 'WEB')),
    price        NUMERIC(10,2),
    cost         NUMERIC(10,2),
    revenue      NUMERIC(12,2),
    total_cost   NUMERIC(12,2),
    profit       NUMERIC(12,2)
);

-- Índices para mejorar rendimiento de consultas analíticas
CREATE INDEX IF NOT EXISTS idx_fact_sales_pcode       ON dw.fact_sales(pcode);
CREATE INDEX IF NOT EXISTS idx_fact_sales_order_date  ON dw.fact_sales(order_date);
CREATE INDEX IF NOT EXISTS idx_fact_sales_customer_id ON dw.fact_sales(customer_id);
CREATE INDEX IF NOT EXISTS idx_fact_sales_catalog_id  ON dw.fact_sales(catalog_id);
CREATE INDEX IF NOT EXISTS idx_fact_sales_source      ON dw.fact_sales(source);
"""


def create_schema(engine):
    """Crea el esquema 'dw' y las tablas si no existen."""
    with engine.connect() as conn:
        for statement in DDL_SCHEMA.split(';'):
            stmt = statement.strip()
            if stmt:
                conn.execute(text(stmt))
        conn.commit()
    print("  ✓ Esquema 'dw' y tablas creadas/verificadas en PostgreSQL")


def load(fact_sales: pd.DataFrame, dim_product: pd.DataFrame,
         dim_catalog: pd.DataFrame, dim_customer: pd.DataFrame):
    print("\n============================================================")
    print("  PASO 3: CARGA EN POSTGRESQL (Data Warehouse)")
    print("============================================================")

    engine = get_engine()

    # ── Paso 1: DROP en orden inverso a las FK (fact primero, dims después)
    #    Usar CASCADE para eliminar también las constraints dependientes
    DROP_ORDER = [
        'dw.fact_sales',
        'dw.dim_product',
        'dw.dim_catalog',
        'dw.dim_customer',
    ]
    with engine.begin() as conn:
        for full_table in DROP_ORDER:
            conn.execute(text(f"DROP TABLE IF EXISTS {full_table} CASCADE"))
    print("  ✓ Tablas anteriores eliminadas (DROP CASCADE)")

    # ── Paso 2: Recrear esquema y tablas con DDL actualizado
    create_schema(engine)

    # ── Paso 3: Preparar DataFrames

    # DIM_CATALOG
    dim_catalog_load = dim_catalog.rename(columns=str.lower).copy()

    # DIM_CUSTOMER
    dim_customer_load = dim_customer.rename(columns=str.lower).copy()
    for col in ['customer_name_raw', 'last_name', 'title', 'first_name', 'source']:
        if col not in dim_customer_load.columns:
            dim_customer_load[col] = np.nan

    # DIM_PRODUCT
    dim_product_load = dim_product.rename(columns=str.lower).copy()
    dim_product_load = dim_product_load.dropna(subset=['pcode'])

    # FACT_SALES
    fact_sales_load = fact_sales.rename(columns=str.lower).copy()
    fact_sales_load['order_date'] = pd.to_datetime(fact_sales_load['order_date']).dt.date

    # Validar integridad referencial en las 3 FKs antes de insertar
    valid_pcodes    = set(dim_product_load['pcode'])
    valid_catalogs  = set(dim_catalog_load['catalog_id'])
    valid_customers = set(dim_customer_load['customer_id'])

    n_before = len(fact_sales_load)
    fact_sales_load = fact_sales_load[
        fact_sales_load['pcode'].isna()       | fact_sales_load['pcode'].isin(valid_pcodes)
    ]
    fact_sales_load = fact_sales_load[
        fact_sales_load['catalog_id'].isna()  | fact_sales_load['catalog_id'].isin(valid_catalogs)
    ]
    fact_sales_load = fact_sales_load[
        fact_sales_load['customer_id'].isna() | fact_sales_load['customer_id'].isin(valid_customers)
    ]
    dropped = n_before - len(fact_sales_load)
    if dropped > 0:
        print(f"  ⚠ {dropped} filas de FACT_SALES descartadas por FK sin referencia")

    # ── Paso 4: Insertar en orden correcto (dims primero, hechos al final)
    #    if_exists='append' porque las tablas ya fueron creadas en Paso 2
    load_config = [
        (dim_catalog_load,  'dim_catalog',  'dw'),
        (dim_customer_load, 'dim_customer', 'dw'),
        (dim_product_load,  'dim_product',  'dw'),
        (fact_sales_load,   'fact_sales',   'dw'),
    ]

    for df_load, table_name, schema in load_config:
        try:
            df_load.to_sql(
                name=table_name,
                con=engine,
                schema=schema,
                if_exists='append',
                index=False,
                chunksize=1000,
                method='multi'
            )
            print(f"  ✓ [{schema}.{table_name}] {len(df_load)} filas cargadas")
        except Exception as e:
            print(f"  ✗ Error cargando {schema}.{table_name}: {e}")

    # ── Paso 5: Verificación post-carga
    print("\n  Verificación de registros en PostgreSQL:")
    with engine.connect() as conn:
        for table in ['dim_catalog', 'dim_customer', 'dim_product', 'fact_sales']:
            count = conn.execute(text(f"SELECT COUNT(*) FROM dw.{table}")).scalar()
            print(f"    dw.{table}: {count} filas")

    print("\n============================================================")
    print("  ✓ CARGA COMPLETADA — Data Warehouse listo")
    print("============================================================")

load(fact_sales, dim_product, dim_catalog, dim_customer) 



# In[307]:


# ─────────────────────────────────────────────
#  RESUMEN FINAL DEL PIPELINE
# ─────────────────────────────────────────────
def resumen_pipeline(fact_sales, dim_product, dim_catalog, dim_customer):
    print("\n══════════════════════════════════════════════════════")
    print("         RESUMEN FINAL DEL PIPELINE ETL                 ")
    print("═══════════════════════════════════════════════════════")
    print(f"║  FACT_SALES    : {len(fact_sales):>6} filas   {len(fact_sales.columns):>2} columnas")
    print(f"║  DIM_PRODUCT   : {len(dim_product):>6} filas   {len(dim_product.columns):>2} columnas")
    print(f"║  DIM_CATALOG   : {len(dim_catalog):>6} filas   {len(dim_catalog.columns):>2} columnas")
    print(f"║  DIM_CUSTOMER  : {len(dim_customer):>6} filas   {len(dim_customer.columns):>2} columnas")
    print("══════════════════════════════════════════════════════════")
    print("  MÉTRICAS FINANCIERAS (FACT_SALES):                     ")
    print(f"    Revenue total  : $ {fact_sales['REVENUE'].sum():>12,.2f}")
    print(f"    Costo total    : $ {fact_sales['TOTAL_COST'].sum():>12,.2f}")
    print(f"    Profit total   : $ {fact_sales['PROFIT'].sum():>12,.2f}")
    print("╠═════════════════════════════════════════════════════════╣")
    print("║  TRANSFORMACIONES APLICADAS:                            ║")
    print("║   T1 · Normalización de fechas (2 formatos → datetime)  ║")
    print("║   T2 · Corrección tipográfica de PCODE (O→0, mayúsc.)   ║")
    print("║   T3 · Coerción numérica de QTY + imputación mediana    ║")
    print("║   T4 · Agrupación semántica de CATALOG (PolyFuzz)       ║")
    print("║   T5 · CUSTNUM: nombre→ID + tabla DIM_CUSTOMER          ║")
    print("║   T6 · Deduplicación de SUPPLIER (PolyFuzz)             ║")
    print("║   T7 · Integración + DIM_CATALOG + campos FACT_SALES    ║")
    print("╚══════════════════════════════════════════════════════════╝")

resumen_pipeline(fact_sales, dim_product, dim_catalog, dim_customer)



# In[ ]:




