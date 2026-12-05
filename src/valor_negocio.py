# valor_negocio v3 · 2026-12-05 12:35 Lima · mismos cálculos y mismo resultados.json (sha256 4e0a1470…) que v1/v2; solo cambia el texto de la consola (sin «llamar»/«créditos»; imprime el azar ESPERADO).
"""Valor de negocio del Reto 2 con datos reales (backtest fuera de tiempo).

Pregunta del mentor (5-dic): "antes llamaba a 20 clientes, ahora con el modelo llamo a 10".
Aquí se mide eso con los datos del reto (v3, 5-dic: solo cambia el texto de la consola):
  - TARGET = el cliente desembolsa un crédito el mes siguiente en CUALQUIER entidad del sistema.
  - Se entrena SOLO con may-jun-jul y se evalúa en agosto (el modelo nunca vio agosto).
  - Se ordena a los clientes de agosto de más a menos probable y se revisan los registros en ese orden.
  - Se compara contra revisar sin orden (azar). Las llamadas y los soles son ESCENARIOS, no ahorro medido.
Además, plan de octubre con el envío final (tasas por perfil x clientes reales de septiembre).

Uso: python valor_negocio.py <carpeta_datos> <envio_final.csv> <carpeta_salida>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

datos, envio_final, salida = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
salida.mkdir(parents=True, exist_ok=True)

historia = pd.read_csv(datos / "entrenamiento.csv")
prueba = pd.read_csv(datos / "prueba.csv").merge(
    pd.read_csv(datos / "mapa_perfiles_reto2.csv"), on="ID_REGISTRO", validate="one_to_one")


def asignar_perfil(tabla):  # misma regla que Modelo_Reto_2_final.py
    fila = pd.cut(tabla["AVANCE_CUO_TOT"], [0, 25, 45, 65, 101], right=False, labels=False)
    columna = pd.cut(tabla["SOW_ENT"], [0, 25, 50, 75, 100, 101], right=False, labels=False)
    numero = (fila * 5 + columna + 1).astype("Int64")
    return "P" + numero.astype("string").str.zfill(2)


historia["ID_PERFIL"] = asignar_perfil(historia)
historia = historia[historia["ID_PERFIL"].notna()].copy()
meses = sorted(historia["FECHA"].unique())
categoricas = [c for c in historia.columns if not pd.api.types.is_numeric_dtype(historia[c])
               and c not in ("ID_REGISTRO", "FECHA", "ID_PERFIL")]
for c in categoricas:
    historia[c] = historia[c].astype("category")
variables = [c for c in historia.columns if c not in ("ID_REGISTRO", "FECHA", "TARGET", "ID_PERFIL")]

entreno = historia[historia["FECHA"].isin(meses[:3])]
agosto = historia[historia["FECHA"] == meses[3]].copy()

# 1) Modelo por perfil (forma): solo sabe en qué perfil cae el cliente.
nivel = entreno.groupby("FECHA")["TARGET"].mean()
tasas = entreno.groupby(["ID_PERFIL", "FECHA"])["TARGET"].mean().unstack()
forma = (tasas / nivel).mean(axis=1)
agosto["S_PERFIL"] = agosto["ID_PERFIL"].map(forma)

# 2) LightGBM por cliente (mismos parámetros que el cuaderno final).
parametros = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5,
                  verbose=-1, seed=7)
modelo = lgb.train(parametros, lgb.Dataset(entreno[variables], entreno["TARGET"]), 400)
agosto["S_LGB"] = modelo.predict(agosto[variables])

# 3) Regresión logística (la que sugirió el mentor 1), para comparar.
numericas = [v for v in variables if v not in categoricas]
prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numericas),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")), categoricas)])
logit = make_pipeline(prep, LogisticRegression(max_iter=2000))
a_texto = lambda t: t[variables].assign(**{c: t[c].astype(str) for c in categoricas})
logit.fit(a_texto(entreno), entreno["TARGET"])
agosto["S_LOGIT"] = logit.predict_proba(a_texto(agosto))[:, 1]

rng = np.random.default_rng(7)
agosto["S_AZAR"] = rng.random(len(agosto))
agosto["_desempate"] = rng.random(len(agosto))  # dentro de un perfil se llama al azar

n, total = len(agosto), int(agosto["TARGET"].sum())
base = total / n
cortes = [0.10, 0.20, 0.30, 0.40, 0.50]
metodos = {"S_AZAR": "Sin modelo (al azar)", "S_PERFIL": "Por perfil (forma)",
           "S_LOGIT": "Regresión logística", "S_LGB": "LightGBM por cliente"}

resultado = {"mes_evaluado": str(meses[3]), "meses_entreno": [str(m) for m in meses[:3]],
             "clientes_agosto": n, "creditos_agosto": total, "tasa_base": base, "metodos": {}}
curvas = {}
for col, nombre in metodos.items():
    orden = agosto.sort_values([col, "_desempate"], ascending=False)
    acumulado = np.cumsum(orden["TARGET"].to_numpy())
    curvas[nombre] = acumulado / total
    filas = []
    for p in cortes:
        k = int(round(p * n))
        filas.append(dict(pct_llamado=p, llamadas=k, creditos=int(acumulado[k - 1]),
                          captura=acumulado[k - 1] / total, conversion=acumulado[k - 1] / k,
                          lift=(acumulado[k - 1] / k) / base))
    necesarias = {}
    for meta in (0.30, 0.50, 0.70):
        k = int(np.searchsorted(acumulado, meta * total) + 1)
        necesarias[f"{meta:.0%}"] = dict(llamadas=k, pct_base=k / n)
    auc = roc_auc_score(agosto["TARGET"], agosto[col]) if col != "S_AZAR" else 0.5
    resultado["metodos"][nombre] = dict(auc=auc, cortes=filas, llamadas_para_capturar=necesarias)

# Plan de octubre con datos reales: envío final x clientes de septiembre.
envio = pd.read_csv(envio_final).set_index("ID_PERFIL")["TASA_ESTIMADA"]
plan = prueba.groupby("ID_PERFIL").agg(
    clientes=("ID_REGISTRO", "size"),
    ticket_mediano=("TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL", "median"))
plan["tasa_octubre"] = envio
plan["creditos_esperados"] = plan["clientes"] * plan["tasa_octubre"]
plan["monto_esperado"] = plan["creditos_esperados"] * plan["ticket_mediano"]
plan = plan.sort_values("tasa_octubre", ascending=False)
resultado["octubre"] = dict(
    clientes_septiembre=int(plan["clientes"].sum()),
    creditos_esperados=float(plan["creditos_esperados"].sum()),
    monto_esperado=float(plan["monto_esperado"].sum()),
    por_perfil=plan.round(4).reset_index().to_dict(orient="records"))

(salida / "resultados.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False,
                                                   default=float), encoding="utf-8")

# Gráfico de ganancias (para la presentación).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

x = np.arange(1, n + 1) / n
fig, ax = plt.subplots(figsize=(9, 5.6), dpi=160)
# Estándar B4: lo importante en el color de acento, lo demás en gris.
colores = {"Sin modelo (al azar)": "#8a8f96", "Por perfil (forma)": "#b9bec5",
           "Regresión logística": "#9ea4ab", "LightGBM por cliente": "#007a54"}
for nombre, curva in curvas.items():
    if "azar" in nombre:
        continue  # el azar se dibuja como su valor ESPERADO (diagonal), no como un sorteo con semilla
    ax.plot(x * 100, curva * 100, label=nombre, color=colores[nombre], lw=3 if "LightGBM" in nombre else 1.6)
ax.plot([0, 100], [0, 100], label="Sin orden (azar esperado)", color=colores["Sin modelo (al azar)"], lw=1.6, ls="--")
mitad_azar = 50.0  # esperado: para llegar a la mitad de los positivos sin orden hay que revisar la mitad de la base
mitad_lgb = resultado["metodos"]["LightGBM por cliente"]["llamadas_para_capturar"]["50%"]["pct_base"] * 100
ahorro = 1 - mitad_lgb / mitad_azar
ax.axhline(50, color="#d0d4d9", lw=1, zorder=0)
ax.scatter([mitad_lgb, mitad_azar], [50, 50], color=["#007a54", "#8a8f96"], zorder=5, s=46)
ax.annotate("", xy=(mitad_lgb + 0.8, 50), xytext=(mitad_azar - 0.8, 50),
            arrowprops=dict(arrowstyle="->", color="#007a54", lw=2))
def es(v, d=0):  # formato peruano: punto de miles, coma decimal
    return f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


caja = dict(facecolor="white", edgecolor="none", pad=2.5, alpha=0.95)
ax.text((mitad_lgb + mitad_azar) / 2, 53.5, f"−{es(ahorro * 100)} % de registros", ha="center",
        color="#007a54", fontsize=12, fontweight="bold", bbox=caja, zorder=6)
ax.text(mitad_lgb - 1.5, 57, f"Con el modelo\n{es(mitad_lgb, 1)} % de la base", ha="right", va="bottom",
        fontsize=9, bbox=caja, zorder=6)
ax.text(mitad_azar + 1.5, 47, f"Sin orden\n{es(mitad_azar)} % de la base", ha="left", va="top",
        fontsize=9, bbox=caja, zorder=6)
ax.set_xlim(0, 100), ax.set_ylim(0, 100)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f} %")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f} %")
ax.set_xlabel("Base revisada, de mayor a menor probabilidad")
ax.set_ylabel("Clientes que tomaron crédito (acumulado)")
fig.suptitle(f"La mitad de los que tomaron crédito estaba en el {es(mitad_lgb)} % mejor puntuado", fontsize=14,
             fontweight="bold", x=0.06, ha="left")
ax.set_title(f"Backtest agosto 2025 · {es(n)} clientes · {es(total)} tomaron crédito el mes siguiente "
             "(en cualquier entidad) · entrenado con may-jul", fontsize=8.5, color="#555", loc="left")
ax.grid(alpha=0.25), ax.legend(loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig(salida / "curva_ganancias.png")

# Resumen en pantalla (v3: solo cambia el vocabulario de la consola; el JSON y el gráfico no cambian).
# TARGET = el cliente desembolsa un crédito el mes siguiente en CUALQUIER entidad del sistema.
# Las claves internas («llamadas», «creditos») se conservan para que resultados.json sea idéntico.
print(f"Agosto: {n:,} clientes, {total:,} con desembolso el mes siguiente (en cualquier entidad), "
      f"tasa base {base:.2%}")
print(f"Azar ESPERADO (proporción, no sorteo): mitad de los positivos = {n / 2:,.0f} registros; "
      f"con el 30 % = {0.30 * total:,.0f} clientes con desembolso")
for nombre, r in resultado["metodos"].items():
    print(f"\n{nombre} · AUC {r['auc']:.3f}" + (" (un solo sorteo, semilla 7)" if "azar" in nombre else ""))
    for f in r["cortes"]:
        print(f"  {f['pct_llamado']:.0%} mejor puntuado ({f['llamadas']:,} registros): "
              f"{f['creditos']:,} clientes con desembolso = {f['captura']:.1%} del total · "
              f"precisión {f['conversion']:.1%} · lift {f['lift']:.2f}x")
    for meta, v in r["llamadas_para_capturar"].items():
        print(f"  para llegar al {meta} de los clientes con desembolso: {v['llamadas']:,} registros "
              f"({v['pct_base']:.1%} de la base)")
o = resultado["octubre"]
print(f"\nOctubre: {o['clientes_septiembre']:,} clientes, {o['creditos_esperados']:,.0f} con desembolso esperado "
      f"(en el sistema), monto ILUSTRATIVO S/ {o['monto_esperado']:,.0f}")
print(plan.rename(columns={"creditos_esperados": "desembolsos_esperados",
                           "monto_esperado": "monto_ilustrativo"}).round(3).to_string())
