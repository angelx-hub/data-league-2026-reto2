from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import numpy as np
import pandas as pd

# Correr desde la raíz del repositorio: lee data/ y escribe los envíos en outputs/.
carpeta = Path("data")
SALIDA = Path("outputs")
SALIDA.mkdir(exist_ok=True)
comprimido = None
if not (carpeta / "entrenamiento.csv").exists():
    from google.colab import files
    subidos = files.upload()
    if len(subidos) != 1:
        raise ValueError("Selecciona el ZIP original de Kaggle.")
    comprimido = ZipFile(BytesIO(next(iter(subidos.values()))))

def leer(nombre):
    if comprimido is None:
        return pd.read_csv(carpeta / nombre)
    ruta = next(r for r in comprimido.namelist() if Path(r).name == nombre)
    with comprimido.open(ruta) as archivo:
        return pd.read_csv(archivo)

historia = leer("entrenamiento.csv")
prueba = leer("prueba.csv")
mapa = leer("mapa_perfiles_reto2.csv")
plantilla = leer("plantilla_envio_reto2.csv")
if comprimido is not None:
    comprimido.close()
print(f"Entrenamiento: {len(historia):,} registros. Prueba: {len(prueba):,}.")

def asignar_perfil(tabla):
    fila = pd.cut(tabla["AVANCE_CUO_TOT"], [0, 25, 45, 65, 101], right=False, labels=False)
    columna = pd.cut(tabla["SOW_ENT"], [0, 25, 50, 75, 100, 101], right=False, labels=False)
    numero = (fila * 5 + columna + 1).astype("Int64")
    return "P" + numero.astype("string").str.zfill(2)

prueba = prueba.merge(mapa, on="ID_REGISTRO", validate="one_to_one")
calculado = asignar_perfil(prueba)
completos = calculado.notna()
assert calculado[completos].eq(prueba.loc[completos, "ID_PERFIL"]).all()
historia["ID_PERFIL"] = asignar_perfil(historia)
print("Registros de entrenamiento sin perfil (se excluyen):", historia["ID_PERFIL"].isna().sum())
historia = historia[historia["ID_PERFIL"].notna()].copy()
assert historia["TARGET"].isin([0, 1]).all()

nivel_mes = historia.groupby("FECHA")["TARGET"].mean()
tasas = historia.groupby(["ID_PERFIL", "FECHA"])["TARGET"].mean().unstack().sort_index(axis=1)
meses = list(tasas.columns)
print("Tasa global por mes de corte (%):")
print((100 * nivel_mes).round(2).to_string())
relativo = tasas / nivel_mes
print("\nTasa de cada perfil relativa a su mes:")
print(relativo.round(3).to_string())

real = tasas[meses[3]]
mae = lambda prediccion: (prediccion - real).abs().mean()
forma_3 = relativo[meses[:3]].mean(axis=1)
print(f"v1 · promedio simple may-jul:              MAE {mae(tasas[meses[:3]].mean(axis=1)):.4f}")
print(f"v2 · forma x nivel real de agosto ({nivel_mes[meses[3]]:.3f}): MAE {mae(forma_3 * nivel_mes[meses[3]]):.4f}")
for nivel in [0.18, 0.19, 0.20, 0.21, 0.22]:
    print(f"v2 · forma x nivel {nivel:.2f}:                 MAE {mae(forma_3 * nivel):.4f}")
n = historia[historia["FECHA"] == meses[3]].groupby("ID_PERFIL").size()
piso = (0.798 * np.sqrt(real * (1 - real) / n)).mean()
print(f"Piso de ruido esperado: {piso:.4f}")

import lightgbm as lgb

categoricas = [c for c in historia.columns
               if not pd.api.types.is_numeric_dtype(historia[c]) and c not in ("ID_REGISTRO", "FECHA", "ID_PERFIL")]
for c in categoricas:
    historia[c] = historia[c].astype("category")
    prueba[c] = pd.Categorical(prueba[c], categories=historia[c].cat.categories)
variables = [c for c in historia.columns if c not in ("ID_REGISTRO", "FECHA", "TARGET", "ID_PERFIL")]
parametros = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, verbose=-1, seed=7)

def entrenar(meses_usados):
    datos = historia[historia["FECHA"].isin(meses_usados)]
    return lgb.train(parametros, lgb.Dataset(datos[variables], datos["TARGET"]), 400)

control = entrenar([meses[0], meses[1], meses[3]])
julio = historia[historia["FECHA"] == meses[2]]
print(f"Julio real: {julio['TARGET'].mean():.3f}. El modelo esperaba: {control.predict(julio[variables]).mean():.3f}")

modelo = entrenar(meses)
prueba["PROB"] = modelo.predict(prueba[variables])
forma_historia = relativo.mean(axis=1)
forma_modelo = prueba.groupby("ID_PERFIL")["PROB"].mean() / prueba["PROB"].mean()
forma = (forma_historia + forma_modelo) / 2
print(pd.DataFrame({"historia": forma_historia, "modelo": forma_modelo, "final": forma}).round(3).T.to_string())

NIVEL_OCTUBRE = 0.200

peso = prueba["ID_PERFIL"].value_counts(normalize=True)
prediccion = forma * NIVEL_OCTUBRE / (peso * forma).sum()
envio = plantilla[["ID_PERFIL"]].copy()
envio["TASA_ESTIMADA"] = envio["ID_PERFIL"].map(prediccion)
assert list(envio.columns) == ["ID_PERFIL", "TASA_ESTIMADA"]
assert envio["ID_PERFIL"].tolist() == [f"P{i:02d}" for i in range(1, 21)]
assert envio["TASA_ESTIMADA"].between(0, 1).all()
salida = f"Envio_Reto_2_nivel_{round(NIVEL_OCTUBRE * 1000)}.csv"
envio.to_csv(SALIDA / salida, index=False, float_format="%.6f")
print(envio.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
print(f"Promedio ponderado: {(peso * prediccion).sum():.4f}")
if comprimido is not None:
    files.download(str(SALIDA / salida))

NIVEL_FINALES = 0.197

datos_julio = historia[historia["FECHA"] == meses[2]]
modelo_julio = lgb.train(parametros, lgb.Dataset(datos_julio[variables], datos_julio["TARGET"]), 400)
prueba["PROB_JULIO"] = modelo_julio.predict(prueba[variables])

normalizar = lambda f: f / (peso * f).sum()
forma_julio = normalizar(prueba.groupby("ID_PERFIL")["PROB_JULIO"].mean())
forma_mixta = 0.5 * normalizar(forma_historia) + 0.5 * forma_julio

def guardar(forma_usada, nombre, nivel=None):
    nivel = NIVEL_FINALES if nivel is None else nivel
    envio = plantilla[["ID_PERFIL"]].copy()
    envio["TASA_ESTIMADA"] = envio["ID_PERFIL"].map(normalizar(forma_usada) * nivel)
    assert list(envio.columns) == ["ID_PERFIL", "TASA_ESTIMADA"]
    assert envio["ID_PERFIL"].tolist() == [f"P{i:02d}" for i in range(1, 21)]
    assert envio["TASA_ESTIMADA"].between(0, 1).all()
    salida = f"Envio_Reto_2_{nombre}_nivel_{round(nivel * 1000)}.csv"
    envio.to_csv(SALIDA / salida, index=False, float_format="%.6f")
    print(salida, f"· promedio ponderado {(peso * envio.set_index('ID_PERFIL')['TASA_ESTIMADA']).sum():.4f}")
    if comprimido is not None:
        files.download(str(SALIDA / salida))
    return envio

julio_envio = guardar(forma_julio, "formaJulio")
mixto_envio = guardar(forma_mixta, "mixto")
print(pd.DataFrame({"forma enviada": normalizar(forma), "historia": normalizar(forma_historia),
                    "julio": forma_julio, "mixta": forma_mixta}).round(3).T.to_string())

forma_historia_n = normalizar(forma_historia)
forma_sin_julio = normalizar(relativo[[meses[0], meses[1], meses[3]]].mean(axis=1))

def anti_julio(k):
    return forma_historia_n + k * (forma_historia_n - forma_julio)

finales = {
    "sinJulio": (forma_sin_julio, 0.200),
    "antiJulio50": (anti_julio(0.50), 0.200),
    "antiJulio75": (anti_julio(0.75), 0.196),
    "antiJulio100": (anti_julio(1.00), 0.203),
}
for nombre, (forma_usada, nivel) in finales.items():
    guardar(forma_usada, nombre, nivel)

print(pd.DataFrame({"historia": forma_historia_n, "julio": forma_julio, "sin julio": forma_sin_julio,
                    "anti-julio 0,75": normalizar(anti_julio(0.75))}).round(3).T.to_string())