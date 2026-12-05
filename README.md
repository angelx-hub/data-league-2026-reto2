# Data League 2026 · Reto 2 · Los migajeros de tokens

Pronóstico de la **tasa de desembolso de octubre** para 20 perfiles de clientes, y un MVP («Primera Llamada») que convierte ese pronóstico en una decisión de campaña.

**MVP en línea (también en celular):** https://angelx-hub.github.io/data-league-2026-reto2/mvp/

<img src="mvp/qr.png" alt="QR al MVP Primera Llamada" width="180">

## Métrica (lo que reproduce este código)

| Qué | Valor |
|---|---|
| Métrica de la competencia | **MAE** entre la tasa estimada y la tasa real de cada perfil |
| Envío final elegido | `Envio_Reto_2_antiJulio75_nivel_196.csv` |
| Puntaje público de ese envío | **0,005529** (1.º en la tabla pública) |
| Puntaje privado final del equipo | **0,005250** (10.º en la tabla privada; clasificó) |

El MAE lo calcula Kaggle con las respuestas ocultas, así que no se puede recalcular aquí. Lo que sí se comprueba es que el código genera **exactamente los mismos archivos** que el cuaderno final del equipo, entre ellos el envío final elegido. `src/verificar.py` compara la huella SHA-256 de cada CSV generado con la de referencia (`submissions/referencia_sha256.txt`). Si las huellas coinciden, el archivo es el mismo y Kaggle le asigna el mismo puntaje.

Comprobado el 5-dic-2026 en una copia limpia de este repositorio (Windows 11, 8 GB de RAM, Python 3.12.15 y `requirements.txt`): **7 de 7 envíos idénticos**. El modelo tardó entre 29 y 47 segundos. Otra laptop del equipo construyó una imagen Docker equivalente y la corrió en Linux: dio las mismas 140 tasas (20 por cada uno de los 7 envíos), iguales a 6 decimales.

## Qué contiene cada carpeta

| Carpeta o archivo | Contenido |
|---|---|
| `data/` | **Vacía.** Aquí van los 4 CSV de Kaggle (ver «Cómo correrlo»). No se publican: lo prohíben las reglas de la competencia. |
| `notebooks/` | `Modelo_Reto_2_final.ipynb`: el cuaderno del modelo final, con la explicación paso a paso. Corre en local o en Google Colab (en Colab te pide subir el ZIP de Kaggle). |
| `src/` | `Modelo_Reto_2_final.py`: preparación, modelo y predicción (es el cuaderno como script). `verificar.py`: compara los envíos generados con los originales. `valor_negocio.py`: la prueba de valor del MVP (backtest de agosto). |
| `models/` | Vacía a propósito. Los dos LightGBM se entrenan en cada corrida (menos de un minuto), así que no hace falta guardarlos. |
| `submissions/` | Los 7 CSV que generó el cuaderno final (entre ellos el envío final, `Envio_Reto_2_antiJulio75_nivel_196.csv`), más `referencia_sha256.txt` con sus huellas. |
| `reports/valor_negocio/` | Resultado de referencia de la prueba de valor (`resultados.json`, `curva_ganancias.png`). |
| `mvp/` | `index.html`: el MVP «Primera Llamada», en un solo archivo HTML. Se abre con doble clic, también se ve en el celular y está publicado con GitHub Pages. `qr.png` apunta a esa página. |
| `presentacion/` | `index.html`: el pitch de 6 minutos. Se pasa con las flechas; la tecla N abre el guion y el reloj marca los 6:00. Trae el MVP adentro, así que funciona sin internet. Publicado en https://angelx-hub.github.io/data-league-2026-reto2/presentacion/ |
| `docker/` | `Dockerfile`, `docker-compose.yml` y `correr.sh`, para correr el modelo sin instalar Python (opcional). |
| `requirements.txt` | Todas las librerías con su versión exacta, para Python 3.12.15. Sale de `requirements.in` con `uv pip compile`. |

## Cómo correrlo, paso a paso

### 1. Poner los datos

Descarga el ZIP del Reto 2 desde Kaggle y copia estos 4 archivos dentro de `data/`, sin subcarpetas:

```
data/entrenamiento.csv
data/prueba.csv
data/mapa_perfiles_reto2.csv
data/plantilla_envio_reto2.csv
```

### 2. Crear el entorno con las versiones exactas

Con [uv](https://docs.astral.sh/uv/) (gratis), desde la raíz del repositorio:

```
uv venv --python 3.12.15 .venv
uv pip install --python .venv --only-binary :all: -r requirements.txt
```

Si prefieres pip, usa Python 3.12.15 y corre: `python -m pip install -r requirements.txt`.

### 3. Generar los envíos

Desde la raíz del repositorio:

```
.venv/Scripts/python src/Modelo_Reto_2_final.py        # Windows
.venv/bin/python src/Modelo_Reto_2_final.py            # Linux o Mac
```

Los 7 CSV quedan en `outputs/`. El de la competencia es `outputs/Envio_Reto_2_antiJulio75_nivel_196.csv`.

### 4. Verificar que son idénticos a los de referencia

```
.venv/Scripts/python src/verificar.py outputs submissions/referencia_sha256.txt
```

Debe terminar con `7 de 7 identicos a los envios de referencia.` y código de salida 0. Compara después de igualar los saltos de línea (Windows usa CRLF y Linux LF), así que vale en cualquier sistema.

### 5. (Opcional) Prueba de valor del MVP

```
.venv/Scripts/python src/valor_negocio.py data outputs/Envio_Reto_2_antiJulio75_nivel_196.csv outputs/valor_negocio
```

Genera `outputs/valor_negocio/resultados.json`, con el mismo texto que `reports/valor_negocio/resultados.json`. En Windows sale idéntico byte a byte (SHA-256 `4e0a1470…fbeafac`). En Linux o Mac solo cambian los saltos de línea (LF en vez de CRLF).

### 6. (Opcional) Con Docker, sin instalar Python

Desde la raíz, con los datos en `data/`:

```
docker compose -f docker/docker-compose.yml up --build
```

Los envíos y `verificacion.txt` quedan en `outputs/docker/`. Nota honesta: este `Dockerfile`, adaptado a esta estructura de carpetas, no se construyó en la laptop donde se armó el repositorio, porque esa laptop no tiene Docker. La imagen equivalente del equipo sí se construyó y se corrió en otra laptop, con el resultado de arriba.

## El problema

- **Qué se pronostica.** `TARGET` = el cliente **desembolsa un crédito el mes siguiente en cualquier entidad del sistema financiero**. Hay que entregar la tasa esperada de octubre para cada uno de 20 perfiles.
- **Los perfiles.** Combinan 4 rangos de avance de cuotas (`AVANCE_CUO_TOT`) con 5 rangos de participación en la entidad (`SOW_ENT`).
- **Los datos.** El entrenamiento tiene 272.730 registros de 4 meses de corte (mayo a agosto). La prueba tiene 68.248 clientes.

## El modelo: forma por perfil × nivel del mes

1. **Lo que mostraron los datos.** En julio la tasa general subió a **28,4 %**; mayo, junio y agosto estuvieron entre 18,2 % y 19,4 %. Un promedio simple de los 4 meses arrastra ese pico. En cambio, la **posición relativa** de cada perfil frente a su mes casi no cambia.
2. **Por eso se separan dos piezas.**
   - **Forma:** cuánto está cada perfil por encima o por debajo del promedio de su mes.
   - **Nivel:** la tasa general esperada para octubre.
   - Predicción = forma × nivel, normalizada para que el promedio ponderado por clientes sea igual al nivel.
3. **Forma anti-julio.** Un LightGBM entrenado solo con julio, aplicado a los clientes de prueba, da la «forma de julio». La forma final se aleja de ella: `anti_julio(k) = historia + k · (historia − forma_julio)`. El envío final usa `k = 0,75` y nivel `0,196`.
4. **LightGBM.** `objective=binary`, 400 árboles, `learning_rate=0.05`, `num_leaves=63`, `seed=7`. Los parámetros exactos están en `src/Modelo_Reto_2_final.py`.

## El MVP: «Primera Llamada»

Le dice al banco **a qué perfiles y a qué clientes priorizar** en la campaña del mes. Propone el sistema y decide una persona. Para ver el panel, abre `mvp/index.html`.

Prueba de valor (`src/valor_negocio.py`): se entrena con mayo, junio y julio y se prueba en agosto, mes que el modelo nunca vio.

| Si se revisa el 30 % mejor puntuado | Clientes con desembolso encontrados |
|---|---|
| LightGBM por cliente | **7.554** |
| Regresión logística | 7.078 |
| Solo por perfil | 5.387 |
| Al azar (valor esperado) | 3.980 |

Para encontrar a la mitad de los clientes con desembolso de agosto, el modelo necesita revisar **16.822 registros**; al azar se esperan **34.257**. Son unas **50,9 % menos revisiones**.

Esto mide qué tan bien ordena el modelo. No mide si contactar a esos clientes genera más desembolsos para el banco: eso pide un piloto con dos grupos sorteados. El archivo `resultados.json` usa nombres de campo de una versión anterior («llamadas», «créditos»). Léelos como «registros revisados» y «clientes con desembolso».

## Equipo

**Los migajeros de tokens**, Data League 2026.
