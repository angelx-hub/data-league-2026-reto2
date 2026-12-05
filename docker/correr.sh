#!/bin/sh
# Corre el modelo final dentro del contenedor, copia los envíos a la carpeta de salida,
# registra tiempo y versiones, y verifica los CSV contra las huellas de submissions/.
# Sale con el código de la verificación: 0 = 7 de 7 idénticos, 1 = alguno distinto, 2 = faltan datos.
set -eu
APP=${APP:-/app}
DATOS=${DATOS:-/trabajo/data}
SALIDA=${SALIDA:-/trabajo/salida}

for f in entrenamiento.csv prueba.csv mapa_perfiles_reto2.csv plantilla_envio_reto2.csv; do
  if [ ! -f "$DATOS/$f" ]; then
    echo "FALTA $DATOS/$f: pon los 4 CSV oficiales de Kaggle en la carpeta data/ del repositorio" >&2
    exit 2
  fi
done

mkdir -p "$SALIDA"
TRABAJO=$(mktemp -d)
cd "$TRABAJO"
ln -s "$DATOS" data

echo "Corriendo el modelo (de 30 a 60 segundos)..."
INICIO=$(date +%s)
if ! python "$APP/Modelo_Reto_2_final.py" > "$SALIDA/registro_modelo.txt" 2>&1; then
  echo "El modelo falló. Últimas líneas de registro_modelo.txt:" >&2
  tail -n 20 "$SALIDA/registro_modelo.txt" >&2
  exit 1
fi
FIN=$(date +%s)
cp outputs/Envio_Reto_2_*.csv "$SALIDA/"

{
  echo "fecha_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "segundos_modelo=$((FIN - INICIO))"
  python -c "import sys, platform, numpy, pandas, lightgbm, scipy; print('python', sys.version.split()[0]); print('plataforma', platform.platform()); print('numpy', numpy.__version__); print('pandas', pandas.__version__); print('lightgbm', lightgbm.__version__); print('scipy', scipy.__version__)"
} > "$SALIDA/registro_entorno.txt"

set +e
python "$APP/verificar.py" "$SALIDA" "$APP/referencia_sha256.txt" > "$SALIDA/verificacion.txt"
CODIGO=$?
set -e
cat "$SALIDA/verificacion.txt"
exit $CODIGO
