debes crear un entorno e instalar los requirements

```bash
pip install -r requirements.txt
```

luego crear un kernel en jupiter

```
python -m ipykernel install --user --name el_nombre_del_entorno --display-name "nuevo_nombre"
```

y luego

python main.py # Recopilación + Análisis + Creación de modelo
python main.py --analyze-only # Omite la recopilación, vuelve a analizar el CSV sin procesar existente
python main.py --model-only # Omite la recopilación y el análisis, solo reconstruye el modelo
python main.py --period ME # Modelo mensual (predeterminado: W = semanal)

Tambien debes tener una api de youtube y ponerlo en las variables de entorno como

YOUTUBE_API_KEY=...

Entonces ahora sí te funciona
