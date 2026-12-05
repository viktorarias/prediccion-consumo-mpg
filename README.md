# Predicción del consumo de combustible (mpg) · Streamlit

Ejercicio de clase de *Análisis de Datos con IA* (Maestría en Ingeniería, UPB 2026).

La app estima el consumo de combustible de un vehículo a partir de su peso, su aceleración y su origen. El año del modelo no se usa porque el dataset solo cubre 1970–1982 y un año actual quedaría fuera del rango aprendido. Se entrenó con el dataset `mpg` de seaborn.

## Modelo
- **Preparación:** partición 70/30 y análisis de relaciones con el conjunto de entrenamiento. `cylinders`, `displacement` y `horsepower` se eliminaron por redundantes con `weight` (|r| > 0,7). `model_year` se excluyó porque en producción siempre estaría fuera del rango de entrenamiento (1970–1982). Variables finales: `weight`, `acceleration` y `origin`.
- **Modelos comparados:** 5 clásicos (Ridge, KNN, árbol, SVR, red neuronal) y 3 ensambles (Voting, Random Forest, Gradient Boosting), con los hiperparámetros ajustados mediante GridSearchCV.
- **Selección:** validación cruzada de 10 particiones, ANOVA (F = 0,31; p = 0,95) y Tukey HSD. Ninguna pareja resultó significativamente distinta, así que se desempató por el menor RMSE.
- **Modelo final:** **Voting** (promedio de Ridge α = 10, KNN k = 15 ponderado por distancia y SVR RBF C = 10, ε = 1,0). En el conjunto de prueba obtuvo MAE = 2,98 mpg, MAPE = 12,7 % y R² = 0,75.
- **Verificación de fuga:** el escalador se ajusta solo con los pliegues de entrenamiento (10 de 10), la prueba de permutación da p = 0,0099 y no hay registros duplicados entre entrenamiento y prueba.

## Archivos
| Archivo | Contenido |
|---|---|
| `prediccion_consumo_combustible.ipynb` | Notebook completo: calidad de datos, partición, análisis de relaciones, verificación de fuga (2.1 y 6.2), 8 modelos con GridSearchCV, CV de 10 particiones + ANOVA + Tukey, evaluación con prueba y app |
| `app_mpg.py` | App Streamlit: ejemplos rápidos, resultado en km/L y L/100 km, gráfico de contexto, barra lateral con el modelo y pestaña de carga por CSV |
| `modelo_mpg.pkl` | Pipeline entrenado: escalado + One-Hot + Voting (Ridge + KNN + SVR) |
| `requirements.txt` | Versiones fijas (scikit-learn 1.9.1) |
| `vehiculos_ejemplo.csv` | Vehículos de ejemplo para probar la pestaña CSV |
| `datos_mpg.csv` | Los 398 vehículos del dataset; la app los usa para el gráfico de contexto |
| `.streamlit/config.toml` | Tema visual de la app |

## Ejecutar localmente
```bash
pip install -r requirements.txt
streamlit run app_mpg.py
```
Se usa Python 3.13.
