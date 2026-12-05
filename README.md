# Predicción del consumo de combustible (mpg) · Streamlit

Ejercicio de clase de *Análisis de Datos con IA* (Maestría en Ingeniería, UPB 2026).

La app estima el consumo de combustible de un vehículo a partir de su peso, su aceleración, el año del modelo y el origen. Se entrenó con el dataset `mpg` de seaborn.

## Modelo
- **Preparación:** partición 70/30 y análisis de relaciones con el conjunto de entrenamiento. `cylinders`, `displacement` y `horsepower` se eliminaron por redundantes con `weight` (|r| > 0,7).
- **Modelos comparados:** 5 clásicos (Ridge, KNN, árbol, SVR, red neuronal) y 3 ensambles (Voting, Random Forest, Gradient Boosting), con los hiperparámetros ajustados mediante GridSearchCV.
- **Selección:** validación cruzada de 10 particiones, ANOVA (p = 0,030) y Tukey HSD. Ninguna pareja resultó significativamente distinta, así que se desempató por el menor RMSE.
- **Modelo final:** **SVR** (kernel RBF, C = 10, epsilon = 1,0). En el conjunto de prueba obtuvo MAE = 1,73 mpg, MAPE = 7,6 % y R² = 0,91.

## Archivos
| Archivo | Contenido |
|---|---|
| `app_mpg.py` | App Streamlit: ejemplos rápidos, resultado en km/L y L/100 km, gráfico de contexto, barra lateral con el modelo y pestaña de carga por CSV |
| `modelo_mpg.pkl` | Pipeline entrenado: escalado + One-Hot + SVR |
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
