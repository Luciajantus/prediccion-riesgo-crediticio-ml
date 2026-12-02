# Predicción de Riesgo Crediticio (*Credit Risk Scoring*)

Proyecto de **Machine Learning supervisado de extremo a extremo** orientado a anticipar la probabilidad de incumplimiento (*default*) de solicitantes de crédito. El flujo abarca desde la auditoría de calidad de datos y análisis exploratorio hasta la optimización de hiperparámetros, calibración de umbral de decisión basada en costos de negocio, interpretabilidad y persistencia del `Pipeline` listo para inferencia.

## Problema de Negocio

En la industria financiera, el costo de los errores de clasificación es fuertemente asimétrico:

* **Falso Negativo (aprobar a un moroso):** pérdida directa de capital prestado.

* **Falso Positivo (rechazar a un pagador):** costo de oportunidad por intereses no percibidos.

El objetivo del proyecto es construir un modelo de **clasificación binaria** (`loan_status`: `0` = Cumplidor, `1` = Default/Mora) que maximice la detección de incumplimientos sin friccionar la aprobación de clientes solventes, operando bajo un esquema de **Semáforo de Riesgo en 3 zonas**.

## Dataset y Hallazgos Clave del EDA

* **Fuente:** [Credit Risk Dataset — Kaggle (`laotse/credit-risk-dataset`)](https://www.kaggle.com/datasets/laotse/credit-risk-dataset).

* **Volumen:** 32.581 registros iniciales y 12 variables. Tras eliminar 165 duplicados exactos y 7 registros con imposibilidades lógicas (`person_age > 100` y `person_emp_length > 60`), el dataset limpio quedó conformado por **32.409 solicitudes**.

* **Desbalanceo de clases:** **78,18%** préstamos pagados (`0`) frente a **21,82%** en mora (`1`), lo que descarta *Accuracy* como métrica guía en favor de **F1-Score (Mora)**, **Recall**, **ROC-AUC** y **PR-AUC**.

### *Insights* principales

| Dimensión | Hallazgo en EDA | 
| ----- | ----- | 
| **Carga financiera (`loan_percent_income`)** | Correlación de `0.38` con la mora. Mediana de **0.24** en morosos vs. **0.13** en cumplidores. | 
| **Costo del crédito (`loan_int_rate`)** | Correlación de `0.34` con la mora. Mediana de **13,49%** en morosos vs. **10,59%** en pagadores. | 
| **Situación de vivienda** | Quienes alquilan (`RENT`: **31,6%**) cuadruplican la tasa de mora de propietarios (`OWN`: **7,5%**). | 
| **Historial de default previo** | Solicitantes con antecedentes (`Y`: **37,9%**) duplican la tasa de incumplimiento frente a quienes no los tienen (`N`: **18,4%**). | 
| **Multicolinealidad detectada** | Fuerte correlación (`0.88`) entre `person_age` y `cb_person_cred_hist_length`. | 

## Arquitectura y Prevención de *Data Leakage*

Para garantizar una evaluación honesta y reproducible, la división estratificada **80/20** (`X_train`: 25.927 filas | `X_test`: 6.482 filas) se ejecutó antes de cualquier transformación estadística, reservando `X_test` exclusivamente para la evaluación final única.

```
Datos Crudos (11 variables)
       │
       ▼
Limpieza Lógica + Feature Engineering fila a fila (emp_length_to_age_ratio)
       │
       ▼
Train / Test Split Estratificado (80 / 20) ──► X_test (Reservado hasta evaluación final)
       │
       ▼ (Solo X_train en 5-Fold StratifiedKFold)
┌──────────────────────────────────────────────────────────┐
│                     ColumnTransformer                    │
│  • Numéricas (8): SimpleImputer(median) + StandardScaler │
│  • Grado (A..G):  SimpleImputer + OrdinalEncoder         │
│  • Default (N/Y): SimpleImputer + OrdinalEncoder         │
│  • Nominales (2): SimpleImputer + OneHotEncoder(ignore)  │
└──────────────────────────────────────────────────────────┘
       │
       ▼
Modelo Clasificador (XGBoost Rank 3) ──► Calibración de Umbral (Train OOF)

```

## Experimentación y Selección de Modelos

Se evaluaron **7 configuraciones** de distintas familias mediante validación cruzada estratificada ($k = 5$) sobre `X_train`, auditando simultáneamente rendimiento, estabilidad y brecha de sobreajuste (`Train F1 - CV F1`):

| Modelo | CV F1 (Mora) | CV Desvío | CV ROC-AUC | CV Recall | CV Precision | Brecha F1 (Train - Val) | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **XGBoost** | **0.8340** | 0.0051 | **0.9480** | 0.7406 | 0.9544 | 0.0729 | 
| Random Forest | 0.8230 | 0.0029 | 0.9291 | 0.7131 | 0.9731 | 0.1769 | 
| Árbol de Decisión | 0.7553 | 0.0075 | 0.8483 | 0.7735 | 0.7380 | 0.2447 | 
| KNN ($k = 5$) | 0.7002 | 0.0046 | 0.8564 | 0.5979 | 0.8448 | 0.0776 | 
| Reg. Logística (Balanceada) | 0.6184 | 0.0064 | 0.8636 | 0.7781 | 0.5131 | 0.0017 | 
| Regresión Logística | 0.6053 | 0.0107 | 0.8631 | 0.5120 | 0.7406 | 0.0004 | 
| Baseline (`DummyClassifier`) | 0.0000 | 0.0000 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 

### Optimización (`GridSearchCV`) y Criterio de Parsimonia

Al optimizar **XGBoost** (24 combinaciones $\times$ 5 *folds*), el Rank 1 (`max_depth=8`, `learning_rate=0.10`, `subsample=1.0`) alcanzó un CV F1 de `0.8348`, pero elevó su brecha de *overfitting* a `0.1206`.

Aplicando **criterio de parsimonia**, se seleccionó **Rank 3** (`n_estimators=300`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`), que mantuvo un rendimiento equivalente (**CV F1 = `0.8341`**) mientras redujo la brecha de *overfitting* en cuatro veces (a solo **`0.0294`**).

## Resultados Finales en Test (`X_test`) e Impacto de Negocio

El modelo final fue entrenado con el 100% de `X_train` y evaluado **una única vez** sobre los 6.482 registros de prueba, confirmando ausencia de sobreajuste:

* **ROC-AUC (Test):** **`0.9540`** (vs. `0.9476` en CV)

* **PR-AUC (Test):** **`0.9144`** (vs. `0.22` *baseline* aleatorio)

### Ajuste de Umbral (*Threshold Tuning*)
> **Impacto operativo:** Bajar el punto de corte a `0.22` evitó **119 incumplimientos adicionales** (**-32,2%** en Falsos Negativos), manteniendo el **94,4%** de los buenos pagadores (4.778 de 5.064) aprobados automáticamente.

![Matrices de Confusión Comparadas](images/Matrices_de_Confusion.png)

![Curvas ROC y Precision-Recall](images/Curvas_ROC_PR.png)

### Semáforo de Riesgo Propuesto para Producción
Calibrando el corte exclusivamente con probabilidades *out-of-fold* en `X_train` para priorizar la retención de capital (`Recall >= 80%`), se fijó una política de negocio en **`0.22`**:

| Política en `X_test` (6.482 casos) | Umbral | Precision | Recall | F1-Score | Morosos Frenados (TP) | Morosos Aprobados (FN) | Pagadores Rechazados (FP) | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| Estándar | `0.50` | 98,31% | 73,98% | **0.8443** | 1.049 | 369 | 18 | 
| **Política de Negocio** | **`0.22`** | **80,33%** | **82,37%** | 0.8134 | **1.168** | **250** | 286 | 

> **Impacto operativo:** Bajar el punto de corte a `0.22` evitó **119 incumplimientos adicionales** (**-32,2%** en Falsos Negativos), manteniendo el **94,4%** de los buenos pagadores (4.778 de 5.064) aprobados automáticamente.

### Semáforo de Riesgo Propuesto para Producción

* 🟢 **Aprobación Automática** (`prob_mora < 0.22`): Bajo riesgo estimado.

* 🟡 **Revisión Manual / Zona Gris** (`0.22 <= prob_mora < 0.50`): Derivación a analista de riesgo para verificación documental o ajuste de condiciones.

* 🔴 **Rechazo Automático** (`prob_mora >= 0.50`): Alto riesgo de *default* (precisión observada > 98% en *test*).

## Interpretabilidad y Análisis de Errores

* **Impulsores principales (*Permutation Importance* sobre `ROC-AUC`):** Las 5 variables con mayor aporte real son `person_income`, `person_home_ownership`, `loan_percent_income`, `loan_grade` y `loan_intent`. La variable creada `emp_length_to_age_ratio` superó ligeramente a `person_emp_length` original.

* **Radiografía de Falsos Negativos:** Los 250 morosos no detectados presentan perfiles financieramente sólidos (grado `A`, ingresos altos, baja relación deuda-ingreso y 50% con hipoteca), lo que refleja el **ruido irreducible** de eventos imprevistos ausentes en el dataset (pérdida de empleo, enfermedad o fraude).

- **Radiografía de Falsos Negativos:** Los 250 morosos no detectados presentan perfiles financieramente sólidos (grado `A`, ingresos altos, baja relación deuda-ingreso y 50% con hipoteca), lo que refleja el **ruido irreducible** de eventos imprevistos ausentes en el dataset (pérdida de empleo, enfermedad o fraude).

![Importancia de Variables y Permutation Importance](images/Permutation_Importance.png)

## Uso del Modelo Serializado


El `Pipeline` completo (`ColumnTransformer` + `XGBoost Rank 3`) fue exportado con `joblib` ocupando apenas **0.94 MB**, y validado frente a datos faltantes (`NaN`) y categorías inéditas.

```python
import joblib
import pandas as pd

# 1. Cargar el pipeline entrenado
pipeline = joblib.load("modelo_riesgo_crediticio_xgb.joblib")

# 2. Preparar una solicitud nueva (11 variables originales)
solicitud = pd.DataFrame([{
    "person_age": 35,
    "person_income": 95000,
    "person_home_ownership": "OWN",
    "person_emp_length": 10.0,
    "loan_intent": "HOMEIMPROVEMENT",
    "loan_grade": "A",
    "loan_amnt": 8000,
    "loan_int_rate": 7.20,
    "loan_percent_income": 0.08,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 10
}])

# 3. Calcular feature derivada y predecir probabilidad de mora
solicitud["emp_length_to_age_ratio"] = solicitud["person_emp_length"] / solicitud["person_age"]
prob_mora = pipeline.predict_proba(solicitud)[0, 1]
print(f"Probabilidad estimada de mora: {prob_mora:.2%}")

```

### Entorno Verificado

* `Python 3.13.18` | `scikit-learn 1.6.1` | `xgboost 3.4.1` | `joblib 1.6.0` | `pandas 2.2.3`

## Limitaciones Críticas y Próximos Pasos (v2.0)

* **Riesgo de fuga temporal (*Temporal Leakage*):** Variables como `loan_grade` y `loan_int_rate` suelen asignarse luego de una evaluación preliminar de la entidad. Este modelo funciona de manera óptima como **segunda capa de validación** tras la cotización; para un *scoring* instantáneo en el minuto cero, se plantea una **v2.0** entrenada sin dichas columnas.

* **Optimización financiera por monto:** Incorporar una matriz de costos monetarios basada en `loan_amnt` y tasa de interés para minimizar la pérdida esperada en dólares.

* **Calibración y explicabilidad individual:** Integrar `CalibratedClassifierCV` y valores **SHAP** para justificar cada decisión puntual ante oficiales de crédito y entes reguladores.

* **Monitoreo en producción:** Seguimiento periódico de *data drift* y reentrenamiento frente a cambios macroeconómicos.

## Autoría

**Lucía Evelyn Jantus**

* Proyecto Integrador de Machine Learning — Agencia de Habilidades para el Futuro (Talento Tech).

* 📫 Contacto: [LinkedIn](https://www.linkedin.com/in/luciajantus) | luciajantus@gmail.com