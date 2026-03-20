# DataMiningIA_ValeriaGuarinGrass

## CiberShield — Análisis Predictivo de Riesgo de Phishing

**Proyecto de Minería de Datos con IA | EAN Universidad 2025**
**Autora:** Valeria Guarin Grass

---

## Objetivo y Pregunta Central

**Pregunta de investigación:**
> ¿Qué factores del comportamiento y perfil de los empleados predicen con mayor precisión la probabilidad de caer en un ataque de phishing?

**Objetivo:** Identificar los factores de riesgo más relevantes para que CiberShield pueda personalizar los módulos de entrenamiento y priorizar intervenciones en los empleados de mayor vulnerabilidad.

---

## Fuente de los Datos y Proceso de Limpieza

**Dataset:** Generado sintéticamente con parámetros basados en reportes reales de ciberseguridad:
- Fortinet Threat Intelligence Report 2024
- IBM Cost of a Data Breach Report 2024
- ESET Latinoamérica Security Report 2023

**Características del dataset:**
- 500 empleados simulados de empresas colombianas
- 12 variables: departamento, nivel, antigüedad, capacitaciones recibidas, horas de trabajo semanales, simulacros completados, score de seguridad previo, tipo de dispositivo, uso de VPN, y variable objetivo (cayó en phishing: Sí/No)

**Proceso de limpieza:**
1. Identificación de valores faltantes: 29 valores nulos en `score_previo` (5.8%)
2. Imputación con la mediana de la variable
3. Verificación de duplicados: 0 encontrados
4. Normalización de variables categóricas con LabelEncoder
5. Estandarización de variables numéricas con StandardScaler para clustering

---

## Técnicas de Minería de Datos Aplicadas

### 1. Análisis Exploratorio (EDA)
- Distribución de variables numéricas y categóricas
- Tasas de caída en phishing por departamento, dispositivo y uso de VPN
- Mapa de correlaciones entre variables

### 2. Clasificación — Random Forest
- **Objetivo:** Predecir si un empleado caerá en un phishing simulado
- **División:** 80% entrenamiento / 20% prueba
- **Parámetros:** 100 árboles, profundidad máxima 8
- **Accuracy:** 62%

### 3. Clustering — K-Means (k=3)
- **Objetivo:** Segmentar empleados por perfil de riesgo
- **Variables usadas:** capacitaciones, simulacros, score_previo, horas_semana
- **Resultado:** 3 perfiles identificados (Alto Riesgo, Riesgo Medio, Bajo Riesgo)

---

## Resultados Obtenidos y Conclusiones

### Top 3 factores predictores de riesgo:
1. **Score de seguridad previo** (0.176) — el historial importa más que cualquier otra variable
2. **Antigüedad en la empresa** (0.162) — empleados con menos de 6 meses tienen 12% más riesgo
3. **Horas de trabajo semanales** (0.148) — empleados con >45h/semana tienen 8% más riesgo

### Hallazgos clave:
- El departamento de **RRHH** presenta la tasa más alta de caídas (~72%), seguido por **Finanzas** (~68%)
- **TI** tiene la tasa más baja (~25%), confirmando que el conocimiento técnico protege
- Cada capacitación adicional reduce el riesgo en ~4%; cada simulacro en ~6%
- El uso de dispositivos personales incrementa el riesgo en un 10%
- Los empleados que **nunca usan VPN** tienen 7% más probabilidad de caer

### Perfiles de riesgo identificados:
| Perfil | Empleados | % del total | Tasa de phishing |
|--------|-----------|-------------|------------------|
| Riesgo Medio | 183 | 37% | 49.7% |
| Bajo Riesgo | 317 | 63% | 31.2% |

### Recomendación para CiberShield:
Priorizar los módulos de entrenamiento en empleados de RRHH y Finanzas con menos de 6 meses de antigüedad, especialmente aquellos que trabajan más de 45 horas semanales y no usan VPN consistentemente.

---

## Limitaciones y Recomendaciones Futuras

**Limitaciones:**
- Dataset sintético: los resultados deben validarse con datos reales de empresas colombianas
- Accuracy del 62% indica espacio de mejora; se recomienda explorar XGBoost o redes neuronales
- No se incluyeron variables psicológicas (estrés, fatiga) que también influyen en el riesgo

**Recomendaciones futuras:**
1. Recopilar datos reales del piloto de 8 semanas de CiberShield para reentrenar el modelo
2. Incorporar variables de comportamiento digital (velocidad de clic, horario de acceso)
3. Explorar modelos de series de tiempo para predecir evolución del riesgo por empleado
4. Implementar el modelo en tiempo real dentro del dashboard gerencial de CiberShield

---

## Herramientas Utilizadas

- **Python 3.12** con pandas, numpy, scikit-learn, matplotlib, seaborn
- **Claude (Anthropic)** — asistente de IA para refinamiento de pregunta, selección de técnicas, interpretación de resultados y redacción de insights
- **Kaggle** — referencia para datasets públicos de ciberseguridad

---

## Archivos del Repositorio

```
DataMiningIA_ValeriaGuarinGrass/
├── README.md                          ← Este archivo
├── analisis_cibershield.py            ← Código Python completo
├── cibershield_dataset_limpio.csv     ← Dataset limpio (500 filas)
├── fig1_exploratorio.png              ← Visualizaciones EDA
├── fig2_modelo.png                    ← Modelo Random Forest
└── fig3_clustering.png                ← Segmentación K-Means
```

---

*EAN Universidad · Microcredencial en Innovación con IA · 2025*
