# WomenHelp-LLM

Solución al shared task **WomenHelp 2026: Classification of Gender-Based Violence Reports to Help Threatened Women in Northern Mexico**, organizado en [Codabench](https://www.codabench.org/competitions/14614/).

## Equipo

**Codabench**: GEKO

| Nombre | GitHub |
|---|---|
| Kevin Galvan | bevins93 |
| Esthefania Ortega | sthefortega |

---

## Acerca de la competencia

WomenHelp 2026 es una tarea de clasificación automática de reportes de violencia de género escritos en español, provenientes de centros de atención a mujeres en el norte de México. El objetivo es desarrollar modelos de NLP que apoyen la identificación y clasificación de casos de violencia para agilizar la atención a mujeres en situación de riesgo.

La competencia consta de dos subtareas:

**Subtask 1 — Grado de violencia (clasificación multi-clase)**
Clasificar cada reporte en uno de cuatro niveles de severidad:
- `0` Leve
- `1` Medio
- `2` Alto
- `3` Severo

**Subtask 2 — Tipos de violencia (clasificación multi-etiqueta)**
Identificar los tipos de violencia presentes en cada reporte mediante un vector binario con las siguientes categorías:

| Posición | Etiqueta | Descripción |
|---|---|---|
| L0 | Económica | Limitación o control de ingresos de la víctima |
| L1 | Física | Daño corporal mediante fuerza, objetos o sustancias |
| L2 | Patrimonial | Destrucción, retención o apropiación de bienes |
| L3 | Psicológica | Daño emocional, humillación, amenazas o control |
| L4 | Sexual | Violación del derecho a la libertad sexual |
| L5 | Vicaria | Violencia ejercida sobre hijos u otros cercanos para dañar a la víctima indirecta |
| L6 | N/A | Sin información suficiente para clasificar |

Los datos fueron anotados manualmente por tres jueces mediante acuerdo interanotador. Las etiquetas se activan cuando la media de anotación supera 0.66 (al menos 2 de 3 jueces coinciden).

---

## Nuestra solución — Subtask 2

### Enfoque general

Fine-tuning de **BETO** (`bert-base-spanish-wwm-uncased`) para clasificación multi-etiqueta, con optimización de umbrales de decisión por clase sobre el conjunto de desarrollo.

### Pipeline

```
Datos raw → Limpieza de texto → Tokenización (BETO, MAX_LEN=256)
         → Fine-tuning con BCEWithLogitsLoss ponderada
         → Optimización de umbrales por clase
         → Predicción sobre test set
```

### Hiperparámetros

| Parámetro | Valor |
|---|---|
| Modelo base | `bert-base-spanish-wwm-uncased` |
| MAX_LEN | 256 tokens |
| Épocas | 5 |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Warmup ratio | 0.1 |
| Pérdida | BCEWithLogitsLoss ponderada por frecuencia inversa |
| Precisión | fp16 |

### Resultados en desarrollo (devel.csv)

**Por época:**

| Época | Loss train | Loss val | F1 micro | F1 macro |
|---|---|---|---|---|
| 1 | 0.1951 | 0.1741 | 0.7118 | 0.7123 |
| 2 | 0.1397 | 0.1504 | 0.7560 | 0.7219 |
| 3 | 0.1004 | 0.1397 | 0.8341 | 0.7941 |
| 4 | 0.0778 | 0.1449 | 0.8367 | 0.8001 |
| **5** | **0.0620** | **0.1475** | **0.8407** | **0.8035** |

**Con umbrales optimizados por clase:**

| Métrica | Umbral 0.5 | Umbral óptimo |
|---|---|---|
| F1 micro | 0.8407 | **0.8711** |
| F1 macro | 0.8035 | **0.8226** |

**F1 por clase con umbral óptimo:**

| Etiqueta | Tipo | Umbral | F1 |
|---|---|---|---|
| L0 | Económica | 0.55 | 0.8253 |
| L1 | Física | 0.35 | 0.9287 |
| L2 | Patrimonial | 0.20 | 0.7540 |
| L3 | Psicológica | 0.10 | 0.9084 |
| L4 | Sexual | 0.35 | 0.9133 |
| L5 | Vicaria | 0.50 | 0.6024 |
| L6 | N/A | 0.15 | 0.8261 |

---

## Estructura del repositorio

```
womenhelp-llm/
├── data/                        # Datos de entrenamiento y desarrollo (no incluidos en el repo)
├── docs/                        # Documentación adicional
├── models/
│   └── subtask2/                # Modelo para clasificación de subtask 2
│       ├── modelo_final/        # Pesos del modelo fine-tuneado
│       └── umbrales_optimos.json
├── notebooks/
│   ├── WomenHelp_subtask2.ipynb # Notebook principal — Subtask 2
│   └── Womenhelpqlora.py        # Código para subtask 1
├── references/                  # Bibliografía y recursos
├── reports/
│   ├── figures/                 # Gráficas generadas
│   ├── test/
│   │   └── test_submission.zip  # Predicciones sobre test set
│   └── train/
│       └── predictions_dev.zip  # Predicciones sobre test y dev set
├── womenhelp_llm/               # Módulo Python del proyecto
├── .gitignore
├── LICENSE
├── Makefile
├── pyproject.toml
├── README.md
└── requirements.txt
```

---

## Instalación

```bash
git clone https://github.com/<usuario>/womenhelp-llm.git
cd womenhelp-llm
pip install -r requirements.txt
```

Dependencias principales:

```
transformers
datasets
torch
scikit-learn
pandas
numpy
matplotlib
seaborn
```

---

## Uso

Abre el notebook principal en Google Colab o Jupyter:

```
notebooks/WomenHelp_subtask2.ipynb
```

Para generar predicciones sobre un nuevo archivo de texto (sin encabezado):

```python
predicciones = predecir(
    test_path="data/test.csv",
    modelo_path="models/subtask2/modelo_final",
    umbrales_path="models/subtask2/umbrales_optimos.json"
)
predicciones.to_csv("subtask2.csv", index=False, header=False, sep=",")
```

---

## Referencias

- Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL-HLT*.
- Cañete, J., Chaperon, G., Fuentes, R., Ho, J. H., Kang, H., & Pérez, J. (2020). Spanish Pre-Trained BERT Model and Evaluation Data. *ICML*.
- Bojanowski, P., Grave, E., Joulin, A., & Mikolov, T. (2017). Enriching Word Vectors with Subword Information. *TACL*.
- [WomenHelp 2026 en Codabench](https://www.codabench.org/competitions/14614/)