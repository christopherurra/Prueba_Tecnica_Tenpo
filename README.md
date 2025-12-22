# Prueba_Tecnica_Tenpo
Repositorio creado para resolver la prueba técnica de Tenpo para el cargo de Líder de Analytics

# Evaluación de Impacto – Tipo de Cambio USD/GBP (Brexit)

## Objetivo
Evaluar el impacto del referéndum del Brexit (24-06-2016) sobre el tipo de cambio USD/GBP utilizando un enfoque de inferencia causal basado en series de tiempo.

El objetivo es estimar un escenario contrafactual (qué habría ocurrido sin el evento) y comparar contra el comportamiento observado.

---

## Metodología
- **Diseño:** Interrupted Time Series (ITS)
- **Modelo:** ARIMA entrenado exclusivamente en período pre-evento
- **Contrafactual:** Forecast del modelo ARIMA sin intervención
- **Impacto:** Observado − Contrafactual
- **Validaciones:**
  - Backtesting con rolling forecast en período pre
  - Test placebo temporal (falsificación causal)

---

## Datos
- **Fuente:** FRED (Federal Reserve Economic Data)
- **Serie:** DEXUSUK (USD por GBP)
- **Frecuencia:** diaria
- **Rango temporal:** desde 2010-01-01  
- **Evento:** 2016-06-24 (Brexit)

El filtrado temporal se realiza en la etapa de ingesta para evitar data leakage.

---

## Estructura del Repositorio

# Evaluación de Impacto – Tipo de Cambio USD/GBP (Brexit)

## Objetivo
Evaluar el impacto del referéndum del Brexit (24-06-2016) sobre el tipo de cambio USD/GBP utilizando un enfoque de inferencia causal basado en series de tiempo.

El objetivo es estimar un escenario contrafactual (qué habría ocurrido sin el evento) y comparar contra el comportamiento observado.

---

## Metodología
- **Diseño:** Interrupted Time Series (ITS)
- **Modelo:** ARIMA entrenado exclusivamente en período pre-evento
- **Contrafactual:** Forecast del modelo ARIMA sin intervención
- **Impacto:** Observado − Contrafactual
- **Validaciones:**
  - Backtesting con rolling forecast en período pre
  - Test placebo temporal (falsificación causal)

---

## Datos
- **Fuente:** FRED (Federal Reserve Economic Data)
- **Serie:** DEXUSUK (USD por GBP)
- **Frecuencia:** diaria
- **Rango temporal:** desde 2010-01-01  
- **Evento:** 2016-06-24 (Brexit)

El filtrado temporal se realiza en la etapa de ingesta para evitar data leakage.

---

## Estructura del Repositorio

datasets/
base.py
documents/
informe.pdf
respuestas.pdf
prueba_tecnica_lider_analytics.pdf
src/
pipeline/
io_fred.py
split.py
modeling_arima.py
backtesting.py
placebo.py
plots.py
run.py
notebooks/
informe.ipynb
informe.html
respuestas.ipynb
respuestas.html
outputs/
*.png
requirements.txt
README.md

---

## Ejecución

### 1. Crear entorno virtual (Python 3.10 recomendado)
```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

### 2. Instalar dependiencias
```bash
pip install -r requirements.txt
```

### 3. Ejecutar pipeline
```bash
python -m src.pipeline.main
```

### Resultados
- Se observa un quiebre significativo en el tipo de cambio posterior al evento.
- El efecto estimado es consistente y persistente.
- El backtesting valida la capacidad predictiva del modelo en ausencia de intervención.
- El test placebo muestra que el efecto real es extremo respecto a la distribución de efectos placebo.

### Reproducibilidad
- Pipeline modular y reproducible
- Dependencias declaradas en requirements.txt
- Notebook final (notebooks/informe.ipynb) actúa como informe ejecutivo y es exportable a PDF

### Notas
Este proyecto fue desarrollado como ejercicio técnico, priorizando claridad metodológica, reproducibilidad y explicabilidad del enfoque.

### Autor
Christopher Urra
2025