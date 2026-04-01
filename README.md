# Justificación del Modelo Electoral — Colombia 2026

## ¿Qué predice el modelo?

**Unidad de análisis:** candidato × municipio × semana

**Output:** score de apoyo electoral ∈ [0, 1] para un candidato específico en un municipio específico durante una semana específica.

Esto permite responder preguntas como:

- *¿Claudia López tiene más tracción digital en Bogotá o en Medellín esta semana?*
- *¿Qué candidato tiene el perfil digital más positivo en las ciudades intermedias?*
- *¿Cómo evoluciona el apoyo a Roy Barreras semana a semana a medida que avanza la campaña?*

**Limitación actual:** como no existen resultados electorales reales (la elección es en 2026), el target es **sintético** — derivado de los propios features con ruido gaussiano. La arquitectura es real y puede conectarse a datos de encuestas o resultados de primera vuelta cuando estén disponibles.

---

## Fórmula del modelo

$$
\text{Vote\_support}(c, m, t) = f\bigl(\text{electoral}_{c,m,t} + \text{digital}_{c,m,t} + \text{demográfico}_{m}\bigr)
$$

---

## Variables de entrada (features)

### Grupo 1 — Características electorales

Capturan *qué sienten* las personas sobre el candidato en ese contexto.

| Variable               | Construcción                                                                                                                            | Interpretación                                                                 |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `avg_sentiment`      | Media de (POS_prob − NEG_prob) para todos los comentarios que mencionan al candidato$c$ en el municipio $m$ durante la semana $t$ | Dirección promedio de la opinión. +1 = apoyo unánime, −1 = rechazo unánime |
| `pct_positive`       | % de esos comentarios clasificados POS                                                                                                   | Proporción de apoyo activo                                                     |
| `pct_negative`       | % clasificados NEG                                                                                                                       | Proporción de oposición activa                                                |
| `polarization_index` | Var(sentiment_score) del grupo                                                                                                           | Ver sección dedicada abajo                                                     |

**Por qué incluir pct_positive y pct_negative además de avg_sentiment:**
El promedio por sí solo pierde información. Un `avg_sentiment` = 0 puede significar que todos los comentarios son neutrales (bajo conflicto) o que la mitad son muy positivos y la mitad muy negativos (alta polarización). Las proporciones distinguen estos dos casos.

---

### Grupo 2 — Características digitales

Capturan *cuánto* y *cómo* se habla del candidato.

| Variable                | Construcción                                                                                         | Interpretación                                                                                                                                                                                                    |
| ----------------------- | ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `avg_engagement_rate` | Media de$(\text{likes} \times 1 + \text{views} \times 0.001) / \max$ para los comentarios del grupo | Los comentarios con mayor engagement llegan a más personas — amplifica cualquier señal, positiva o negativa                                                                                                     |
| `n_mentions`          | Conteo de comentarios que mencionan al candidato (normalizado)                                        | Volumen de conversación. Incluso la cobertura negativa correlaciona con relevancia electoral: los candidatos que dominan el discurso digital, aunque sea críticamente, se vuelven más salientes para el votante |
| `narrative_diversity` | Número de clusters BERTopic distintos en los comentarios del grupo                                   | Candidatos discutidos en muchos temas tienen mayor alcance; los candidatos de un solo tema son más vulnerables a cambios de agenda                                                                                |

**Por qué el engagement rate pondera views:**
Las vistas del video no son engagement directo del comentario, pero capturan el *contexto de exposición* — un comentario publicado en un video con 2 millones de vistas llega a una audiencia mucho mayor que el mismo comentario en un video con 5,000 vistas. El peso 0.001 es deliberadamente pequeño para que las vistas no dominen sobre los likes.

---

### Grupo 3 — Características demográficas

| Variable              | Construcción                              | Interpretación                                                                                                                                                                                                                                           |
| --------------------- | ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `municipality_code` | LabelEncoder sobre el nombre del municipio | Bogotá y Riohacha tienen culturas políticas estructuralmente distintas. Este feature permite al modelo aprender baselines por ciudad — por ejemplo, que el discurso en ciudades costeras tiende a ser más polarizado independientemente del candidato |

---

## Índice de polarización

$$
\text{polarization\_index}(c, m, t) = \text{Var}\bigl(\{s_i : \text{comentario } i \text{ menciona candidato } c,\ \text{municipio } m,\ \text{semana } t\}\bigr)
$$

### Por qué varianza y no |score| por comentario

`|sentiment_score|` por comentario mide qué tan extremo es *ese* comentario individualmente. No dice nada sobre si otros comentaristas están de acuerdo o en desacuerdo.

La **varianza entre comentarios** mide el desacuerdo *entre personas*. Eso es polarización en el sentido político: no que alguien opine muy fuerte, sino que la sociedad esté dividida.

Ejemplo concreto: dos candidatos con `avg_sentiment` ≈ 0.

- Candidato A: todos los comentarios tienen score ≈ 0 → varianza baja → discurso neutro, poca emoción.
- Candidato B: la mitad tiene score = +0.9, la mitad tiene score = −0.8 → varianza alta → figura verdaderamente divisiva.

El `|score|` por comentario no distingue estos dos casos. La varianza sí.

### Interpretación por cuadrante

| avg_sentiment | polarization_index | Perfil electoral                                                                     |
| ------------- | ------------------ | ------------------------------------------------------------------------------------ |
| Alto positivo | Bajo               | Apoyo de consenso — candidato sólido y estable                                     |
| Cerca de cero | Alto               | Verdaderamente divisivo — base leal pero con oposición fuerte, posición inestable |
| Negativo      | Bajo               | Rechazo de consenso — imagen deteriorada uniformemente                              |
| Negativo      | Alto               | Base leal minoritaria + mayoría crítica                                            |

---

## Análisis de sentimiento — por qué pysentimiento

`pysentimiento` fue entrenado específicamente sobre texto en español de Twitter y redes sociales latinoamericanas. Entiende:

- Jerga política colombiana
- Ironía y sarcasmo ("claro, ese candidato es un santo")
- Abreviaciones y errores ortográficos típicos de comentarios de YouTube

Los modelos genéricos de sentimiento (VADER, BERT en inglés) fallan sistemáticamente en estos casos. Un modelo entrenado en noticias formales tampoco funcionaría — los comentarios de YouTube tienen un registro completamente distinto.

El `sentiment_score` = POS_prob − NEG_prob produce un continuo [−1, +1] que es más informativo que la etiqueta discreta POS/NEG/NEU, porque captura la intensidad de la emoción además de su dirección.

---

## Arquitecturas de deep learning

### Modelo 1: Autoencoder (no supervisado)

```
Encoder:  8 → 6 → 2   (activación ReLU)
Decoder:  2 → 6 → 8   (activación ReLU)
Loss:     MSE de reconstrucción
```

**Por qué:** Comprime los 8 features en un espacio 2D sin usar etiquetas. Permite visualizar qué candidatos tienen perfiles digitales similares — por ejemplo, si Claudia López y Roy Barreras ocupan la misma región del espacio latente, sus discursos digitales son parecidos aunque su posición política sea diferente. Es un paso de exploración antes del modelo predictivo.

### Modelo 2: VoteNet (MLP supervisado)

```
Input(8) → Linear(12) → ReLU → Dropout(0.2) → Linear(6) → ReLU → Linear(1) → Sigmoid
Loss: MSE contra target de apoyo
```

**Por qué sigmoid en la salida:** Garantiza que la predicción esté en [0, 1], interpretable como un score de apoyo normalizado.

**Por qué Dropout(0.2):** Con pocos datos (pocas semanas de recolección), el modelo puede sobreajustarse fácilmente. Dropout desactiva aleatoriamente el 20% de las neuronas en cada paso, forzando al modelo a aprender representaciones más robustas.

**Por qué MSE y no BCE:** El target es un score continuo [0, 1], no una probabilidad binaria. MSE es la pérdida apropiada para regresión en ese rango.

---

## Por qué MLP ahora y no RNN

Los datos tienen estructura temporal natural: candidato × municipio × semana. Un **LSTM** capturaría el momentum electoral — si el sentimiento cayó tres semanas consecutivas, es probable que siga cayendo. Eso es información que el MLP no puede usar.

Sin embargo, el LSTM requiere:

1. Secuencias de suficiente longitud para que el gradiente fluya (mínimo 8–12 períodos por candidato × municipio)
2. Suficientes ejemplos de secuencias completas para entrenar

Con pocas semanas de datos recolectados, el LSTM se sobreajustaría o no aprendería nada significativo.

**El MLP es el baseline correcto:** establece qué features predicen el apoyo en un punto en el tiempo, sirve de referencia para medir la ganancia del LSTM cuando haya más datos, y es más fácil de interpretar (qué features tienen más peso).

**Extensión natural cuando haya suficientes semanas:**

```
Input: secuencia de T semanas de features por candidato × municipio
LSTM(hidden=16) → Linear(8) → ReLU → Linear(1) → Sigmoid
```

---

## Target sintético — construcción y justificación

$$
\text{support} = \sigma\bigl(2.5 \cdot \bar{s} + 0.4 \cdot \log(1 + n\_\text{mentions}) - 0.6 \cdot \text{pol} + \varepsilon\bigr), \quad \varepsilon \sim \mathcal{N}(0,\ 0.1)
$$

donde $\bar{s}$ = avg_sentiment, $n\_\text{mentions}$ = menciones, $\text{pol}$ = polarization_index.

**Lógica de los pesos:**

- Sentimiento positivo es el driver principal del apoyo → coeficiente más alto (2.5)
- Más menciones indican relevancia electoral, incluso si el tono es mixto → positivo pero más pequeño (0.4), en escala logarítmica porque los retornos son decrecientes
- Alta polarización introduce incertidumbre en la conversión de discurso a voto → negativo (−0.6)
- Ruido gaussiano simula factores no observados (eventos de campaña, noticias, debates)

**Cómo reemplazarlo con datos reales:**
Cuando existan datos de encuestas o resultados electorales de primera vuelta (mayo 2026), el target sintético se reemplaza directamente por el porcentaje de intención de voto o el porcentaje de voto obtenido. La arquitectura del modelo no cambia.


### Nota sobre el alcance de la Demo

Es fundamental precisar que la presente entrega constituye un **MVP (Producto Mínimo Viable)** y una base arquitectónica del modelo final. En esta etapa de propuesta inicial, el modelo se centra en la validación del pipeline de datos y la lógica de segmentación municipal.

**Factores para la fase de producción:**

* **Variables Ideológicas:** La versión final integrará el espectro político (derecha/izquierda) como feature categórico.
* **Escalabilidad de Datos:** Se ampliará la captura del volumen crítico de comentarios y la relevancia ponderada de candidatos específicos.
* **Densidad de Información:** El modelo evolucionará de una arquitectura MLP a una secuencia temporal (LSTM) a medida que se incremente el histórico de datos recolectados.
