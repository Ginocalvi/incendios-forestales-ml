# Clasificación de incendios forestales con datos meteorológicos

Proyecto de machine learning sobre el dataset **Algerian Forest Fires** de UCI: dado el registro meteorológico de un día, predecir si hubo incendio o no.

## La pregunta

¿Se puede anticipar, a partir de variables meteorológicas y de índices de peligro de incendio, si un día va a tener un incendio forestal?

Es un problema de **clasificación binaria**: `fuego` / `no fuego`.

El caso de uso imaginado es el de un puesto de vigilancia que tiene que decidir si refuerza la guardia. En ese contexto el error caro es asimétrico: decir "no hay fuego" cuando sí lo hay cuesta mucho más que decir "hay fuego" de más y mandar una patrulla a revisar. Toda la elección de métricas sale de ahí.

## Los datos y su fuente

- Dataset: [Algerian Forest Fires](https://archive.ics.uci.edu/dataset/547/algerian+forest+fires+dataset) (UCI Machine Learning Repository, ID 547, donado el 21/10/2019).
- Paper asociado: Faroudja Abid y N. Izeboudjen, "Predicting Forest Fire in Algeria Using Data Mining Techniques: Case Study of the Decision Tree Algorithm", AI2SD 2019.
- 244 registros de dos regiones de Argelia: **Bejaia** (noreste) y **Sidi-Bel Abbes** (noroeste), 122 cada una, de junio a septiembre de 2012.
- 138 registros con incendio y 106 sin incendio.
- Variables: temperatura, humedad relativa (`RH`), velocidad del viento (`Ws`), lluvia, y los componentes del sistema canadiense de peligro de incendio: `FFMC`, `DMC`, `DC`, `ISI`, `BUI` y `FWI`. Más día, mes y año, y la clase.

El CSV original queda en `data/raw/Algerian_forest_fires_dataset_UPDATE.csv`. El script lo baja solo desde UCI si ese archivo no está.

## Qué limpié

El archivo que publica UCI no es un CSV limpio. Estas son las cosas que hubo que arreglar, y quedan implementadas en `clean()` dentro de `src/train.py`:

1. **Títulos de región mezclados con los datos.** Dos líneas de texto (`Bejaia Region Dataset` y `Sidi-Bel Abbes Region Dataset`) están en el medio del archivo, como si fueran filas. Las uso para etiquetar la región de cada registro y después las saco.
2. **Encabezado repetido en el medio.** La fila de nombres de columna aparece dos veces: al principio y otra vez antes de la segunda región. La segunda se descarta.
3. **Una fila con el separador perdido.** El registro del 14/07/2012 trae `14.6 9` en lugar de `14.6,9`. Son dos valores pegados (el `DC` y el `ISI`), así que la fila tenía un campo menos que el resto. Se corrige el texto y la fila se parsea bien.
4. **Espacios sobrantes.** Los nombres de columna vienen con espacios (`RH`, `Rain `, `Classes`) y los valores también (`not fire    `). Se normalizan antes de comparar nada.
5. **Líneas en blanco** entre secciones, que se saltean.

Después de eso: conversión a numérico (si algo no convierte, el script falla en vez de seguir con datos raros), clase a 1/0, y **se descartan `day`, `month` y `year`**. Son identificadores de fecha de una sola temporada: no aportan información meteorológica y, con un split aleatorio, el modelo podría aprender fechas del período en lugar del fenómeno.

El script verifica al final de la limpieza que queden 244 filas, 138 de fuego y 106 sin fuego, sin nulos. Si el dataset cambia, esos chequeos fallan fuerte.

## Los modelos y por qué

Tres modelos, misma partición, misma semilla (42):

- **Baseline tonto (`DummyClassifier`, clase mayoritaria).** Predice siempre la clase más frecuente. No sirve para nada, sirve para saber cuánto se puede sacar sin aprender. Cualquier modelo que no le gane por un margen claro no está aportando.
- **Regresión logística con escalado.** Es el modelo lineal de referencia: simple, interpretable, y con 10 variables y 244 filas es exactamente el punto de partida razonable. El escalado hace falta porque las variables están en escalas muy distintas (`DC` llega a cientos, `Rain` casi siempre es 0).
- **Random forest (500 árboles).** Puede capturar interacciones y umbrales no lineales entre humedad, viento e índices, que es lo que uno espera en un fenómeno como el fuego. También da importancia de variables.

Validación:

- **Validación cruzada de 5 folds estratificados** sobre el 80% de entrenamiento, para comparar modelos y ver cuánto varían entre folds.
- **Holdout 80/20 estratificado**, tocado una sola vez, para el número final.

## La métrica elegida

La métrica principal es el **F1 de la clase fuego**, con el **recall de fuego al lado**. El recall dice qué proporción de los incendios reales el modelo detectó; el F1 lo combina con la precisión para que no se pueda ganar simplemente gritando "fuego" todo el tiempo. Y como el error caro es el falso negativo (decir que no hay fuego cuando sí hay), miro primero el recall y acepto pagar en falsos positivos.

Un detalle importante que muestra la tabla: como la clase mayoritaria es justamente "fuego" (138 contra 106), **el baseline tonto ya tiene recall 1,000 y F1 0,727**. Es decir, con este dataset el F1 solo no alcanza para separar un modelo útil de uno inútil. Por eso reporto también accuracy y ROC AUC, y por eso la comparación contra el baseline es obligatoria.

## Resultados

Números reales de correr `python src/train.py` con esta versión del código y estas versiones de las librerías. Todo queda guardado en `reports/resultados.txt`.

### Validación cruzada de 5 folds (media ± desvío entre folds, sobre el 80% de entrenamiento)

| Modelo | Accuracy | F1 fuego | Recall fuego | ROC AUC |
|---|---|---|---|---|
| Baseline (clase mayoritaria) | 0,564 ± 0,000 | 0,721 ± 0,000 | 1,000 ± 0,000 | 0,500 ± 0,000 |
| Regresión logística | 0,969 ± 0,025 | 0,973 ± 0,021 | 0,982 ± 0,022 | 0,995 ± 0,006 |
| Random forest | 0,985 ± 0,021 | 0,987 ± 0,018 | 0,991 ± 0,018 | 0,997 ± 0,005 |

### Holdout (20%, 49 registros, nunca vistos en el ajuste ni en la CV)

| Modelo | Accuracy | F1 fuego | Recall fuego | ROC AUC |
|---|---|---|---|---|
| Baseline (clase mayoritaria) | 0,571 | 0,727 | 1,000 | 0,500 |
| Regresión logística | 0,959 | 0,964 | 0,964 | 0,990 |
| Random forest | 0,959 | 0,966 | 1,000 | 1,000 |

En el holdout los dos modelos quedan casi empatados en accuracy (0,959, o sea 47 de 49 bien) y en F1. La diferencia está en el tipo de error: la regresión logística deja pasar un incendio (recall 0,964) y el random forest no deja pasar ninguno (recall 1,000), a costa de algún falso positivo. Para el caso de uso, que es el que importa acá, el random forest es la elección.

Con 49 registros de test, cada caso vale unos 2 puntos de accuracy: estas diferencias de una o dos décimas están dentro del ruido. Lo digo en la sección siguiente también.

![Matriz de confusión](reports/confusion_matrix.png)

## Importancia de variables

![Importancia de variables](reports/feature_importance.png)

El random forest concentra casi toda la importancia en tres variables: `ISI` (0,297), `FFMC` (0,293) y `FWI` (0,194). Después vienen `DMC` (0,071), `BUI` (0,056) y `DC` (0,056), y las meteorológicas "crudas" quedan casi en cero: lluvia 0,018, temperatura 0,007, humedad 0,006, viento 0,001.

**Esto explica por qué el modelo da tan alto, y no es del todo una buena noticia.** `FFMC`, `ISI` y `FWI` no son mediciones meteorológicas independientes: son índices de peligro de incendio ya calculados a partir de esas mismas variables, y `FWI` en particular es el índice final del sistema canadiense, diseñado justamente para estimar la intensidad del fuego. El modelo está usando el resultado de una fórmula que ya condensa buena parte de la respuesta. Dicho de otro modo: no descubrió que la humedad y el viento predicen incendios, está leyendo un índice que alguien construyó para eso.

Eso no invalida el ejercicio, pero cambia la lectura: como demostración de un pipeline completo de clasificación está bien; como modelo meteorológico predictivo, está haciendo trampa parcial.

## Qué es y qué no es este resultado

Es una **clasificación retrospectiva**: el modelo aprende de días ya etiquetados y se evalúa sobre otros días del mismo período, elegidos al azar.

- **No es un pronóstico.** Un pronóstico predice el futuro con datos disponibles antes del evento. Acá el registro del día ya incluye el estado del combustible y del tiempo de ese día.
- **No es una herramienta operativa.** No está validado fuera de estas dos regiones ni fuera de la temporada junio-septiembre de 2012, no tiene calibración de probabilidades, no maneja datos faltantes ni en tiempo real, y no fue probado por nadie que tome decisiones de campo.
- **El split aleatorio es optimista.** Los días de una misma temporada y una misma región se parecen entre sí: con un split aleatorio, el test comparte contexto con el entrenamiento. Un modelo así suele caer bastante cuando se lo saca de su ventana temporal o geográfica.
- **Dos regiones y una sola temporada** son toda la evidencia. 244 filas. El intervalo de confianza de cualquier métrica acá es ancho: con 49 registros de test, un error más o menos mueve dos puntos de accuracy.

## Limitaciones

- **Tamaño**: 244 registros, 49 en el holdout. Sirve para mostrar el método, no para conclusiones firmes.
- **Una sola temporada (2012)**: no hay años distintos, así que no se puede hablar de variación entre años ni de cambio climático.
- **Índices precalculados**: buena parte de la señal viene de `FFMC`, `ISI` y `FWI`, que ya son índices de peligro. El modelo no está prediciendo desde el clima crudo.
- **Sin variables humanas ni de vegetación**: la mayoría de los incendios tienen causas antrópicas (quema, negligencia, líneas eléctricas) y el combustible del terreno importa. Nada de eso está en el dataset.
- **Sin calibración**: las probabilidades del random forest no están calibradas, así que no se pueden leer como "probabilidad de incendio" sin un paso extra (`CalibratedClassifierCV`).
- **Región tratada como metadato**: se guarda en el CSV limpio pero no entra como feature, para no confundir "aprender la región" con "aprender el fenómeno".
- **Un solo split**: los números de holdout son de una partición con semilla 42. La CV da la variabilidad, pero repetir el holdout con varias semillas sería más honesto.

## Próximo paso: validar entre regiones

El test que de verdad dice si esto aprende algo del fenómeno y no del contexto: **entrenar con una región y evaluar en la otra**.

Bejaia y Sidi-Bel Abbes están en zonas distintas del país y tienen 122 registros cada una, así que el experimento es directo: entrenar con Bejaia y medir en Sidi-Bel Abbes, y al revés. Si el modelo mantiene un F1 y un recall razonables cruzando de región, hay algo de señal general. Si se derrumba, lo que aprendió fue el clima particular de cada lugar.

El script ya deja la columna `region` en `reports/dataset_limpio.csv`, así que el experimento es agregar un `GroupKFold` por región o un par de corridas con `train`/`test` separados por región.

## Cómo correrlo

```bash
pip install -r requirements.txt
python src/train.py
```

El script baja el dataset a `data/raw/` si falta, imprime las tablas y deja en `reports/`:

- `resultados.txt`: métricas, particiones e importancia de variables.
- `confusion_matrix.png`: matriz de confusión de los tres modelos sobre el holdout.
- `feature_importance.png`: importancia de variables del random forest.
- `dataset_limpio.csv`: el dataset ya limpio, con la región y la clase como 1/0.

Todo es reproducible: semilla 42, `StratifiedKFold` con `shuffle=True`, y el mismo `random_state` en el split y en el bosque.

## Estructura

```
.
├── data/raw/Algerian_forest_fires_dataset_UPDATE.csv   # original de UCI, sin tocar
├── src/train.py                                        # limpieza + entrenamiento + reportes
├── reports/                                            # resultados y gráficos generados
├── requirements.txt
└── README.md
```
