# Taller práctico de genética de poblaciones con `msprime`

## Del modelo de Wright-Fisher al coalescente de Kingman, recombinación, *tree sequences* y evolución de secuencias

### Objetivo

En este taller vamos a construir una simulación de genética de poblaciones **paso a paso con `msprime` para la simulación**. La práctica parte de una población diploide única y desarrolla cinco ideas conectadas:

1. **Modelo de sitios infinitos**
2. **Modelo de Wright-Fisher**
3. **Coalescente de Kingman**
4. **Recombinación y `tree sequences`**
5. **Modelos de sustitución para obtener secuencias de ADN**

La lógica central será separar dos procesos:

> **ancestría → mutación → datos genéticos**

`msprime.sim_ancestry()` genera la historia genealógica y `msprime.sim_mutations()` coloca mutaciones sobre esa historia. El resultado es una `TreeSequence`, que contiene de forma compacta los árboles genealógicos y las mutaciones.

> **Nota:** `msprime` produce objetos `tskit.TreeSequence`. En este taller `tskit` aparece únicamente como la estructura de datos que utiliza `msprime` para almacenar y explorar sus resultados.

La separación entre ancestría y mutación es una característica central de `msprime` y de su arquitectura basada en *tree sequences* (Kelleher et al. 2016; Baumdicker et al. 2022).

## Cómo trabajar en Google Colab

Ejecuta las celdas en orden. En cada sección encontrarás:

- una explicación breve del modelo,
- una simulación reproducible,
- una observación que debes interpretar,
- y pequeños ejercicios antes de pasar a la siguiente sección.

Los parámetros están deliberadamente simplificados. El objetivo no es producir una simulación biológicamente realista de una especie concreta, sino entender qué hace cada componente del modelo.

**Referencias principales:** Kingman (1982), Hudson (1983), Kelleher et al. (2016), Baumdicker et al. (2022).

## Módulo 0 · Preparar el entorno

```python
# Instalación para Google Colab
pip -q install -U msprime
```

```python
import msprime
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import SVG, display

print("msprime:", msprime.__version__)
```

---

# Módulo 1 · De Wright-Fisher al coalescente de Kingman

## 1.1 El modelo de Wright-Fisher

El modelo de Wright-Fisher representa una población ideal con generaciones discretas. En una población diploide de tamaño efectivo $N_e$, cada individuo de la generación siguiente recibe sus copias génicas mediante muestreo aleatorio de la generación parental.

Para dos linajes, la probabilidad aproximada de que tengan el mismo progenitor en una generación es:

$$
P(\text{coalescencia}) = \frac{1}{2N_e}
$$

Por eso, cuando seguimos linajes hacia atrás, el número de generaciones hasta la coalescencia tiene una escala característica de $2N_e$ generaciones para dos copias génicas. Para una muestra de genes, el proceso límite cuando $N_e$ es grande conduce al **coalescente de Kingman**.

El punto importante es que el coalescente no simula toda la población generación por generación. Simula directamente la genealogía de la muestra.

Wright desarrolló la formulación matemática de la deriva en poblaciones mendelianas y Kingman formalizó el proceso coalescente como un proceso de Markov en tiempo continuo (Wright 1931; Kingman 1982).

```python
# Una población diploide de tamaño constante.
# Aquí usamos explícitamente el coalescente estándar de msprime.

Ne = 10_000
n_ind = 6

ts_kingman = msprime.sim_ancestry(
    samples=n_ind,
    population_size=Ne,
    sequence_length=1,
    model=msprime.StandardCoalescent(),
    #random_seed=42,
)

tree = ts_kingman.first()

print("Individuos muestreados:", n_ind)
print("Genomas muestreados:", ts_kingman.num_samples)
print("Número de árboles:", ts_kingman.num_trees)
print("T_MRCA:", tree.time(tree.root), "generaciones")
```

### 1.2 Explorar la genealogía

Sin recombinación, todo el locus está representado por un solo árbol. Cada hoja corresponde a un genoma muestreado y cada nodo interno representa un ancestro común.

El **MRCA** (*most recent common ancestor*) es el nodo que conecta todos los linajes de la muestra.

```python
svg = tree.draw_svg(
    size=(500, 500),
    y_axis=True,
    y_gridlines=False,
    y_ticks=[0, 1000, 5000, 10000, 27000],
)

# Save the string directly to an SVG file
with open("tree_plot.svg", "w", encoding="utf-8") as f:
    f.write(svg)

display(SVG(svg))
```

### Preguntas de interpretación

1. ¿Cuántos linajes hay al comienzo de la genealogía?
2. ¿Qué representa cada nodo interno?
3. Elimina el argumento"random_seed=42," y repite varias veces la simulación ¿Por qué el tiempo al MRCA cambia entre simulaciones aunque $N_e$ sea el mismo? ¿Qué hace este argumento?
4. Si aumentamos $N_e$, ¿esperarías genealogías más profundas o más superficiales? ¿Por qué?

## 1.3 Comparar directamente Wright-Fisher y Kingman

`msprime` permite simular la misma población con dos modelos de ancestría:

- `StandardCoalescent()`: coalescente de Kingman/Hudson, en tiempo continuo.
- `DiscreteTimeWrightFisher()`: modelo de Wright-Fisher en tiempo discreto.

El modelo Wright-Fisher mantiene explícitamente la discreción de las generaciones. Por ello, los tiempos de los nodos son enteros y pueden ocurrir eventos de ancestros comunes múltiples en una misma generación. El coalescente estándar es una aproximación continua que resulta muy eficiente cuando sus supuestos son apropiados (Baumdicker et al. 2022).

```python
Ne = 100_000
n_ind = 10

ts_K = msprime.sim_ancestry(
    samples=n_ind,
    population_size=Ne,
    sequence_length=1,
    model=msprime.StandardCoalescent(),
    #random_seed=10,
)

ts_WF = msprime.sim_ancestry(
    samples=n_ind,
    population_size=Ne,
    sequence_length=1,
    model=msprime.DiscreteTimeWrightFisher(),
    #random_seed=10,
)

print("Kingman")
print("  T_MRCA =", ts_K.first().time(ts_K.first().root))

print("\nWright-Fisher")
print("  T_MRCA =", ts_WF.first().time(ts_WF.first().root))

print("\n¿Los tiempos de los nodos WF son enteros?",
      np.all(np.mod(ts_WF.tables.nodes.time, 1) == 0))
```

### Ejercicio 1

Repite la comparación anterior con $N_e=100$, $1\,000$ y $10\,000$.

Para cada valor:

- simula una genealogía con Kingman,
- simula otra con Wright-Fisher,
- registra el tiempo al MRCA,
- y explica por qué **una sola simulación no permite evaluar la equivalencia entre los dos modelos**.

No buscamos que los dos valores de $T_{MRCA}$ sean iguales. Queremos entender qué cambia conceptualmente entre ambos modelos.

---

# Módulo 2 · Modelo de sitios infinitos

## 2.1 De genealogía a variación genética

Una genealogía por sí sola no contiene una secuencia de ADN. Para obtener datos genéticos necesitamos colocar mutaciones sobre las ramas del árbol.

Bajo el **modelo de sitios infinitos** (*Infinite Sites Model, ISM*):

- cada mutación aparece en una posición nueva del genoma,
- dos mutaciones no ocupan la misma posición,
- no hay mutaciones recurrentes en el mismo sitio,
- las variantes resultantes son bialélicas si usamos el modelo binario.

`msprime` puede representar esta situación usando posiciones continuas en el genoma (`discrete_genome=False`). La colocación de mutaciones sigue un proceso de Poisson sobre las ramas, con una media proporcional a la longitud de la rama, la longitud de la secuencia y la tasa de mutación (Hudson 1983; Baumdicker et al. 2022).

```python
Ne = 10_000
n_ind = 10
L = 100_000
mu = 1e-8

ancestry = msprime.sim_ancestry(
    samples=n_ind,
    population_size=Ne,
    sequence_length=L,
    recombination_rate=0,
    random_seed=21,
)

mts_ism = msprime.sim_mutations(
    ancestry,
    rate=mu,
    model=msprime.BinaryMutationModel(),
    discrete_genome=False,
    random_seed=22,
)

print("Longitud:", mts_ism.sequence_length, "pb")
print("Sitios variables:", mts_ism.num_sites)
print("Mutaciones:", mts_ism.num_mutations)
print("Árboles:", mts_ism.num_trees)
```

### 2.2 Observar las variantes

La `TreeSequence` permite recuperar las variantes directamente a partir de los árboles y las mutaciones.

```python
for variant in list(mts_ism.variants())[:10]:
    print(
        f"posición={variant.site.position:10.3f}",
        f"alelos={variant.alleles}",
        f"genotipos={variant.genotypes}"
    )
```

### Ejercicio 2

Modifica únicamente la tasa de mutación:

$$
\mu = 10^{-9},\;10^{-8},\;10^{-7}
$$

Mantén constante la misma genealogía y observa cómo cambia el número de sitios variables.

**Pregunta:** si la genealogía es exactamente la misma, ¿por qué cambia el número de variantes?

**Pregunta adicional:** ¿qué relación esperas entre el número de mutaciones y la longitud total de las ramas del árbol?

## 2.3 Diversidad y $N_e$

Para una población diploide constante bajo neutralidad y el modelo de sitios infinitos, una relación fundamental es:

$$
\pi \approx 4N_e\mu
$$

para la diversidad nucleotídica esperada por sitio en el límite apropiado.

Esto permite ver de manera práctica por qué $N_e$ y $\mu$ aparecen juntos en muchos resultados de genética de poblaciones. Una genealogía más profunda proporciona más tiempo para acumular mutaciones.

```python
Ne_values = [1_000, 5_000, 10_000, 50_000]
mu = 1e-8
L = 100_000
n_ind = 20

observed_pi = []
expected_pi = []

for i, Ne in enumerate(Ne_values):
    ancestry = msprime.sim_ancestry(
        samples=n_ind,
        population_size=Ne,
        sequence_length=L,
        recombination_rate=0,
        random_seed=100 + i,
    )

    mts = msprime.sim_mutations(
        ancestry,
        rate=mu,
        model=msprime.BinaryMutationModel(),
        discrete_genome=False,
        random_seed=200 + i,
    )

    observed_pi.append(mts.diversity())
    expected_pi.append(4 * Ne * mu)

print("Ne\tπ simulada\tπ esperada aproximada")
for Ne, obs, exp in zip(Ne_values, observed_pi, expected_pi):
    print(f"{Ne:>6}\t{obs:.6g}\t{exp:.6g}")
```

La simulación anterior ilustra una expectativa, no una igualdad exacta. Cada genealogía es una realización aleatoria del proceso y por tanto $π$ presenta variación entre réplicas.

### Ejercicio 3

Repite la simulación anterior varias veces para cada $N_e$. Calcula la media y la desviación estándar de $π$.

Interpreta:

- la relación entre $N_e$ y diversidad,
- la variación entre réplicas,
- y la diferencia entre una expectativa teórica y una realización simulada.

---

# Módulo 3 · Recombinación y *tree sequences*

## 3.1 ¿Qué cambia cuando aparece recombinación?

Sin recombinación, todos los sitios de una región comparten una genealogía.

Con recombinación, una región cromosómica puede tener varios árboles genealógicos marginales:

```text
posición:   0---------|---------|---------|---------L
            árbol 1   árbol 2   árbol 3   árbol 4
```

Un evento de recombinación rompe la asociación entre segmentos del cromosoma y puede producir genealogías diferentes a cada lado del punto de recombinación.

Una **tree sequence** almacena estos árboles marginales y sus relaciones de manera compacta. Esta representación es una de las razones por las que `msprime` puede simular y almacenar grandes cantidades de ancestría de forma eficiente (Kelleher et al. 2016; Baumdicker et al. 2022).

```python
Ne = 10_000
n_ind = 10
L = 1_000_000

ts_no_rec = msprime.sim_ancestry(
    samples=n_ind,
    population_size=Ne,
    sequence_length=L,
    recombination_rate=0,
    random_seed=301,
)

ts_rec = msprime.sim_ancestry(
    samples=n_ind,
    population_size=Ne,
    sequence_length=L,
    recombination_rate=1e-8,
    random_seed=302,
    record_full_arg=True,
)

print("Sin recombinación:", ts_no_rec.num_trees, "árbol")
print("Con recombinación:", ts_rec.num_trees, "árboles")
```

### 3.2 El efecto de la tasa de recombinación

La cantidad de árboles marginales depende de la tasa de recombinación, la longitud de la secuencia, el tamaño efectivo y el tamaño de la muestra.

Una forma útil de pensar en el problema es mediante la tasa de recombinación por sitio y por generación $r$, que en combinación con $N_e$ y la longitud $L$ determina la cantidad de recombinación esperada en la historia ancestral.

```python
Ne = 10_000
n_ind = 10
L = 500_000

r_values = [0, 1e-9, 1e-8, 1e-7]

for i, r in enumerate(r_values):
    ts = msprime.sim_ancestry(
        samples=n_ind,
        population_size=Ne,
        sequence_length=L,
        recombination_rate=r,
        random_seed=400 + i,
    )
    print(f"r = {r:.0e}  ->  {ts.num_trees:5d} árboles marginales")
```

### Ejercicio 4

Investiga experimentalmente cómo cambia el número de árboles cuando:

- duplicas la longitud de la secuencia,
- duplicas la tasa de recombinación,
- y duplicas $N_e$.

Haz una tabla con tus resultados.

**No intentes predecir el número exacto de árboles para una sola simulación. Explica qué tendencia esperas y por qué.**

---

# Módulo 4 · Obtener datos de secuencia mediante modelos de sustitución

## 4.1 Mutación no es lo mismo que sustitución

Hasta ahora hemos usado un modelo de sitios infinitos. Ese modelo es útil para comprender la conexión entre genealogía y segregación, pero no representa todos los procesos posibles de evolución de una secuencia.

Los **modelos de sustitución** describen cómo cambia el estado de un sitio a lo largo de una rama de la genealogía.

`msprime` incluye varios modelos nucleotídicos, entre ellos:

| Modelo | Idea principal |
|---|---|
| **JC69** | Las cuatro bases tienen frecuencias iguales y las sustituciones entre pares de bases tienen la misma probabilidad |
| **HKY** | Permite distinguir transiciones y transversiones y usar frecuencias nucleotídicas distintas |
| **GTR** | Permite tasas relativas distintas para cada tipo de sustitución y frecuencias nucleotídicas especificadas |

Estos modelos se aplican con `sim_mutations()` sobre una genealogía ya simulada (Baumdicker et al. 2022; documentación de `msprime`).

```python
# Generamos UNA sola genealogía para comparar modelos de sustitución.
Ne = 10_000
n_ind = 5
L = 20_000

ancestry_subst = msprime.sim_ancestry(
    samples=n_ind,
    population_size=Ne,
    sequence_length=L,
    recombination_rate=0,
    random_seed=501,
)

print("Árboles de la genealogía:", ancestry_subst.num_trees)
```

## 4.2 Jukes-Cantor (JC69)

JC69 es el modelo más simple de sustitución nucleotídica. Las cuatro bases se tratan simétricamente y las probabilidades de cambio entre bases son iguales.

Lo usaremos primero para obtener una secuencia de ADN a partir de la misma genealogía.

```python
jc69 = msprime.sim_mutations(
    ancestry_subst,
    rate=1e-8,
    model=msprime.JC69(),
    random_seed=502,
)

print("Sitios variables con JC69:", jc69.num_sites)
print("Primeras variantes:")

for variant in list(jc69.variants())[:5]:
    print(variant.site.position, variant.alleles, variant.genotypes)
```

## 4.3 HKY

HKY permite distinguir las **transiciones** de las **transversiones** mediante el parámetro $\kappa$, y permite especificar frecuencias de equilibrio para A, C, G y T.

Esto permite construir una secuencia con un modelo de sustitución menos restrictivo que JC69.

```python
hky_model = msprime.HKY(
    kappa=2.0,
    equilibrium_frequencies=[0.30, 0.20, 0.20, 0.30],
)

hky = msprime.sim_mutations(
    ancestry_subst,
    rate=1e-8,
    model=hky_model,
    random_seed=503,
)

print("Sitios variables con HKY:", hky.num_sites)

for variant in list(hky.variants())[:5]:
    print(variant.site.position, variant.alleles, variant.genotypes)
```

## 4.4 GTR

GTR es más general: permite especificar tasas relativas para los seis tipos de sustitución entre nucleótidos y las frecuencias de equilibrio.

No necesitamos estimar esos parámetros en este taller. El objetivo es entender que `msprime` permite pasar de una genealogía a datos de secuencia bajo distintos modelos de evolución.

```python
gtr_model = msprime.GTR(
    relative_rates=[1, 2, 1, 1, 2, 1],
    equilibrium_frequencies=[0.25, 0.25, 0.25, 0.25],
)

gtr = msprime.sim_mutations(
    ancestry_subst,
    rate=1e-8,
    model=gtr_model,
    random_seed=504,
)

print("Sitios variables con GTR:", gtr.num_sites)

for variant in list(gtr.variants())[:5]:
    print(variant.site.position, variant.alleles, variant.genotypes)
```

### 4.5 Comparar modelos sobre la misma genealogía

Una comparación pedagógicamente útil consiste en mantener fija la genealogía y cambiar únicamente el modelo de evolución de las secuencias.

Así podemos distinguir dos fuentes de variación:

1. **variación genealógica**, producida por la simulación de ancestría;
2. **variación mutacional**, producida al aplicar un modelo de sustitución.

```python
models = {
    "JC69": msprime.JC69(),
    "HKY": msprime.HKY(
        kappa=2.0,
        equilibrium_frequencies=[0.30, 0.20, 0.20, 0.30],
    ),
    "GTR": msprime.GTR(
        relative_rates=[1, 2, 1, 1, 2, 1],
        equilibrium_frequencies=[0.25, 0.25, 0.25, 0.25],
    ),
}

for i, (name, model) in enumerate(models.items()):
    mts = msprime.sim_mutations(
        ancestry_subst,
        rate=1e-8,
        model=model,
        random_seed=600 + i,
    )
    print(f"{name:4s} -> {mts.num_sites:4d} sitios variables")
```

### Ejercicio 5

Usando la misma genealogía:

1. compara JC69, HKY y GTR;
2. cambia $\kappa$ en HKY;
3. cambia las frecuencias nucleotídicas;
4. cambia las tasas relativas de GTR.

Para cada modificación, observa:

- número de sitios variables,
- alelos presentes,
- composición nucleotídica de las secuencias.

Explica qué parámetros pertenecen al **modelo de sustitución** y cuáles pertenecen al **proceso genealógico**.

---

# Módulo 5 · De una `TreeSequence` a datos genéticos

Una de las ventajas prácticas del enfoque de `msprime` es que la misma simulación puede explorarse como:

- genealogía,
- conjunto de sitios variables,
- matriz de genotipos,
- alineamiento de secuencias,
- archivo de tree sequence.

La `TreeSequence` permite recuperar las variantes sin necesidad de construir primero una matriz de genotipos completa. Esto resulta especialmente útil para simulaciones grandes.

```python
# Trabajamos con la simulación GTR anterior.
print("Número de individuos:", gtr.num_individuals)
print("Número de genomas:", gtr.num_samples)
print("Número de sitios:", gtr.num_sites)
print("Número de mutaciones:", gtr.num_mutations)

# Mostrar las primeras variantes como una matriz sencilla.
variants = list(gtr.variants())[:8]

for variant in variants:
    estados = [variant.alleles[g] for g in variant.genotypes]
    print(f"{variant.site.position:8.1f}  {''.join(estados)}")
```

### Obtener un alineamiento FASTA

El objeto `TreeSequence` puede convertir los datos de secuencia simulados a un alineamiento FASTA. Aquí el objetivo es ver que los modelos de sustitución producen datos que pueden entrar en un flujo de análisis de secuencias.

```python
fasta = gtr.as_fasta()

print(fasta[:1000])
```

### Guardar el resultado

El formato `.trees` conserva la ancestría y las mutaciones en la representación de *tree sequence*. El FASTA conserva únicamente las secuencias resultantes. Por tanto, son dos representaciones diferentes de la misma simulación.

```python
# Guardamos el resultado de la simulación.
gtr.dump("simulacion_GTR.trees")

with open("simulacion_GTR.fasta", "w") as f:
    f.write(fasta)

print("Archivos creados:")
print(" - simulacion_GTR.trees")
print(" - simulacion_GTR.fasta")
```

---

# Módulo 6 · Integración: de parámetros poblacionales a datos

Hasta ahora hemos separado los componentes del proceso. Podemos resumir el flujo completo así:

```text
Parámetros poblacionales
        │
        ▼
   sim_ancestry()
        │
        ▼
Genealogía / Tree Sequence
        │
        ├── Ne
        ├── recombinación
        └── modelo de ancestría
        │
        ▼
  sim_mutations()
        │
        ├── modelo de sitios infinitos
        └── modelo de sustitución
        │
        ▼
Datos genéticos
        ├── variantes
        ├── genotipos
        └── secuencias
```

Esta separación es conceptualmente importante. Un mismo conjunto de árboles puede recibir diferentes modelos de mutación. A la inversa, cambiar $N_e$, recombinación o el modelo ancestral modifica la genealogía antes de que se generen las secuencias.

## Ejercicio final · Diseña tu propia simulación

Ahora debes construir **una simulación completa sin recibir los comandos**.

### Objetivo

Simula una población diploide única y genera un conjunto de secuencias de ADN que permita responder:

> **¿Cómo cambia la cantidad y composición de la variación genética cuando modificamos el tamaño efectivo y el modelo de evolución de las secuencias?**

### Condiciones

Tu simulación debe incluir:

- una sola población;
- al menos 10 individuos diploides;
- una región de al menos 10 kb;
- una tasa de recombinación distinta de cero;
- una tasa de mutación explícita;
- una simulación de ancestría con `msprime`;
- un modelo de mutación o sustitución elegido por ti;
- una `TreeSequence`;
- y un alineamiento o conjunto de variantes como resultado final.

### Debes obtener

1. Los parámetros utilizados.
2. El número de árboles marginales.
3. El número de sitios variables.
4. Una representación gráfica de al menos un árbol.
5. Un fragmento del alineamiento o de las variantes.
6. Una explicación de cómo cada parámetro afecta el resultado.

### Restricción

**No copies un bloque completo del taller y cambies solamente los números.** Decide qué modelo quieres probar y consulta el manual oficial de `msprime` para encontrar los argumentos que necesitas.

Manual oficial:

https://tskit.dev/msprime/docs/latest/

Como punto de partida, identifica en el manual:

- `sim_ancestry()`
- `StandardCoalescent`
- `DiscreteTimeWrightFisher`
- `sim_mutations()`
- `BinaryMutationModel`
- `JC69`
- `HKY`
- `GTR`

El objetivo de este ejercicio es comprobar que puedes pasar de una pregunta biológica sencilla a una simulación reproducible y justificar cada uno de sus parámetros.

---

# Resumen de conceptos

| Concepto | Idea central |
|---|---|
| **Wright-Fisher** | Modelo de generaciones discretas y muestreo aleatorio de progenitores |
| **Coalescente de Kingman** | Aproximación retrospectiva en tiempo continuo de la genealogía de una muestra |
| **MRCA** | Ancestro común más reciente de los linajes muestreados |
| **Modelo de sitios infinitos** | Cada mutación ocupa una posición nueva |
| **$N_e$** | Controla la escala temporal de la deriva y de las genealogías |
| **Recombinación** | Divide el genoma en segmentos con genealogías potencialmente diferentes |
| **Tree sequence** | Representación compacta de los árboles marginales y sus cambios a lo largo del genoma |
| **JC69** | Modelo simétrico de sustitución nucleotídica |
| **HKY** | Distingue transiciones y transversiones y permite frecuencias nucleotídicas desiguales |
| **GTR** | Modelo reversible general con tasas relativas y frecuencias de equilibrio |
| **`sim_ancestry()`** | Simula la historia ancestral |
| **`sim_mutations()`** | Superpone mutaciones sobre la historia ancestral |

### Referencias

- Baumdicker, F. et al. (2022). *Efficient ancestry and mutation simulation with msprime 1.0*. **Genetics**, 220, iyab229. https://doi.org/10.1093/genetics/iyab229
- Hudson, R. R. (1983). *Properties of a neutral allele model with intragenic recombination*. **Theoretical Population Biology**, 23, 183–201. https://doi.org/10.1016/0040-5809(83)90013-8
- Kelleher, J., Etheridge, A. M. & McVean, G. (2016). *Efficient Coalescent Simulation and Genealogical Analysis for Large Sample Sizes*. **PLoS Computational Biology**, 12, e1004842. https://doi.org/10.1371/journal.pcbi.1004842
- Kingman, J. F. C. (1982). *The coalescent*. **Stochastic Processes and their Applications**, 13, 235–248. https://doi.org/10.1016/0304-4149(82)90011-4
- Wright, S. (1931). *Evolution in Mendelian Populations*. **Genetics**, 16, 97–159. https://doi.org/10.1093/genetics/16.2.97
- Manual oficial de `msprime`: https://tskit.dev/msprime/docs/latest/
