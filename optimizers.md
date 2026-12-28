# Guía detallada de los 29 optimizadores de EvoloPy

Todos los algoritmos registrados en EvoloPy resuelven el mismo problema: **minimizar** una función objetivo $f(\mathbf{x})$ dentro de una caja $[\mathbf{lb}, \mathbf{ub}] \subset \mathbb{R}^d$.

El objetivo de esta guía es separar el **cuento** (la metáfora animal, física o evolutiva del artículo original) de la **maquinaria matemática real** que ejecuta cada archivo en `EvoloPy/optimizers/`. Para cada método encontrarás una explicación coloquial ("en cristiano"), las ecuaciones exactas fieles al código de este repositorio, los hiperparámetros por defecto, su parentesco real con otros algoritmos y las particularidades o detalles heredados del código cuando existen.

## Índice

1. [Mapa de parentesco: ¿cuáles son parecidos y cuáles son "PSO con otro animal"?](#1-mapa-de-parentesco-cuáles-son-parecidos-y-cuáles-son-pso-con-otro-animal)
2. [Familia A — Enjambres y atracción al líder (12)](#2-familia-a--enjambres-y-atracción-al-líder)
   - [PSO](#pso--particle-swarm-optimization) · [BAT](#bat--bat-algorithm) · [GWO](#gwo--grey-wolf-optimizer) · [WOA](#woa--whale-optimization-algorithm) · [MFO](#mfo--moth-flame-optimization) · [SCA](#sca--sine-cosine-algorithm) · [HHO](#hho--harris-hawks-optimization) · [SSA](#ssa--salp-swarm-algorithm) · [MVO](#mvo--multi-verse-optimizer) · [FFA](#ffa--firefly-algorithm) · [JAYA](#jaya--jaya-algorithm) · [CS](#cs--cuckoo-search)
3. [Familia B — Evolutivos clásicos y Evolución Diferencial adaptativa (5)](#3-familia-b--evolutivos-clásicos-y-evolución-diferencial-adaptativa)
   - [GA](#ga--genetic-algorithm) · [DE](#de--differential-evolution) · [LSHADE](#lshade--success-history-adaptive-de-with-lpsr) · [JSO](#jso--algorithm-jso) · [SHADE_ILS](#shade_ils--shade-with-iterative-local-search)
4. [Familia C — Estrategias Evolutivas y Métodos Basados en Distribuciones (6)](#4-familia-c--estrategias-evolutivas-y-métodos-basados-en-distribuciones)
   - [CEM](#cem--cross-entropy-method) · [SNES](#snes--separable-natural-evolution-strategies) · [PGPE](#pgpe--policy-gradients-with-parameter-based-exploration-clipup) · [CMAES](#cmaes--covariance-matrix-adaptation-evolution-strategy) · [BIPOP_CMAES](#bipop_cmaes--bi-population-active-cma-es) · [LMMAES](#lmmaes--limited-memory-matrix-adaptation-evolution-strategy)
5. [Familia D — Modelos Sustitutos y Optimización Bayesiana (3)](#5-familia-d--modelos-sustitutos-y-optimización-bayesiana)
   - [TPE](#tpe--tree-structured-parzen-estimator) · [DYCORS](#dycors--dynamic-coordinate-search-with-cubic-rbf-surrogate) · [TURBO](#turbo--trust-region-bayesian-optimization)
6. [Familia E — Física Estadística / SDE y MCMC (2)](#6-familia-e--física-estadística--sde-y-mcmc)
   - [CBO](#cbo--consensus-based-optimization) · [PTSA](#ptsa--parallel-tempering--replica-exchange-monte-carlo)
7. [Familia F — Optimización Global Determinista (1)](#7-familia-f--optimización-global-determinista)
   - [DIRECT](#direct--dividing-rectangles)

## Notación común

- $d$ (`dim`): dimensión del vector de decisión $\mathbf{x} \in \mathbb{R}^d$.
- $N$ o $\lambda$ (`PopSize`): tamaño de población (o número de candidatos evaluados por iteración).
- $T$ (`iters`): número máximo de iteraciones; $t \in \{0, \dots, T-1\}$ (o $t \in \{1, \dots, T\}$ en los módulos heredados que empiezan en 1).
- $\mathbf{lb}, \mathbf{ub} \in \mathbb{R}^d$: cotas inferior y superior por dimensión; $\mathbf{span} = \mathbf{ub} - \mathbf{lb}$.
- $\mathbf{u} \in [0, 1]^d$: coordenadas normalizadas usadas por la mayoría de los 15 optimizadores nuevos, mapeadas a la caja real mediante $\mathbf{x} = \mathbf{lb} + \mathbf{u} \odot \mathbf{span}$.
- $\mathbf{x}^*$: mejor solución encontrada hasta el momento (*incumbent*).
- $\odot$: producto elemento a elemento (Hadamard).
- $\operatorname{clip}(\mathbf{z}, \mathbf{lb}, \mathbf{ub})$: recorte por coordenada para mantener el vector dentro de la caja.
- $\mathcal{U}(a, b)$: distribución uniforme en $[a, b]$; $\mathcal{N}(\mu, \sigma^2)$: distribución normal; $\operatorname{Cauchy}(\mu, \gamma)$: distribución de Cauchy.
- $\mathbb{I}(\cdot)$: función indicadora ($1$ si se cumple la condición, $0$ en caso contrario).

---

## 1. Mapa de parentesco: ¿cuáles son parecidos y cuáles son "PSO con otro animal"?

La crítica clásica a las metaheurísticas bio-inspiradas (Sörensen 2015, *Metaheuristics—the metaphor exposed*; Camacho-Villalón et al. 2020–2023) señala que gran parte del "zoológico" (lobos, ballenas, polillas, halcones, murciélagos, salpas, universos) comparte exactamente la misma plantilla algebraica:

> **Moverse hacia el mejor (o hacia los top-$k$) + ruido aleatorio cuya amplitud decrece con el tiempo.**

Cuando quitas la metáfora, muchos algoritmos que suenan muy distintos en el papel resultan ser variaciones menores de `PSO`, de `GWO` o de una misma fórmula de salto aleatorio alrededor del líder. En contraste, los métodos de evolución diferencial adaptativa, estrategias evolutivas de covarianza, modelos sustitutos/bayesianos, ecuaciones diferenciales estocásticas (SDE), MCMC multitemperatura y partición determinista sí introducen **maquinaria matemática genuinamente distinta**.

### Tabla maestra de similitudes (los 29 optimizadores)

| Optimizador | Familia matemática real | ¿A qué se parece / de qué deriva? | Qué cambia realmente (sin la metáfora) | Novedad matemática frente a su base | Costo extra por iteración (sin contar $f$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `PSO` | Enjambre / líder | Base clásica (1995) | Velocidad con inercia decreciente jalada hacia $\mathbf{p}_i$ y $\mathbf{g}$ | Molde original de atracción con memoria personal y global | $O(Nd)$ |
| `BAT` | Enjambre / líder | `PSO` simplificado | Quita `pBest` e inercia decreciente; añade salto gaussiano cerca de $\mathbf{x}^*$ y filtro de aceptación | Aceptación voraz probabilística con "volumen" $A$ y "pulso" $r$ | $O(Nd)$ |
| `GWO` | Enjambre / líder | `PSO` sin velocidad (top-3) | Promedia 3 posiciones perturbadas alrededor de los 3 mejores ($\alpha,\beta,\delta$) con radio $a: 2\to 0$ | Elimina inercia/velocidad; usa promedio de 3 líderes (introduce sesgo al origen) | $O(Nd)$ |
| `WOA` | Enjambre / líder | Híbrido `GWO` + `MFO` | Moneda $p=0.5$: mitad de las veces encierro tipo `GWO`, mitad espiral tipo `MFO` | Combina encierro lineal (también hacia un agente aleatorio) con espiral logarítmica | $O(Nd)$ |
| `MFO` | Enjambre / líder | Variante de `PSO`/líderes | Cada agente gira en espiral logarítmica hacia su llama asignada; reduce llamas hasta 1 | Trayectoria oscilatoria en espiral y lista elitista decreciente de atractivos | $O(Nd + N\log N)$ |
| `SCA` | Enjambre / líder | Prima directa de `GWO` | Reemplaza el factor aleatorio $A$ por $r_1\sin(r_2)$ o $r_1\cos(r_2)$ con amplitud decreciente | Ninguna estructural; misma contracción al líder (también con sesgo al origen) | $O(Nd)$ |
| `HHO` | Enjambre / líder | `GWO` recargado con árbol | Usa $E$ (idéntico al $A$ de `GWO`) para elegir entre 2 exploraciones y 4 ataques con Lévy | Búsqueda local voraz de 1 paso con vuelos de Lévy dentro de las picadas | $O(Nd)$ (+ evals extra) |
| `SSA` | Enjambre / líder | `MVO` (misma fórmula líder) | Mitad superior salta alrededor de $\mathbf{x}^*$ con radio gaussiano $c_1$; mitad inferior promedia con el vecino anterior | Promediado en cadena $(\mathbf{x}_i+\mathbf{x}_{i-1})/2$ y decaimiento gaussiano de $c_1$ | $O(Nd)$ |
| `MVO` | Enjambre / líder | `SSA` + copia de líder | Copia coordenadas de mejores a peores y teletransporta cerca de $\mathbf{x}^*$ con radio $TDR$ | Copia tipo cruce por coordenada + ley de potencia $t^{1/6}$ (mismo salto que `SSA`) | $O(Nd + N\log N)$ |
| `FFA` | Enjambre / líder | `PSO` multi-atractivo | Cada agente es atraído hacia *todos* los mejores con peso $e^{-\gamma r_{ij}^2}$ | Interacción por pares dependiente de distancia (subgrupos locales) | $O(N^2 d)$ |
| `JAYA` | Enjambre / líder | `PSO` minimalista sin params | Empuja hacia el mejor y *lejos* del peor; solo acepta si mejora | Cero hiperparámetros de control y selección voraz 1 a 1 | $O(Nd)$ |
| `CS` | Enjambre / líder | `DE` + vuelos de Lévy | Fase 1: salto de Lévy escalado por $(\mathbf{x}_i - \mathbf{x}^*)$; Fase 2: diferencia entre 2 nidos | Cola pesada (Lévy) + selección voraz en dos fases (doble costo de evals) | $O(Nd)$ (2× evals) |
| `GA` | Evolutivo clásico | Base clásica (1975) | Ruleta, cruce de 1 punto, mutación puntual en 1 gen, elitismo y borrado de clones | Recombinación discreta por corte de cromosomas (sin usar geometría continua) | $O(Nd + N\log N)$ |
| `DE` | Evolución Diferencial | Base clásica (1997) | Mutación por diferencia de 2 vectores aleatorios + cruce binomial + selección voraz | Tamaño y orientación de paso auto-escalados por la dispersión poblacional | $O(Nd)$ |
| `LSHADE` | DE adaptativa | Evolución moderna de `DE` | `current-to-pbest/1/bin` + archivo externo + memoria de $(F,CR)$ + LPSR | Media ponderada de Lehmer sobre éxitos y reducción lineal de población | $O(Nd + N\log N)$ |
| `JSO` | DE adaptativa | Ajuste fino sobre `LSHADE` | `LSHADE` con pesos $F_w$ por etapa, límites en $F/CR$, $p$ decreciente y slot fijo $(0.9,0.9)$ | Programación por fases exploración/explotación y memoria suavizada | $O(Nd + N\log N)$ |
| `SHADE_ILS` | DE híbrida (memética) | `SHADE` + `MTS-LS1` | Alterna `SHADE` (sin LPSR) con búsqueda local por coordenadas y reinicios por estancamiento | Acopla búsqueda global adaptativa con refinamiento coordenado persistente | $O(Nd + N\log N)$ |
| `CEM` | Distribución (ES) | Base distribucional (1999) | Ajusta una gaussiana diagonal a la media y varianza del top 25% con suavizado | Minimización de divergencia KL (MLE sobre conjunto élite) | $O(Nd + N\log N)$ |
| `SNES` | Distribución (ES) | Prima natural de `CEM` | Actualiza gaussiana diagonal con gradiente natural y pesos por rango | Geometría de Fisher (invarianza a escala de $\sigma$ y transformaciones monótonas) | $O(Nd + N\log N)$ |
| `PGPE` | Distribución (ES) | Pariente cercano de `SNES` | Muestrea pares espejo $\boldsymbol{\mu}\pm\boldsymbol{\epsilon}$ y mueve $\boldsymbol{\mu}$ con `ClipUp` | Reducción de varianza antitética + actualización con momento y velocidad acotada | $O(Nd + N\log N)$ |
| `CMAES` | Distribución (ES) | Salto de 2.º orden sobre `ES` | Adapta matriz de covarianza completa $\mathbf{C}$ y rutas evolutivas para el paso $\sigma$ | Rotación/estiramiento del elipsoide (aproxima Hessiano inverso) y CSA | $O(Nd^2 + d^3)$ |
| `BIPOP_CMAES` | Distribución (ES) | `CMAES` + activo + reinicios | Agrega actualización negativa (aprende de los peores) y alterna reinicios grandes/chicos | Actualización activa rank-$\mu$ y balance de presupuesto bi-poblacional | $O(Nd^2 + d^3)$ |
| `LMMAES` | Distribución (ES) | `CMAES` de bajo rango | Reemplaza la matriz $d\times d$ por $m = 4+\lfloor 3\ln d\rfloor$ vectores de ruta | Elimina descomposición espectral $O(d^3)$; baja a $O(md)$ por candidato | $O(Nmd)$ |
| `TPE` | Sustituto / Bayesiano | Independiente (KDE bayesiano) | Divide historial en 20% bueno / 80% malo y ajusta KDE 1D para maximizar $\ell(\mathbf{u})/g(\mathbf{u})$ | Modelo generativo $p(\mathbf{u}\vert y)$ equivalente a *Expected Improvement* | $O(n_{\text{cand}} n_{\text{hist}} d)$ |
| `DYCORS` | Sustituto / Bayesiano | Independiente (RBF + DCS) | Interpola superficie RBF cúbica + cola lineal; perturba menos coordenadas con el tiempo | Modelo de respuesta global $r^3$ con selección multicriterio valor/distancia | $O(n_{\text{fit}}^3 + n_{\text{cand}} n_{\text{fit}} d)$ |
| `TURBO` | Sustituto / Bayesiano | Independiente (GP local) | Ajusta Proceso Gaussiano Matérn 5/2 dentro de una caja de confianza adaptativa con reinicios | *Thompson Sampling* sobre posterior GP exacto en región de confianza móvil | $O(n_{\text{fit}}^3 + n_{\text{cand}}^3)$ |
| `CBO` | Física estadística / SDE | Pariente teórico de enjambres | Promedio de consenso exponencial $e^{-\alpha f}$ + dinámica Euler-Maruyama anisotrópica | Derivación vía SDE de partículas y principio de Laplace (sin seguir al `best` brusco) | $O(Nd)$ |
| `PTSA` | Física estadística / MCMC | Independiente (SA paralelo) | $M$ cadenas de Metropolis a distintas temperaturas con intercambio periódico de réplicas | Balance detallado entre temperaturas para cruzar barreras energéticas | $O(Nd)$ |
| `DIRECT` | Global determinista | Independiente (Lipschitziano) | Parte hiperrectángulos en la envolvente convexa inferior de $(\text{diámetro}, f)$ sin azar | Optimización global determinista 100% reproducible sin constante de Lipschitz | $O(R\log R + Rd)$ |

> **Lectura rápida de la columna de similitudes:** si quieres comparar algoritmos *realmente* distintos en un experimento sin probar 5 clones del mismo concepto, basta elegir 1 representante de cada bloque real (por ejemplo `PSO`, `JAYA`, `GA`, `LSHADE`, `SNES`, `BIPOP_CMAES`, `LMMAES`, `DYCORS`/`TURBO`, `TPE`, `CBO`, `PTSA` y `DIRECT`).

### Mapa rápido de linajes

```text
Enjambres / atracción al líder
├── PSO (1995) ──┬── BAT (sin pBest + salto local + aceptación A/r)
│                └── JAYA (sin velocidad + repele al peor + sin hiperparámetros)
├── GWO (2014) ──┬── SCA (misma contracción con sin/cos)
│                ├── WOA (50% GWO + 50% espiral MFO)
│                └── HHO (mismo control E + 4 ataques + vuelos de Lévy)
├── MFO (2015) ───── espiral logarítmica con llamas decrecientes (prestada a WOA)
├── MVO (2016) ◄───► SSA (2017) (idéntica fórmula de salto alrededor del líder)
├── FFA (2008) ───── atracción por pares con decaimiento exponencial en distancia
└── CS  (2009) ───── vuelos de Lévy + perturbación diferencial tipo DE

Evolutivos / Evolución Diferencial
├── GA (1975) ────── cruce de 1 punto + ruleta + elitismo (clásico independiente)
└── DE (1997) ──┬── LSHADE (2014) ──┬── JSO (2017) (pesos F_w y reglas por etapa)
                │                   └── SHADE_ILS (2018) (SHADE + MTS-LS1 + reinicios)

Estrategias Evolutivas / Distribuciones
├── Gaussianas diagonales: CEM (1999) ◄───► SNES (2011) ◄───► PGPE (2010/2020)
└── Covarianza / correlaciones: CMAES (2001) ──┬── BIPOP_CMAES (2009) (activo + reinicios)
                                               └── LMMAES (2019) (bajo rango O(md))

Sustitutos / Optimización Bayesiana
├── TPE (2011) ───── KDE 1D separando buenos vs malos (maximiza l/g)
├── DYCORS (2013) ── RBF cúbica + perturbación dinámica decreciente de coordenadas
└── TURBO (2019) ─── GP Matérn 5/2 local en región de confianza + Thompson Sampling

Física Estadística / Optimización Determinista
├── CBO (2017/2021)  SDE de partículas con consenso Laplace
├── PTSA (1986/2005) MCMC paralelo + intercambio de réplicas (Replica Exchange)
└── DIRECT (1993) ── partición determinista de hiperrectángulos (sin azar)
```

### Guía rápida: ¿cuál elegir según el problema?

| Escenario | Mejores opciones en EvoloPy | Evitar / tener cuidado con |
| :--- | :--- | :--- |
| Función **muy cara** de evaluar (pocas evaluaciones) | `TURBO`, `DYCORS`, `TPE` | `CS` (2× evals), `GA`, enjambres clásicos |
| Paisaje **rotado o mal condicionado** (valles diagonales) | `CMAES`, `BIPOP_CMAES`, `LSHADE`, `JSO` | `GWO`, `SCA`, `CEM`, `SNES` (no modelan rotaciones) |
| **Dimensión alta** ($d \ge 50$) | `LMMAES`, `SHADE_ILS`, `SNES`, `DYCORS` | `CMAES`/`BIPOP_CMAES` ($O(d^3)$), `FFA` ($O(N^2 d)$) |
| **Multimodal duro** con barreras entre valles | `BIPOP_CMAES`, `PTSA`, `JSO`, `SHADE_ILS` | `PSO` y `GWO` (convergencia prematura), `CEM` |
| **Reproducibilidad 100% determinista** (sin semilla) | `DIRECT` | Todos los demás (son estocásticos) |
| Presupuesto corto **sin ajustar nada** | `JAYA`, `LSHADE`, `CMAES` | `PSO` ($V_{\max}=6.0$ fijo), `BAT`, `FFA` |
| **Benchmarks desplazados** ($\mathbf{x}^* \neq \mathbf{0}$) | `LSHADE`, `JSO`, `CMAES`, `BIPOP_CMAES`, `DE` | `GWO`, `SCA`, `WOA` (sesgo hacia el origen) |

---

## 2. Familia A — Enjambres y atracción al líder

Los 12 algoritmos de esta familia mantienen una población de puntos y la actualizan moviendo cada agente hacia el mejor (o los mejores) con distintos grados de inercia, oscilación o ruido. Varios de ellos son implementaciones heredadas de los primeros años de EvoloPy, por lo que esta sección también documenta las peculiaridades reales del código.

### PSO — Particle Swarm Optimization

Archivo: [EvoloPy/optimizers/PSO.py](EvoloPy/optimizers/PSO.py) · Referencia: Kennedy & Eberhart (1995)

**En cristiano:** imagina una bandada buscando comida. Cada partícula recuerda el mejor sitio que *ella misma* ha visitado ($\mathbf{p}_i$) y también conoce el mejor sitio que ha encontrado *todo el grupo* ($\mathbf{g}$). En cada paso conserva parte de su velocidad anterior (inercia), pero se siente jalada a la vez hacia su recuerdo personal y hacia el líder global, con dos tironeos aleatorios independientes.

**La matemática detrás:**

Hiperparámetros por defecto: $w_{\max} = 0.9$, $w_{\min} = 0.2$, $c_1 = 2.0$, $c_2 = 2.0$, $V_{\max} = 6.0$.

La inercia decae linealmente en cada iteración $t \in \{0, \dots, T-1\}$:

$$w(t) = w_{\max} - t\,\frac{w_{\max} - w_{\min}}{T}$$

Con $\mathbf{r}_1, \mathbf{r}_2 \sim \mathcal{U}(0, 1)^d$ independientes para cada partícula:

$$\mathbf{v}_i^{(t+1)} = \operatorname{clip}\!\left(w(t)\,\mathbf{v}_i^{(t)} + c_1\,\mathbf{r}_1 \odot (\mathbf{p}_i - \mathbf{x}_i^{(t)}) + c_2\,\mathbf{r}_2 \odot (\mathbf{g} - \mathbf{x}_i^{(t)}),\; -V_{\max},\; V_{\max}\right)$$

$$\mathbf{x}_i^{(t+1)} = \mathbf{x}_i^{(t)} + \mathbf{v}_i^{(t+1)}$$

La posición se recorta a $[\mathbf{lb}, \mathbf{ub}]$ al inicio de la siguiente iteración, justo antes de evaluarse.

**Parentesco y balance:** es el molde original sobre el que se inspiró (o reescribió) buena parte de los optimizadores de enjambre. Es rápido en funciones suaves/unimodales y muy fácil de entender, pero su $V_{\max} = 6.0$ fijo depende de la escala del dominio (en $[-600, 600]$ es lentísimo; en $[0, 1]$ satura los bordes) y tiende a converger prematuramente en paisajes multimodales.

---

### BAT — Bat Algorithm

Archivo: [EvoloPy/optimizers/BAT.py](EvoloPy/optimizers/BAT.py) · Referencia: Yang (2010)

**En cristiano:** sin la historia de la ecolocalización, es literalmente un **`PSO` simplificado**: elimina la memoria personal (`pBest`) y la inercia decreciente, cambia los coeficientes aleatorios por una sola "frecuencia" escalar $Q_i$, y añade un pequeño temblor gaussiano alrededor del líder junto con una moneda para decidir si acepta el movimiento.

**La matemática detrás:**

Hiperparámetros fijos en el código: $Q_{\min} = 0$, $Q_{\max} = 2$, volumen $A = 0.5$, tasa de pulso $r = 0.5$.

Para cada murciélago $i$:

$$Q_i = Q_{\min} + (Q_{\min} - Q_{\max})\,u, \qquad u \sim \mathcal{U}(0, 1)$$

$$\mathbf{v}_i^{(t+1)} = \mathbf{v}_i^{(t)} + (\mathbf{x}_i^{(t)} - \mathbf{x}^*)\,Q_i, \qquad \mathbf{s}_i = \mathbf{x}_i^{(t)} + \mathbf{v}_i^{(t+1)}$$

Si $u_1 > r$, reemplaza el candidato por un paso local gaussiano alrededor del mejor global:

$$\mathbf{s}_i = \mathbf{x}^* + 0.001\,\boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$$

Finalmente acepta $\mathbf{x}_i \leftarrow \mathbf{s}_i$ si $f(\mathbf{s}_i) \le f(\mathbf{x}_i)$ y $u_2 < A$.

**Parentesco y balance:** variante directa de `PSO` con búsqueda local aleatoria y aceptación probabilística.

**En EvoloPy:**
- $A$ y $r$ permanecen constantes en `0.5` (en el artículo completo $A$ decae y $r$ crece con $t$).
- Como usa `Qmin - Qmax`, $Q_i \in [-2, 0]$, lo que invierte el signo de $(\mathbf{x}_i - \mathbf{x}^*)$ y efectivamente jala la velocidad *hacia* $\mathbf{x}^*$.
- El código recorta `Sol[i]` (la posición vieja) en lugar de `S[i]` (el candidato nuevo) antes de evaluar `objf(S[i])`, así que puede evaluar puntos fuera de $[\mathbf{lb}, \mathbf{ub}]$.

---

### GWO — Grey Wolf Optimizer

Archivo: [EvoloPy/optimizers/GWO.py](EvoloPy/optimizers/GWO.py) · Referencia: Mirjalili, Mirjalili & Lewis (2014)

**En cristiano:** en vez de guardar velocidades ni seguir a un solo líder como `PSO`, guarda los **3 mejores individuos** ($\alpha$, $\beta$ y $\delta$). En cada iteración, cada agente calcula tres propuestas (una orbitando cerca de cada líder) y se mueve exactamente al promedio de esas tres propuestas. Una perilla $a$ baja de $2$ a $0$ para pasar de saltos grandes (exploración) a encogerse sobre los líderes (explotación).

**La matemática detrás:**

Con $a(t) = 2 - \frac{2t}{T}$, para cada líder $k \in \{\alpha, \beta, \delta\}$ y cada coordenada $j \in \{1, \dots, d\}$ se sortean $r_1, r_2 \sim \mathcal{U}(0, 1)$ independientes:

$$A_k = 2\,a(t)\,r_1 - a(t) \in [-a(t),\, a(t)], \qquad C_k = 2\,r_2 \in [0, 2]$$

$$D_k = \lvert C_k\,x_{k,j} - x_{i,j}^{(t)} \rvert, \qquad X_k = x_{k,j} - A_k\,D_k$$

$$x_{i,j}^{(t+1)} = \frac{X_\alpha + X_\beta + X_\delta}{3}$$

**Parentesco y balance:** esencialmente un `PSO` sin velocidad que sigue al promedio de 3 líderes con radio decreciente. Pocos parámetros y convergencia rápida en funciones centradas en el origen. Sin embargo, sufre un **sesgo estructural hacia el origen ($\mathbf{0}$)**: cuando $x_{k,j} = 0$, $D_k = \lvert x_{i,j}\rvert$ y $X_k = -A_k \lvert x_{i,j}\rvert$ contrae directamente hacia cero, haciendo que luzca artificialmente fuerte en benchmarks clásicos (F1–F4, F9–F11) y pierda rendimiento cuando el óptimo está desplazado.

---

### WOA — Whale Optimization Algorithm

Archivo: [EvoloPy/optimizers/WOA.py](EvoloPy/optimizers/WOA.py) · Referencia: Mirjalili & Lewis (2016)

**En cristiano:** literalmente un híbrido con lanzamiento de moneda ($p = 0.5$) entre **`GWO`** y **`MFO`**. La mitad de las veces hace exactamente la fórmula de encierro de `GWO` (hacia $\mathbf{x}^*$ cuando $|A|<1$, o hacia una ballena elegida al azar cuando $|A|\ge 1$). La otra mitad hace exactamente la espiral logarítmica de `MFO` alrededor de $\mathbf{x}^*$.

**La matemática detrás:**

Con $a(t) = 2 - \frac{2t}{T}$, $a_2(t) = -1 - \frac{t}{T}$, $A = 2\,a(t)\,r_1 - a(t)$, $C = 2\,r_2$, $b = 1$, $l = (a_2(t) - 1)\,u + 1$ y $p, r_1, r_2, u \sim \mathcal{U}(0, 1)$ (sorteados por agente, aplicados a todas las coordenadas):

$$x_{i,j}^{(t+1)} = \begin{cases} x_{\text{rand},j} - A\,\lvert C\,x_{\text{rand},j} - x_{i,j}^{(t)}\rvert, & \text{si } p < 0.5 \text{ y } \lvert A\rvert \ge 1, \\ x^*_j - A\,\lvert C\,x^*_j - x_{i,j}^{(t)}\rvert, & \text{si } p < 0.5 \text{ y } \lvert A\rvert < 1, \\ \lvert x^*_j - x_{i,j}^{(t)}\rvert\,e^{bl}\cos(2\pi l) + x^*_j, & \text{si } p \ge 0.5. \end{cases}$$

**Parentesco y balance:** fusión directa de `GWO` (ramas de encierro) + `MFO` (rama espiral). La exploración hacia un agente aleatorio mejora un poco la diversidad respecto a `GWO`, pero hereda el mismo sesgo al origen en las ramas de encierro.

---

### MFO — Moth Flame Optimization

Archivo: [EvoloPy/optimizers/MFO.py](EvoloPy/optimizers/MFO.py) · Referencia: Mirjalili (2015)

**En cristiano:** mantiene un ranking elitista de las $N$ mejores posiciones encontradas ("llamas", combinando la generación anterior y la actual). Cada polilla da una vuelta en espiral logarítmica alrededor de la llama que le corresponde. Conforme avanzan las iteraciones, la lista de llamas activas se recorta hasta que al final todas giran alrededor de la única mejor solución.

**La matemática detrás:**

Número de llamas activas y parámetro de estrechamiento (con $b = 1$):

$$N_F(t) = \operatorname{round}\!\left(N - t\,\frac{N - 1}{T}\right), \qquad a(t) = -1 - \frac{t}{T}$$

Sea $F$ la población elitista ordenada de tamaño $N$ (obtenida al ordenar `previous_population ∪ best_flames` y conservar los $N$ mejores). Para cada agente $i$ y coordenada $j$, sea $k = i$ si $i \le N_F(t)$ o $k = N_F(t)$ si $i > N_F(t)$. Con $l = (a(t) - 1)\,u + 1$, $u \sim \mathcal{U}(0, 1)$:

$$D_{i,j} = \lvert F_{k,j} - x_{i,j}^{(t)} \rvert, \qquad x_{i,j}^{(t+1)} = D_{i,j}\,e^{bl}\cos(2\pi l) + F_{k,j}$$

**Parentesco y balance:** es una variante de atracción a múltiples líderes con oscilación espiral amortiguada (la misma espiral que posteriormente reutilizó `WOA`). Conserva buena diversidad al inicio gracias a la asignación 1 a 1 con varias llamas.

**En EvoloPy:** el ciclo inicia en `Iteration = 1` con condición `while Iteration < Max_iteration`, de modo que ejecuta `iters - 1` actualizaciones y deja `convergence[0] = 0.0`.

---

### SCA — Sine Cosine Algorithm

Archivo: [EvoloPy/optimizers/SCA.py](EvoloPy/optimizers/SCA.py) · Referencia: Mirjalili (2016)

**En cristiano:** es la versión sin metáfora animal de **`GWO`**. En lugar de usar tres líderes, usa solo al mejor global $\mathbf{x}^*$; y en lugar de multiplicar la distancia $|r_3 x^*_j - x_{i,j}|$ por un aleatorio $A \in [-a, a]$, la multiplica por $r_1\sin(r_2)$ o $r_1\cos(r_2)$, donde la amplitud $r_1$ cae linealmente de $2$ a $0$. El seno/coseno solo decide si el paso oscila hacia adentro o hacia afuera del líder.

**La matemática detrás:**

Con $a = 2$, $r_1(t) = a - t\,\frac{a}{T}$, y por cada $(i, j)$ sorteando $r_2 \sim \mathcal{U}(0, 2\pi)$, $r_3 \sim \mathcal{U}(0, 2)$, $r_4 \sim \mathcal{U}(0, 1)$:

$$x_{i,j}^{(t+1)} = \begin{cases} x_{i,j}^{(t)} + r_1(t)\sin(r_2)\,\lvert r_3\,x^*_j - x_{i,j}^{(t)}\rvert, & \text{si } r_4 < 0.5, \\ x_{i,j}^{(t)} + r_1(t)\cos(r_2)\,\lvert r_3\,x^*_j - x_{i,j}^{(t)}\rvert, & \text{si } r_4 \ge 0.5. \end{cases}$$

**Parentesco y balance:** estructuralmente casi idéntico a `GWO` (un solo líder, sin velocidad, contracción lineal). Su simplicidad es total, pero su convergencia suele ser más ruidosa y lenta que métodos adaptativos, y también presenta sesgo hacia el origen cuando $x^*_j = 0$.

---

### HHO — Harris Hawks Optimization

Archivo: [EvoloPy/optimizers/HHO.py](EvoloPy/optimizers/HHO.py) · Referencia: Heidari et al. (2019)

**En cristiano:** un **`GWO` recargado con un árbol de decisiones**. Usa exactamente la misma variable oscilante decreciente (aquí llamada "energía del conejo" $E$, idéntica al $A$ de `GWO`) para decidir si explora o ataca. En ataque elige al azar entre cuatro variantes alrededor de $\mathbf{x}^*$; en dos de ellas prueba primero una propuesta directa y, si no mejora, intenta un segundo salto con ruido de cola pesada (**vuelo de Lévy**).

**La matemática detrás:**

Energía de escape y fuerza de salto:

$$E_1(t) = 2\!\left(1 - \frac{t}{T}\right), \qquad E = E_1(t)\,(2r_0 - 1), \qquad J = 2(1 - r_J)$$

- **Exploración** ($\lvert E \rvert \ge 1$), con $q \sim \mathcal{U}(0, 1)$:

$$\mathbf{x}_i^{(t+1)} = \begin{cases} \mathbf{x}_{\text{rand}} - r_1\,\lvert \mathbf{x}_{\text{rand}} - 2r_2\,\mathbf{x}_i \rvert, & q < 0.5, \\ (\mathbf{x}^* - \bar{\mathbf{x}}) - r_3\,(\mathbf{lb} + r_4\,\mathbf{span}), & q \ge 0.5. \end{cases}$$

- **Explotación** ($\lvert E \rvert < 1$), con $r \sim \mathcal{U}(0, 1)$:
  1. Asedio duro ($r \ge 0.5, \lvert E\rvert < 0.5$): $\mathbf{x}_i \leftarrow \mathbf{x}^* - E\,\lvert \mathbf{x}^* - \mathbf{x}_i \rvert$.
  2. Asedio suave ($r \ge 0.5, \lvert E\rvert \ge 0.5$): $\mathbf{x}_i \leftarrow (\mathbf{x}^* - \mathbf{x}_i) - E\,\lvert J\,\mathbf{x}^* - \mathbf{x}_i \rvert$.
  3. Asedio suave con picadas rápidas ($r < 0.5, \lvert E\rvert \ge 0.5$): evalúa $\mathbf{X}_1 = \mathbf{x}^* - E\,\lvert J\,\mathbf{x}^* - \mathbf{x}_i \rvert$; si no mejora, evalúa $\mathbf{X}_2 = \mathbf{X}_1 + \mathbf{S} \odot \operatorname{L\acute{e}vy}(d)$ con $\beta = 1.5$ y $\mathbf{S} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$.
  4. Asedio duro con picadas rápidas ($r < 0.5, \lvert E\rvert < 0.5$): igual al caso 3, pero sustituyendo $\mathbf{x}_i$ por la media poblacional $\bar{\mathbf{x}}$.

**Parentesco y balance:** combina el esquema de control $E$ de `GWO` con saltos de Lévy y comprobación voraz de `CS`.

**En EvoloPy:**
- Consume más de `PopSize` evaluaciones por iteración porque las picadas rápidas llaman a `objf(X1)` y eventualmente a `objf(X2)`.
- En las ramas de picadas rápidas, la comparación `objf(X1) < fitness` usa la variable escalar `fitness` que quedó del *último* agente evaluado en el bucle anterior, en vez del fitness individual del halcón $i$.

---

### SSA — Salp Swarm Algorithm

Archivo: [EvoloPy/optimizers/SSA.py](EvoloPy/optimizers/SSA.py) · Referencia: Mirjalili et al. (2017)

**En cristiano:** parte la población en dos mitades. La primera mitad ("líderes") da saltos aleatorios alrededor de la mejor solución $\mathbf{x}^*$ con un radio que cae muy rápido como media campana gaussiana ($c_1$). La segunda mitad ("seguidores") simplemente se mueve al punto medio entre ella misma y el individuo anterior en el arreglo.

**La matemática detrás:**

Con $c_1(t) = 2\exp\!\left(-\left(\frac{4t}{T}\right)^2\right)$:

- Para $i < N/2$ (con $c_2, c_3 \sim \mathcal{U}(0, 1)$):

$$x_{i,j}^{(t+1)} = \begin{cases} x^*_j + c_1(t)\,\big((ub_j - lb_j)\,c_2 + lb_j\big), & c_3 < 0.5, \\ x^*_j - c_1(t)\,\big((ub_j - lb_j)\,c_2 + lb_j\big), & c_3 \ge 0.5. \end{cases}$$

- Para $i \ge N/2$:

$$\mathbf{x}_i^{(t+1)} = \frac{\mathbf{x}_i^{(t)} + \mathbf{x}_{i-1}^{(t+1)}}{2}$$

**Parentesco y balance:** la ecuación de los líderes es **algebraicamente idéntica** a la fase de *wormhole* de `MVO` (solo cambia el calendario de decaimiento: gaussiano en `SSA` vs ley de potencia en `MVO`).

**En EvoloPy:**
- `SSA.py` fija `N = 50` en la línea 14, ignorando el parámetro `PopSize` que pasa el usuario.
- Empieza el bucle en `Iteration = 1` con `while Iteration < Max_iteration`, dejando `convergence[0] = 0.0`.
- El término `(ub_j - lb_j)*c2 + lb_j` **no** está centrado en $0$ cuando $lb_j \neq -ub_j$, introduciendo desplazamiento asimétrico en cajas no centradas.

---

### MVO — Multi-Verse Optimizer

Archivo: [EvoloPy/optimizers/MVO.py](EvoloPy/optimizers/MVO.py) · Referencia: Mirjalili, Mirjalili & Hatamlou (2016)

**En cristiano:** hace dos cosas bastante directas en cada iteración: (1) para las peores soluciones, copia al azar algunas coordenadas de una solución buena (en el paper por ruleta; en este código siempre del mejor); y (2) con una probabilidad creciente (`WEP`), teletransporta coordenadas al azar alrededor de la mejor solución usando una escala decreciente (`TDR`), con la misma fórmula que `SSA`.

**La matemática detrás:**

Para $t \in \{1, \dots, T\}$, con $WEP_{\min} = 0.2$, $WEP_{\max} = 1.0$:

$$WEP(t) = WEP_{\min} + t\,\frac{WEP_{\max} - WEP_{\min}}{T}, \qquad TDR(t) = 1 - \left(\frac{t}{T}\right)^{1/6}$$

Las fitness ordenadas se normalizan con norma $\ell_2$: $\mathbf{NI} = \mathbf{f}_{\text{sorted}} / \|\mathbf{f}_{\text{sorted}}\|_2$. Para cada agente $i \ge 1$ y coordenada $j$:

1. Si $r_1 < NI_i$: copia $x_{i,j} \leftarrow x_{k,j}$ (donde $k$ es el donante).
2. Si $r_2 < WEP(t)$:

$$x_{i,j} \leftarrow \begin{cases} x^*_j + TDR(t)\,\big((ub_j - lb_j)\,r_4 + lb_j\big), & r_3 < 0.5, \\ x^*_j - TDR(t)\,\big((ub_j - lb_j)\,r_4 + lb_j\big), & r_3 > 0.5. \end{cases}$$

**Parentesco y balance:** hermano gemelo de `SSA` en el operador de búsqueda local (con el mismo sesgo de `(ub - lb)*r4 + lb` en cajas no simétricas), combinado con copia directa de coordenadas desde mejores soluciones.

**En EvoloPy:**
- Justo después de llamar a `RouletteWheelSelection(-sorted_Inflation_rates)`, el código ejecuta `White_hole_index = 0`, por lo que siempre copia coordenadas del mejor universo (`Sorted_universes[0]`).
- Es el único módulo de EvoloPy que importa `sklearn.preprocessing.normalize`.

---

### FFA — Firefly Algorithm

Archivo: [EvoloPy/optimizers/FFA.py](EvoloPy/optimizers/FFA.py) · Referencia: Yang (2008 / 2009)

**En cristiano:** a diferencia de `PSO` o `GWO` (donde todos siguen a un único líder), aquí cada luciérnaga es jalada hacia **todas** las demás luciérnagas que sean mejores que ella. El truco bonito es que la fuerza de atracción cae rápido con la distancia: si dos soluciones están lejos casi no se ven, lo que permite que la población forme subgrupos alrededor de distintos mínimos locales al mismo tiempo.

**La matemática detrás:**

Hiperparámetros por defecto: $\alpha_0 = 0.5$, $\beta_0 = 1.0$, $\beta_{\min} = 0.2$, $\gamma = 1.0$.

En cada iteración $k$, el ruido $\alpha$ decae geométricamente con $\delta = 1 - (10^{-4}/0.9)^{1/T}$, es decir $\alpha \leftarrow (1 - \delta)\alpha$. Para cada par $(i, j)$ con $f(\mathbf{x}_i) > f(\mathbf{x}_j)$:

$$r_{ij} = \|\mathbf{x}_i - \mathbf{x}_j\|_2, \qquad \beta(r_{ij}) = (\beta_0 - \beta_{\min})\,e^{-\gamma r_{ij}^2} + \beta_{\min}$$

$$\mathbf{x}_i \leftarrow (1 - \beta)\,\mathbf{x}_i + \beta\,\mathbf{x}_j + \alpha\,(\mathbf{u} - 0.5) \odot \mathbf{span}, \qquad \mathbf{u} \sim \mathcal{U}(0, 1)^d$$

**Parentesco y balance:** generalización multi-atractivo con alcance local de `PSO` (si $\gamma \to 0$ y solo atrae al mejor, se parece a un `PSO` sin inercia). Su costo por iteración es $O(N^2 d)$ por el doble bucle, así que se vuelve lento con poblaciones grandes.

**En EvoloPy:** la línea `ns = np.clip(ns, lb, ub)` está comentada, por lo que las luciérnagas pueden salirse de la caja $[\mathbf{lb}, \mathbf{ub}]$.

---

### JAYA — JAYA Algorithm

Archivo: [EvoloPy/optimizers/JAYA.py](EvoloPy/optimizers/JAYA.py) · Referencia: Rao (2016)

**En cristiano:** probablemente el algoritmo más honesto y minimalista del grupo: no inventa ningún animal y no tiene **ningún hiperparámetro** específico que afinar. Cada punto simplemente intenta acercarse al mejor del grupo y alejarse del peor al mismo tiempo; si la nueva posición mejora, se queda con ella; si no, la descarta.

**La matemática detrás:**

Sin parámetros de control. Para cada agente $i$ y coordenada $j$, con $r_1, r_2 \sim \mathcal{U}(0, 1)$:

$$x'_{i,j} = x_{i,j}^{(t)} + r_1\,(x_{\text{best},j} - \lvert x_{i,j}^{(t)}\rvert) - r_2\,(x_{\text{worst},j} - \lvert x_{i,j}^{(t)}\rvert)$$

Se recorta $\mathbf{x}'_i = \operatorname{clip}(\mathbf{x}'_i, \mathbf{lb}, \mathbf{ub})$ y se aplica selección voraz:

$$\mathbf{x}_i^{(t+1)} = \begin{cases} \mathbf{x}'_i, & \text{si } f(\mathbf{x}'_i) < f(\mathbf{x}_i^{(t)}), \\ \mathbf{x}_i^{(t)}, & \text{en caso contrario.} \end{cases}$$

**Parentesco y balance:** primo minimalista de `PSO` (sin velocidad, añadiendo repulsión explícita del peor y selección voraz). Ideal como *baseline* rápido cuando no quieres ajustar hiperparámetros.

**En EvoloPy:**
- `Worst_score` se inicializa en `0.0` (en vez de `-inf`), así que si la función solo toma valores negativos (como `F8` o `F19`), `Worst_pos` se queda estancado en el vector cero.
- El valor absoluto $\lvert x_{i,j}\rvert$ introduce asimetría cuando las coordenadas son negativas.

---

### CS — Cuckoo Search

Archivo: [EvoloPy/optimizers/CS.py](EvoloPy/optimizers/CS.py) · Referencia: Yang & Deb (2009)

**En cristiano:** hace dos barridos completos en cada iteración, siempre quedándose solo con las mejoras (selección voraz). En el primero realiza **vuelos de Lévy** (muchos pasos diminutos y, de vez en cuando, un salto enorme de cola pesada para escapar de valles locales) escalados por la distancia al mejor. En el segundo ("nidos abandonados") simplemente perturba una fracción de coordenadas usando la diferencia entre dos individuos elegidos al azar: exactamente la misma idea vectorial de **`DE`**.

**La matemática detrás:**

Hiperparámetros: $\beta = 3/2$, probabilidad de descubrimiento $p_a = 0.25$.

- **Fase 1 — Vuelos de Lévy** (algoritmo de Mantegna):

$$\sigma_u = \left(\frac{\Gamma(1+\beta)\sin(\pi\beta/2)}{\Gamma((1+\beta)/2)\,\beta\,2^{(\beta-1)/2}}\right)^{1/\beta}, \qquad \mathbf{s}_{\text{L}} = \frac{\mathbf{u}}{\lvert \mathbf{v}\rvert^{1/\beta}}, \quad \mathbf{u}\sim\mathcal{N}(\mathbf{0},\sigma_u^2\mathbf{I}),\; \mathbf{v}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$$

$$\mathbf{x}'_i = \operatorname{clip}\!\left(\mathbf{x}_i + 0.01\,\mathbf{s}_{\text{L}} \odot (\mathbf{x}_i - \mathbf{x}^*) \odot \boldsymbol{\epsilon},\; \mathbf{lb},\; \mathbf{ub}\right), \qquad \boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$$

- **Fase 2 — Reemplazo de nidos (`empty_nests`)**, equivalente a una mutación diferencial con máscara aleatoria:

$$\mathbf{x}''_i = \mathbf{x}'_i + r\,(\mathbf{x}'_{\pi_1(i)} - \mathbf{x}'_{\pi_2(i)}) \odot \mathbb{I}(\mathbf{U} > p_a), \qquad r\sim\mathcal{U}(0,1),\; \mathbf{U}\sim\mathcal{U}(0,1)^d$$

Ambas fases aceptan el candidato si $f(\text{nuevo}) \le f(\text{actual})$.

**Parentesco y balance:** puente natural entre enjambres (`PSO` en Fase 1 con cola pesada) y Evolución Diferencial (`DE` en Fase 2).

**En EvoloPy:** realiza **dos** evaluaciones completas de la población por iteración ($2N$ evaluaciones/iteración, más $N$ iniciales), por lo que en comparaciones por número de iteraciones tiene el doble de presupuesto que un algoritmo estándar.

---

## 3. Familia B — Evolutivos clásicos y Evolución Diferencial adaptativa

Aquí el mecanismo ya no consiste en "atraer hacia un líder con ruido decreciente". En `GA` se recombinan vectores por corte; en la familia `DE` los pasos se construyen a partir de **diferencias vectoriales** de la propia población, lo que adapta automáticamente la escala y la orientación del paso al valle actual.

### GA — Genetic Algorithm

Archivo: [EvoloPy/optimizers/GA.py](EvoloPy/optimizers/GA.py) · Referencia: Holland (1975)

**En cristiano:** el clásico algoritmo evolutivo. Los mejores individuos tienen más boletos en una ruleta para reproducirse; cada pareja "corta" sus vectores en un índice aleatorio e intercambia las mitades (*crossover*); de vez en cuando se reemplaza al azar una sola coordenada de un hijo (*mutación*); los 2 mejores pasan intactos (*elitismo*); y si aparecen individuos duplicados se sustituyen por nuevos puntos aleatorios para no perder diversidad.

**La matemática detrás:**

Hiperparámetros por defecto: probabilidad de cruce $p_c = 1.0$, probabilidad de mutación por individuo $p_m = 0.01$, elitismo `keep = 2`.

- **Selección por ruleta** con fitness invertido (para minimización):

$$s_i = f_{\max} - f_i, \qquad P(i) = \frac{s_i}{\sum_{k=1}^N s_k}$$

- **Cruce de 1 punto**: dado $k \sim \mathcal{U}\{0, \dots, d-1\}$,

$$\mathbf{o}_1 = (p_{1,0:k},\, p_{2,k:d}), \qquad \mathbf{o}_2 = (p_{2,0:k},\, p_{1,k:d})$$

- **Mutación puntual**: si $u < p_m$, elige $j \sim \mathcal{U}\{0, \dots, d-1\}$ y asigna $x_j \sim \mathcal{U}(lb_j, ub_j)$.
- **Deduplicación (`clearDups`)**: elimina filas repetidas con `np.unique(..., axis=0)` y rellena el tamaño perdido con puntos uniformes en $[\mathbf{lb}, \mathbf{ub}]$.

**Parentesco y balance:** independiente clásico. Muy conocido y útil en espacios discretos/combinatorios, pero en optimización continua suele quedar rezagado frente a `DE` y `CMAES` porque el cruce de 1 punto ignora la geometría continua y las correlaciones entre variables.

**En EvoloPy:**
- Requiere que `PopSize` sea **par** (el bucle de cruce avanza de 2 en 2 desde `keep = 2`).
- Inicializa `scores` con valores aleatorios en $[0, 1]$, por lo que el cruce de la iteración `0` se hace antes de evaluar la función objetivo real por primera vez.

---

### DE — Differential Evolution

Archivo: [EvoloPy/optimizers/DE.py](EvoloPy/optimizers/DE.py) · Referencia: Storn & Price (1997)

**En cristiano:** en lugar de inventar un tamaño de paso fijo o seguir a un líder, usa la propia geometría de la nube de soluciones. Elige tres individuos distintos al azar, resta dos de ellos para obtener un vector de diferencia y suma una fracción ($F$) de esa diferencia al tercero. Si la población está esparcida, da pasos gigantes; cuando se junta en un valle estrecho, automáticamente da pasos pequeños y alineados con el valle. Luego mezcla coordenadas con el padre (`CR`) y solo sobrevive el mejor.

**La matemática detrás (`DE/rand/1/bin`):**

Hiperparámetros por defecto: factor de mutación $F = 0.5$, tasa de cruce $CR = 0.7$.

Para cada individuo $i$, elige $r_1, r_2, r_3 \neq i$ distintos entre sí:

$$v_{i,j} = x_{r_1,j} + F\,(x_{r_2,j} - x_{r_3,j})$$

$$u_{i,j} = \begin{cases} v_{i,j}, & \text{si } \text{rand}_j \le CR, \\ x_{i,j}, & \text{en caso contrario.} \end{cases}$$

Se recorta $\mathbf{u}_i = \operatorname{clip}(\mathbf{u}_i, \mathbf{lb}, \mathbf{ub})$ y se aplica selección voraz: $\mathbf{x}_i \leftarrow \mathbf{u}_i$ si $f(\mathbf{u}_i) < f(\mathbf{x}_i)$.

**Parentesco y balance:** base de `LSHADE`, `JSO` y `SHADE_ILS`. Sorprendentemente fuerte, sin sesgo hacia el origen y robusto al ruido, aunque el rendimiento depende bastante de $F$ y $CR$ fijos.

**En EvoloPy:**
- No fuerza el índice $j_{\text{rand}}$ en el cruce binomial (si todos los aleatorios superan $CR$, el hijo puede ser una copia idéntica del padre).
- En el bucle de evaluación inicial escribe `population_fitness[p] = fitness` (usando `p` en lugar de `i`), de modo que los individuos $0 \dots N-2$ arrancan con fitness $\infty$ hasta la primera iteración.

---

### LSHADE — Success-History Adaptive DE with LPSR

Archivo: [EvoloPy/optimizers/LSHADE.py](EvoloPy/optimizers/LSHADE.py) · Referencia: Tanabe & Fukunaga (CEC 2014)

**En cristiano:** la versión moderna de competición de `DE`. Mejora al `DE` básico con tres ideas muy efectivas:
1. **Apunta hacia el top 11%** (`pbest`) usando además un archivo de soluciones viejas descartadas para no perder diversidad al restar vectores.
2. **Aprende sus propios $F$ y $CR$**: guarda una memoria circular de los valores que *sí* lograron mejorar y da más peso a los que lograron mejoras más grandes (media de Lehmer).
3. **Encoge la población linealmente (LPSR)**: mucha gente explorando al principio, pocos concentrados afinando precisión al final.

**La matemática detrás:**

Hiperparámetros (Tanabe & Fukunaga 2014): $H = 5$, $p = 0.11$, $r_{\text{arc}} = 1.4$, $N_{\min} = \min(4, N_{\text{init}})$. Memorias inicializadas en $M_F = 0.5$, $M_{CR} = 0.5$.

- **Muestreo de parámetros** (slot $r_i \sim \mathcal{U}\{0, \dots, H-1\}$):

$$F_i \sim \operatorname{Cauchy}(M_{F,r_i}, 0.1) \;\text{ truncado a } (0, 1], \qquad CR_i = \begin{cases} 0, & M_{CR,r_i} = -1, \\ \operatorname{clip}(\mathcal{N}(M_{CR,r_i}, 0.1), 0, 1), & \text{en otro caso.} \end{cases}$$

- **Mutación `current-to-pbest/1/bin`** con $\mathbf{x}_{\text{pbest}}$ del top $\max(2, \operatorname{round}(pN))$ y $\tilde{\mathbf{x}}_{r_2} \in P \cup A$ (población $\cup$ archivo):

$$\mathbf{v}_i = \mathbf{x}_i + F_i\,(\mathbf{x}_{\text{pbest}} - \mathbf{x}_i) + F_i\,(\mathbf{x}_{r_1} - \tilde{\mathbf{x}}_{r_2})$$

Los desbordamientos se reparan por punto medio ($\frac{lb_j + x_{i,j}}{2}$ o $\frac{ub_j + x_{i,j}}{2}$). Luego aplica cruce binomial garantizando al menos un índice $j_{\text{rand}}$ tomado de $\mathbf{v}_i$, y selección voraz síncrona (los padres reemplazados por mejoras estrictas entran al archivo).

- **Actualización de memoria (media ponderada de Lehmer)** sobre éxitos $S_F, S_{CR}$ con $w_k = \frac{\Delta f_k}{\sum_j \Delta f_j}$:

$$\operatorname{mean}_{WL}(S) = \frac{\sum_k w_k S_k^2}{\sum_k w_k S_k}$$

- **Reducción lineal de población (LPSR)**:

$$N_{t+1} = \operatorname{round}\!\left(\frac{N_{\min} - N_{\text{init}}}{T}\,(t+1) + N_{\text{init}}\right)$$

(conservando siempre los $N_{t+1}$ mejores individuos y recortando el archivo a $\operatorname{round}(r_{\text{arc}} N_{t+1})$).

**Parentesco y balance:** uno de los optimizadores continuos de propósito general más fuertes de EvoloPy. Sin sesgo al origen, auto-adaptativo y muy competitivo tanto en unimodales como en multimodales complejos.

---

### JSO — Algorithm jSO

Archivo: [EvoloPy/optimizers/JSO.py](EvoloPy/optimizers/JSO.py) · Referencia: Brest, Maučec & Bošković (CEC 2017)

**En cristiano:** un ajuste fino sobre **`LSHADE`** (ganador en CEC 2017) que pone disciplina según la etapa del presupuesto: al principio frena la atracción excesiva hacia `pbest` ($F_w = 0.7F$), evita cruces demasiado chicos y pone techo a $F$ para explorar bien; hacia el final aprieta la atracción ($F_w = 1.2F$) y encoge la élite `pbest` del 25% al 12.5%. Además reserva un cajón de memoria permanente en $(0.9, 0.9)$ para nunca olvidar la capacidad de dar pasos largos y suaviza cada actualización de memoria promediándola con su valor anterior.

**La matemática detrás:**

Hiperparámetros: $H = 5$ ($M_F = 0.3$, $M_{CR} = 0.8$ en slots $0\dots 3$; slot $4$ fijo permanentemente en $(M_F, M_{CR}) = (0.9, 0.9)$), $p_{\max} = 0.25$, $p_{\min} = 0.125$, $r_{\text{arc}} = 1.4$.

Con progreso normalizado $\tau = \frac{t+1}{T}$:

- Fracción de líderes: $p(\tau) = p_{\max} - (p_{\max} - p_{\min})\,\tau$.
- Acotamiento por etapa:
  - $CR \ge 0.7$ si $\tau < 0.25$; $CR \ge 0.6$ si $0.25 \le \tau < 0.5$.
  - $F \le 0.7$ si $\tau < 0.6$.
- Peso diferencial $F_w$:

$$F_w = \begin{cases} 0.7\,F, & \tau < 0.2, \\ 0.8\,F, & 0.2 \le \tau < 0.4, \\ 1.2\,F, & \tau \ge 0.4. \end{cases}$$

- Mutación `current-to-pbest-w/1/bin`:

$$\mathbf{v}_i = \mathbf{x}_i + F_w\,(\mathbf{x}_{\text{pbest}} - \mathbf{x}_i) + F\,(\mathbf{x}_{r_1} - \tilde{\mathbf{x}}_{r_2})$$

- Memoria suavizada sobre los slots $0 \dots H-2$: $M_F \leftarrow \frac{1}{2}(M_F + \operatorname{mean}_{WL}(S_F))$ y análogo para $M_{CR}$; más LPSR idéntico a `LSHADE`.

**Parentesco y balance:** evolución directa de `LSHADE`. Suele mejorar el equilibrio entre exploración temprana y explotación tardía, especialmente en funciones de alta precisión.

---

### SHADE_ILS — SHADE with Iterative Local Search

Archivo: [EvoloPy/optimizers/SHADE_ILS.py](EvoloPy/optimizers/SHADE_ILS.py) · Referencia: Molina, LaTorre & Herrera (CEC 2018)

**En cristiano:** un híbrido pensado para problemas de escala media y grande. Alterna iteraciones normales de `SHADE` (como `LSHADE`, pero manteniendo fijo el tamaño de población) con rondas de "cirugía fina" coordenada por coordenada (`MTS-LS1`) alrededor del mejor punto actual. Si pasa 15 iteraciones seguidas sin mejorar, reinicia la población conservando al campeón: la mitad alrededor de él (búsqueda local) y la otra mitad repartida al azar por toda la caja (búsqueda global).

**La matemática detrás:**

Hiperparámetros: $H = 5$, $p = 0.11$, $r_{\text{arc}} = 1.4$, periodo de búsqueda local `ls_period = 5`, límite de estancamiento `stag_limit = 15`, radio inicial $\mathbf{sr}_0 = 0.2\,\mathbf{span}$, mínimo $10^{-12}\,\mathbf{span}$.

- **Iteraciones normales** ($t \bmod 5 \neq 0$): paso síncrono idéntico a `SHADE` (`current-to-pbest/1/bin`, archivo externo, media ponderada de Lehmer), sin LPSR.
- **Iteraciones de búsqueda local** ($t \bmod 5 = 0$): ejecuta `PopSize` evaluaciones de **MTS-LS1** persistente recorriendo las dimensiones activas $d$:
  1. Prueba $\mathbf{x}^*_d - sr_d$. Si mejora, actualiza $\mathbf{x}^*$ y pasa a la siguiente coordenada.
  2. Si no mejora, en la siguiente evaluación prueba $\mathbf{x}^*_d + 0.5\,sr_d$ y luego avanza de coordenada.
  3. Tras un barrido completo sin mejoras, reduce $\mathbf{sr} \leftarrow 0.5\,\mathbf{sr}$ (si baja de $10^{-12}\,\mathbf{span}$, reinicia esa coordenada a $0.2\,\mathbf{span}$).
  4. Si encontró mejora, reemplaza al peor individuo de la población con $\mathbf{x}^*$.
- **Reinicio por estancamiento** (15 iteraciones sin mejora): reinicia memoria/archivo/$\mathbf{sr}$ y reconstruye la población con $\mathbf{x}^*$, la mitad de los restantes con $\mathcal{N}(\mathbf{x}^*, (0.2\,\mathbf{span})^2)$ y la otra mitad uniforme en $[\mathbf{lb}, \mathbf{ub}]$.

**Parentesco y balance:** combina `SHADE` con búsqueda lineal por coordenadas. Cada iteración consume exactamente `PopSize` evaluaciones. Muy potente en problemas parcial o totalmente separables y de dimensión media/alta.

---
## 4. Familia C — Estrategias Evolutivas y Métodos Basados en Distribuciones

Aquí el paradigma cambia por completo: en lugar de "mover individuos" de una iteración a otra, el algoritmo mantiene una **distribución de probabilidad** (típicamente una gaussiana $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$) sobre el espacio normalizado $[0, 1]^d$. En cada iteración muestrea candidatos, evalúa $f$, y actualiza los parámetros de la distribución para concentrar masa de probabilidad en las regiones prometedoras.

### CEM — Cross-Entropy Method

Archivo: [EvoloPy/optimizers/CEM.py](EvoloPy/optimizers/CEM.py) · Referencias: Rubinstein (1999); de Boer et al. (2005)

**En cristiano:** la forma más sencilla y honesta de optimizar con distribuciones. Lanzas una nube gaussiana de puntos, te quedas con el mejor 25% (la élite) y vuelves a centrar y ajustar el ancho de tu nube usando la media y la varianza de esa élite, suavizando el cambio para no colapsar de golpe sobre un solo punto.

**La matemática detrás:**

Hiperparámetros en $[0, 1]^d$: fracción élite `elite_frac = 0.25` ($k = \min(N, \max(2, \operatorname{round}(0.25 N)))$), suavizado $\alpha = 0.7$, $\sigma_0 = 0.3$, piso/techo de varianza $v \in [10^{-8}, 1.0]$.

1. Muestreo diagonal:

$$\mathbf{u}_i = \operatorname{clip}\!\left(\boldsymbol{\mu}^{(t)} + \sqrt{\mathbf{v}^{(t)}} \odot \mathbf{z}_i,\; 0,\; 1\right), \qquad \mathbf{z}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$$

2. Selección de las $k$ mejores muestras finitas $\mathcal{E}$, cálculo de media y varianza empíricas (MLE, equivalente a minimizar la divergencia KL / entropía cruzada):

$$\hat{\boldsymbol{\mu}}_{\mathcal{E}} = \frac{1}{k}\sum_{i\in\mathcal{E}}\mathbf{u}_i, \qquad \hat{\mathbf{v}}_{\mathcal{E}} = \frac{1}{k}\sum_{i\in\mathcal{E}}(\mathbf{u}_i - \hat{\boldsymbol{\mu}}_{\mathcal{E}})^2$$

3. Actualización suavizada:

$$\boldsymbol{\mu}^{(t+1)} = \operatorname{clip}\!\left(\alpha\,\hat{\boldsymbol{\mu}}_{\mathcal{E}} + (1-\alpha)\,\boldsymbol{\mu}^{(t)},\; 0,\; 1\right), \qquad \mathbf{v}^{(t+1)} = \operatorname{clip}\!\left(\alpha\,\hat{\mathbf{v}}_{\mathcal{E}} + (1-\alpha)\,\mathbf{v}^{(t)},\; 10^{-8},\; 1.0\right)$$

**Parentesco y balance:** base conceptual de las estrategias distribucionales. Muy simple, rápido ($O(Nd)$) y tolerante al ruido, pero al usar covarianza diagonal no captura correlaciones entre variables y puede colapsar prematuramente si el paisaje tiene valles curvos.

---

### SNES — Separable Natural Evolution Strategies

Archivo: [EvoloPy/optimizers/SNES.py](EvoloPy/optimizers/SNES.py) · Referencia: Schaul, Glasmachers & Schmidhuber (GECCO 2011)

**En cristiano:** el primo matemáticamente elegante de `CEM`. En vez de recalcular media y varianza "a secas" sobre una élite, da un paso en la dirección del **gradiente natural** de la esperanza del fitness bajo una gaussiana diagonal. Usar el gradiente natural (escalado por la información de Fisher) asegura pasos bien calibrados sin importar cuán grande o chico sea $\sigma$; y reemplazar los valores crudos de $f$ por **utilidades basadas en rango** hace que una función multiplicada por $10^9$ o elevada al cubo se comporte exactamente igual.

**La matemática detrás:**

Hiperparámetros en $[0, 1]^d$: $\eta_\mu = 1.0$, $\eta_\sigma = \min\!\left(1.0, \frac{3 + \ln d}{5\sqrt{d}}\right)$, $\sigma_0 = 0.3$, $\log\sigma \in [\ln(10^{-10}), \ln(2)]$.

1. Muestreo con $\mathbf{s}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$: $\mathbf{u}_i = \operatorname{clip}(\boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{s}_i, 0, 1)$.
2. Pesos de utilidad por rango (ordenados de mejor a peor, suma cero):

$$\tilde{u}_k = \max\!\left(0,\; \ln\!\left(\frac{n}{2} + 1\right) - \ln k\right), \qquad u_k = \frac{\tilde{u}_k}{\sum_{j=1}^n \tilde{u}_j} - \frac{1}{n}$$

3. Gradientes naturales exactos para una gaussiana factorizada:

$$\mathbf{g}_\mu = \sum_{k=1}^n u_k\,\mathbf{s}_{(k)}, \qquad \mathbf{g}_M = \sum_{k=1}^n u_k\,(\mathbf{s}_{(k)}^2 - \mathbf{1})$$

4. Actualización exponencial de desviaciones y paso en la media:

$$\boldsymbol{\mu} \leftarrow \operatorname{clip}(\boldsymbol{\mu} + \eta_\mu\,\boldsymbol{\sigma}\odot\mathbf{g}_\mu,\; 0,\; 1), \qquad \log\boldsymbol{\sigma} \leftarrow \operatorname{clip}\!\left(\log\boldsymbol{\sigma} + \operatorname{clip}\!\left(\tfrac{1}{2}\eta_\sigma\,\mathbf{g}_M, -1, 1\right)\right)$$

**Parentesco y balance:** versión con geometría de información de `CEM` y versión separable (diagonal) de las estrategias evolutivas naturales. Escala linealmente en $d$, es invariante a transformaciones estrictamente monótonas de $f$, aunque tampoco modela correlaciones cruzadas entre variables.

---

### PGPE — Policy Gradients with Parameter-based Exploration (ClipUp)

Archivo: [EvoloPy/optimizers/PGPE.py](EvoloPy/optimizers/PGPE.py) · Referencias: Sehnke et al. (2010); Toklu, Liskowski & Srivastava (PPSN 2020)

**En cristiano:** pariente muy cercano de `SNES`, pero con dos trucos muy inteligentes:
1. **Muestreo espejo (antitético)**: nunca evalúa un punto aislado; siempre evalúa pares $\boldsymbol{\mu} + \boldsymbol{\epsilon}$ y $\boldsymbol{\mu} - \boldsymbol{\epsilon}$. Comparando ambos lados se estima la pendiente local con mucha menos varianza (similar a diferencias finitas en direcciones aleatorias).
2. **`ClipUp`**: mueve el centro $\boldsymbol{\mu}$ normalizando el gradiente estimado, aplicando momento (inercia) y recortando la rapidez máxima de la velocidad para avanzar de forma suave y estable.

**La matemática detrás:**

Hiperparámetros en $[0, 1]^d$: $\sigma_0 = 0.25 \in [10^{-4}, 0.5]$, `center_lr` $\alpha_\mu = 0.15$, `stdev_lr` $\alpha_\sigma = 0.1$, cambio relativo máx de $\sigma$: $0.2$, momento $m = 0.9$, $v_{\max} = 2\alpha_\mu = 0.3$.

1. Genera $P = \lfloor N/2 \rfloor$ perturbaciones $\boldsymbol{\epsilon}_k = \boldsymbol{\sigma}\odot\mathbf{z}_k$ y evalúa los pares $\boldsymbol{\mu} + \boldsymbol{\epsilon}_k$ y $\boldsymbol{\mu} - \boldsymbol{\epsilon}_k$ (recortados a $[0,1]^d$). Si $N$ es impar, evalúa también $\boldsymbol{\mu}$.
2. Ranking centrado (de $+0.5$ para el mejor a $-0.5$ para el peor), dando $r_k^+$ y $r_k^-$ a cada par. Con $r_{t,k} = r_k^+ - r_k^-$, $r_{s,k} = \frac{1}{2}(r_k^+ + r_k^-)$ y línea base $b = \bar{r}_s$:

$$\mathbf{g}_\mu = \frac{1}{P}\sum_{k=1}^P \frac{1}{2}\,r_{t,k}\,\boldsymbol{\epsilon}_k, \qquad \mathbf{g}_\sigma = \frac{1}{P}\sum_{k=1}^P (r_{s,k} - b)\,\frac{\boldsymbol{\epsilon}_k^2 - \boldsymbol{\sigma}^2}{\boldsymbol{\sigma}}$$

3. Actualización **ClipUp** para $\boldsymbol{\mu}$ y actualización relativa recortada para $\boldsymbol{\sigma}$:

$$\mathbf{v} \leftarrow m\,\mathbf{v} + \alpha_\mu\,\frac{\mathbf{g}_\mu}{\|\mathbf{g}_\mu\|_2}, \qquad \text{si } \|\mathbf{v}\|_2 > v_{\max}:\;\mathbf{v}\leftarrow v_{\max}\frac{\mathbf{v}}{\|\mathbf{v}\|_2}, \qquad \boldsymbol{\mu} \leftarrow \operatorname{clip}(\boldsymbol{\mu} + \mathbf{v}, 0, 1)$$

$$\boldsymbol{\sigma} \leftarrow \operatorname{clip}\!\left(\boldsymbol{\sigma}\odot\left(1 + \operatorname{clip}\!\left(\alpha_\sigma\frac{\mathbf{g}_\sigma}{\boldsymbol{\sigma}}, -0.2, 0.2\right)\right),\; 10^{-4},\; 0.5\right)$$

**Parentesco y balance:** familia `ES` diagonal junto con `CEM` y `SNES`. Muy usado en búsqueda de políticas de aprendizaje por refuerzo y optimización ruidosa.

---

### CMAES — Covariance Matrix Adaptation Evolution Strategy

Archivo: [EvoloPy/optimizers/CMAES.py](EvoloPy/optimizers/CMAES.py) · Referencias: Hansen & Ostermeier (2001); Hansen (2016)

**En cristiano:** el **estándar de oro** de la optimización continua de caja negra en dimensión baja y media. Mientras `CEM`, `SNES` y `PGPE` solo pueden estirar su nube gaussiana a lo largo de los ejes coordenados, `CMAES` adapta la **matriz de covarianza completa $\mathbf{C}$**: aprende a girar y alargar su elipse en cualquier ángulo para deslizarse por valles diagonales y estrechísimos (en esencia, aprende sin derivadas una aproximación al inverso del Hessiano). Además mantiene dos "rutas evolutivas": si los pasos consecutivos apuntan en la misma dirección agranda $\sigma$; si rebotan en direcciones opuestas encoge $\sigma$ (CSA).

**La matemática detrás:**

Hiperparámetros (defaults del tutorial Hansen 2016, en $[0, 1]^d$): $\lambda = N$, $\mu = \max(1, \lfloor\lambda/2\rfloor)$, $\sigma_0 = 0.3 \in [10^{-12}, 10]$, pesos logarítmicos $w_i \propto \ln(\mu + 0.5) - \ln i$ ($\sum w_i = 1$), $\mu_{\text{eff}} = (\sum w_i^2)^{-1}$.

1. Descomposición espectral $\mathbf{C} = \mathbf{B}\mathbf{D}^2\mathbf{B}^\top$ y muestreo:

$$\mathbf{y}_i = \mathbf{B}\mathbf{D}\mathbf{z}_i, \qquad \mathbf{u}_i = \operatorname{clip}(\mathbf{m} + \sigma\,\mathbf{y}_i,\; 0,\; 1), \qquad \mathbf{z}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$$

2. Actualización de la media y desplazamiento normalizado:

$$\mathbf{m}' = \operatorname{clip}\!\left(\sum_{i=1}^\mu w_i\,\mathbf{u}_{(i)},\; 0,\; 1\right), \qquad \mathbf{y}_w = \frac{\mathbf{m}' - \mathbf{m}}{\sigma}$$

3. Rutas evolutivas isotrópica ($\mathbf{p}_\sigma$) y anisotrópica ($\mathbf{p}_c$, con indicador $h_\sigma \in \{0,1\}$):

$$\mathbf{p}_\sigma \leftarrow (1 - c_\sigma)\,\mathbf{p}_\sigma + \sqrt{c_\sigma(2-c_\sigma)\mu_{\text{eff}}}\;\mathbf{C}^{-1/2}\mathbf{y}_w$$

$$\mathbf{p}_c \leftarrow (1 - c_c)\,\mathbf{p}_c + h_\sigma\sqrt{c_c(2-c_c)\mu_{\text{eff}}}\;\mathbf{y}_w$$

4. Actualización de covarianza (**rank-1** + **rank-$\mu$**) con $\mathbf{y}_{(i)} = (\mathbf{u}_{(i)} - \mathbf{m})/\sigma$ y $\delta_h = (1-h_\sigma)c_c(2-c_c)$:

$$\mathbf{C} \leftarrow (1 - c_1 - c_\mu + c_1\delta_h)\,\mathbf{C} + c_1\,\mathbf{p}_c\mathbf{p}_c^\top + c_\mu \sum_{i=1}^\mu w_i\,\mathbf{y}_{(i)}\mathbf{y}_{(i)}^\top$$

5. Control acumulativo del paso global (**CSA**), con $\chi_d \approx \sqrt{d}\,(1 - \frac{1}{4d} + \frac{1}{21d^2})$:

$$\sigma \leftarrow \sigma\,\exp\!\left(\operatorname{clip}\!\left(\frac{c_\sigma}{d_\sigma}\left(\frac{\|\mathbf{p}_\sigma\|_2}{\chi_d} - 1\right),\; -1,\; 1\right)\right)$$

**Parentesco y balance:** salto cualitativo de segundo orden respecto a `CEM`/`SNES`/`PGPE` y completamente distinto a los enjambres. Invariante a rotaciones y transformaciones monótonas de $f$. Su limitación es el costo $O(d^3)$ por la descomposición espectral (`np.linalg.eigh`), por lo que brilla en $d \lesssim 50\text{--}100$.

---

### BIPOP_CMAES — Bi-Population Active CMA-ES

Archivo: [EvoloPy/optimizers/BIPOP_CMAES.py](EvoloPy/optimizers/BIPOP_CMAES.py) · Referencias: Hansen (2009); Jastrebski & Arnold (2006); Hansen (2016)

**En cristiano:** `CMAES` en esteroides. Le agrega dos mejoras que lo convierten en uno de los algoritmos más fiables en benchmarks difíciles:
1. **Actualización activa**: `CMAES` normal solo aprende de la mitad *buena* para estirar la elipse. La versión activa también usa la mitad *mala* con **pesos negativos** para aplastar la elipse en direcciones donde el paisaje empeora.
2. **Reinicios bi-poblacionales**: cuando el algoritmo se estanca, se vuelve numéricamente mal condicionado o $\sigma$ se encoge demasiado, no se rinde: alterna entre reinicios con **población grande** (hasta $8\times$, exploración global) y reinicios con **población chica y $\sigma$ diminuto** (búsqueda local fina), manteniendo equilibrado el presupuesto gastado en cada régimen.

**La matemática detrás:**

- **Pesos positivos y negativos** (Hansen 2016, ec. 45–47):

$$w'_i = \ln\!\left(\frac{\lambda + 1}{2}\right) - \ln i, \qquad i = 1, \dots, \lambda$$

Los $w'_i \ge 0$ se normalizan a $\sum w_i^+ = 1$. Los $w'_i < 0$ se escalan con el mínimo de $(\alpha_\mu^-, \alpha_{\mu_{\text{eff}}}^-, \alpha_{\text{posdef}}^-)$ y cada vector malo recibe el factor protector $\min\!\left(d / \|\mathbf{C}^{-1/2}\mathbf{y}_i\|_2^2,\; 10\right)$ para formar el término negativo rank-$\mu$. Si la matriz activa resultante tiene algún eigenvalor $< -10^{-6}$, revierte con seguridad a la actualización positiva estándar de `CMAES`.

- **Criterios de reinicio**: $\sigma < 10^{-10}$, $\sigma > 5.0$, número de condición $\max(\mathbf{D})/\min(\mathbf{D}) > 10^7$, o estancamiento ($\Delta f \le 10^{-12}$) en una ventana de $\max(10, 10 + \lfloor 30d/\lambda\rfloor)$ generaciones.
- **Alternancia de regímenes**:
  - Si `budget_large <= budget_small`: régimen **grande**, duplica el multiplicador (tope `8× PopSize`) con $\sigma = 0.3$. Acumula lotes internamente para respetar exactamente `PopSize` evaluaciones por iteración.
  - En caso contrario: régimen **chico**, multiplicador `1×` con $\sigma = 0.3 \cdot 10^{-2u}$, $u \sim \mathcal{U}(0, 1)$.

**Parentesco y balance:** extensión directa de `CMAES`. Excelente en funciones rugosas, rotadas, mal condicionadas y multimodales difíciles, pagando el mismo costo matricial $O(d^3)$.

---

### LMMAES — Limited-Memory Matrix Adaptation Evolution Strategy

Archivo: [EvoloPy/optimizers/LMMAES.py](EvoloPy/optimizers/LMMAES.py) · Referencia: Loshchilov, Glasmachers & Beyer (IEEE TEVC 2019)

**En cristiano:** es el **`CMAES` diseñado para alta dimensión**. Como guardar y diagonalizar una matriz $d \times d$ se vuelve impagable cuando $d$ es grande, `LMMAES` no construye ninguna matriz: guarda solamente $m = 4 + \lfloor 3\ln d \rfloor$ vectores de "direcciones exitosas recientes" y deforma cada muestra gaussiana pasándola en cadena por esos $m$ vectores. Así captura las correlaciones dominantes del valle en tiempo $O(md)$ en vez de $O(d^3)$.

**La matemática detrás:**

Hiperparámetros en $[0, 1]^d$: memoria $m = \max(1, 4 + \lfloor 3\ln d \rfloor)$, $\mu = \max(1, \lfloor \lambda/2 \rfloor)$, $\sigma_0 = 0.3 \in [10^{-12}, 10]$, tasas:

$$c_{d,j} = \min\!\left(0.5,\; \frac{1}{1.5^j \max(d, 2)}\right), \qquad c_{c,j} = \frac{\lambda}{4^j d + \lambda}, \qquad c_\sigma = \frac{\mu_{\text{eff}} + 2}{d + \mu_{\text{eff}} + 5}$$

1. Transformación secuencial de bajo rango sobre $\mathbf{z}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$:

$$\mathbf{d}_i^{(0)} = \mathbf{z}_i, \qquad \mathbf{d}_i^{(j+1)} = (1 - c_{d,j})\,\mathbf{d}_i^{(j)} + c_{d,j}\,\big(\mathbf{d}_i^{(j)\top}\mathbf{m}_j\big)\,\mathbf{m}_j, \qquad j = 0, \dots, \min(t_{\text{step}}, m) - 1$$

2. Con $\mathbf{z}_w = \sum_{i=1}^\mu w_i\,\mathbf{z}_{(i)}$, actualiza la ruta isotrópica $\mathbf{p}_\sigma$ y cada vector de memoria $\mathbf{m}_j$ (con cota de norma $10\sqrt{d}$):

$$\mathbf{m}_j \leftarrow (1 - c_{c,j})\,\mathbf{m}_j + \sqrt{\mu_{\text{eff}}\,c_{c,j}(2 - c_{c,j})}\;\mathbf{z}_w$$

3. Control del paso global:

$$\sigma \leftarrow \sigma\,\exp\!\left(\operatorname{clip}\!\left(\frac{c_\sigma}{2}\left(\frac{\|\mathbf{p}_\sigma\|_2^2}{d} - 1\right),\; -1,\; 1\right)\right)$$

**Parentesco y balance:** versión escalable de `CMAES` que evita toda descomposición espectral. Ideal para optimización continua no separable en dimensión media/alta ($d \ge 50$).

---

## 5. Familia D — Modelos Sustitutos y Optimización Bayesiana

A diferencia de las familias anteriores (que reaccionan solo al lote actual o a una gaussiana simple), estos tres algoritmos guardan el historial de evaluaciones y ajustan un **modelo matemático barato** $\hat{f}$ para decidir qué puntos vale la pena evaluar después. Gastan más CPU por iteración, pero necesitan **muchas menos evaluaciones de $f$**, lo cual es decisivo cuando cada evaluación es lenta o costosa.

### TPE — Tree-structured Parzen Estimator

Archivo: [EvoloPy/optimizers/TPE.py](EvoloPy/optimizers/TPE.py) · Referencias: Bergstra et al. (NeurIPS 2011); Watanabe (2023)

**En cristiano:** optimización bayesiana "al revés" (el famoso motor detrás de Hyperopt y Optuna). En vez de modelar cuánto vale $f(\mathbf{x})$ en cada punto, parte los puntos ya evaluados en dos grupos: el **20% bueno** y el **80% malo**. Estima por separado dónde caen los buenos ($\ell$) y dónde los malos ($g$) colocando pequeñas campanas gaussianas 1D sobre cada coordenada observada. Después genera muchos candidatos desde los buenos y evalúa los que tengan la mejor relación "parecido a los buenos / distinto a los malos" ($\ell(\mathbf{u})/g(\mathbf{u})$).

**La matemática detrás:**

Hiperparámetros en $[0, 1]^d$: arranque uniforme `n_startup = max(4, PopSize)`, cuantil $\gamma = 0.2$, historial acotado `max_history = 200` (mejor mitad + mitad más reciente), peso del prior uniforme $\pi_0 = 0.05$, candidatos por iteración $n_{\text{cand}} = \max(24, 4N)$.

1. Divide el historial en $\mathcal{D}_\ell$ (top $n_{\text{good}} = \max(2, \lfloor \gamma n \rfloor)$) y $\mathcal{D}_g$ (el resto).
2. Ancho de banda por coordenada (regla de Silverman):

$$h_d = \operatorname{clip}\!\left(1.06\,\hat{\sigma}_d\,n^{-1/5},\; 10^{-3},\; 0.5\right)$$

3. Estimación de densidad de Parzen factorizada (mezcla de gaussianas 1D + prior uniforme $\pi_0$):

$$\ell(\mathbf{u}) = \prod_{d'=1}^d \left[\pi_0 + \frac{1 - \pi_0}{\lvert\mathcal{D}_\ell\rvert}\sum_{k\in\mathcal{D}_\ell} \mathcal{N}\!\left(u_{d'}\;\middle|\; u_{k,d'},\, h_{\ell,d'}^2\right)\right]$$

(y análogamente $g(\mathbf{u})$ sobre $\mathcal{D}_g$).
4. **Criterio de adquisición**: bajo las hipótesis de Bergstra et al. (2011), maximizar *Expected Improvement* equivale a maximizar la razón $\ell(\mathbf{u})/g(\mathbf{u})$:

$$\operatorname{EI}_{y^*}(\mathbf{u}) \propto \left(\gamma + (1 - \gamma)\,\frac{g(\mathbf{u})}{\ell(\mathbf{u})}\right)^{-1}$$

El algoritmo muestrea $n_{\text{cand}}$ puntos de $\ell(\mathbf{u})$ y evalúa los `PopSize` que maximizan $\log\ell(\mathbf{u}) - \log g(\mathbf{u})$.

**Parentesco y balance:** independiente de los enjambres y estrategias evolutivas; implementado 100% en NumPy sin matrices inversas. Muy eficiente en muestras y clásico en ajuste de hiperparámetros, aunque al factorizar las densidades por coordenada no modela correlaciones fuertes entre variables.

---

### DYCORS — Dynamic Coordinate Search with Cubic RBF Surrogate

Archivo: [EvoloPy/optimizers/DYCORS.py](EvoloPy/optimizers/DYCORS.py) · Referencia: Regis & Shoemaker (2013)

**En cristiano:** construye un "mapa interpolado suave" de la función usando funciones de base radial cúbicas ($r^3$) sobre hasta 200 puntos evaluados. Genera cientos de candidatos perturbando al mejor punto encontrado, pero aplica un truco clave para dimensiones medias y altas: al principio perturba muchas coordenadas a la vez (exploración global) y conforme avanza el presupuesto perturba cada vez menos coordenadas (refinamiento local). Para escoger qué puntos evaluar, mezcla dos criterios en rotación: **valor predicho bajo** y **distancia grande a lo ya evaluado**.

**La matemática detrás:**

Hiperparámetros en $[0, 1]^d$: inicialización con *Latin Hypercube Sampling* (LHS), ventana `max_surrogate = 200`, ciclo de pesos $w_r \in (0.3, 0.5, 0.8, 0.95)$, $\sigma_{\text{step}} \in [0.005, 0.2]$ (inicial $0.2$), tolerancias `succ_tol = 3` ($\times 2$), `fail_tol = max(5, d)` ($\times 0.5$).

1. **Sustituto RBF cúbico con cola lineal** (valores extremos por encima de $\text{med} + 10(\text{med}-\min)$ se acotan a la mediana antes de estandarizar):

$$\hat{s}(\mathbf{u}) = \sum_{k=1}^n \lambda_k\,\|\mathbf{u} - \mathbf{u}_k\|_2^3 + c_0 + \mathbf{c}^\top\mathbf{u}$$

Los coeficientes $(\boldsymbol{\lambda}, c_0, \mathbf{c})$ se resuelven con el sistema regularizado en silla de montar:

$$\begin{bmatrix} \boldsymbol{\Phi} + \eta\mathbf{I}_n & \mathbf{P} \\ \mathbf{P}^\top & \mathbf{0} \end{bmatrix} \begin{bmatrix} \boldsymbol{\lambda} \\ \tilde{\mathbf{c}} \end{bmatrix} = \begin{bmatrix} \tilde{\mathbf{y}} \\ \mathbf{0} \end{bmatrix}, \qquad \Phi_{ij} = \|\mathbf{u}_i - \mathbf{u}_j\|_2^3,\; \mathbf{P} = [\mathbf{1}, \mathbf{U}]$$

(con $\eta \in \{10^{-6}, 10^{-4}, 10^{-2}\}$ y respaldo `lstsq`).

2. **Probabilidad decreciente de perturbar cada coordenada** ($d_{\text{act}}$ dimensiones activas):

$$p_{\text{perturb}}(t) = \max\!\left(\frac{1}{d_{\text{act}}},\; \min\!\left(1,\; \frac{20}{d_{\text{act}}}\left(1 - \frac{\ln(t+1)}{\ln(T+1)}\right)\right)\right)$$

3. **Selección voraz del lote**: para los candidatos se normalizan la predicción $s_R(\mathbf{u}) \in [0, 1]$ (menor es mejor) y la distancia mínima a los puntos ya evaluados o elegidos $s_D(\mathbf{u}) = \frac{d_{\max} - d_{\min}(\mathbf{u})}{d_{\max} - d_{\text{lo}}} \in [0, 1]$ (mayor distancia da $s_D$ menor), eligiendo sucesivamente el mínimo de:

$$M(\mathbf{u}) = w_r\,s_R(\mathbf{u}) + (1 - w_r)\,s_D(\mathbf{u})$$

rotando $w_r$ por $(0.3, 0.5, 0.8, 0.95)$ para alternar exploración y explotación dentro del mismo lote.

**Parentesco y balance:** independiente (superficie de respuesta). Mucho más eficiente por evaluación que `PSO`/`DE` y escala mejor que un GP global en dimensiones medias/altas.

---

### TURBO — Trust Region Bayesian Optimization

Archivo: [EvoloPy/optimizers/TURBO.py](EvoloPy/optimizers/TURBO.py) · Referencia: Eriksson et al. (NeurIPS 2019)

**En cristiano:** la optimización bayesiana clásica usa un Proceso Gaussiano (GP) sobre *todo* el espacio, lo cual se vuelve lento y demasiado liso en cuanto sube la dimensión. `TURBO` resuelve eso encerrando el GP dentro de una **caja de confianza móvil** (*trust region*) centrada en el mejor punto local. Si mejora 3 iteraciones seguidas, duplica el tamaño de la caja; si falla varias veces seguidas, la parte a la mitad; y si la caja se encoge demasiado, reinicia desde cero en otra zona. Para elegir un lote variado usa **Thompson Sampling**: sortea curvas aleatorias posibles del GP posterior y escoge el mínimo de cada una.

**La matemática detrás:**

Hiperparámetros en $[0, 1]^d$: lado de caja $L_{\text{init}} = 0.8$, $L_{\min} = 0.5^7 \approx 0.0078$, $L_{\max} = 1.6$, historial local `max_history = 150`, varianza de ruido $\sigma_n^2 = 10^{-4}$, `succ_tol = 3`, `fail_tol = max(3, ceil(d / PopSize))`.

1. **Caja de confianza**: $[\mathbf{u}^*_{\text{tr}} - L/2,\; \mathbf{u}^*_{\text{tr}} + L/2] \cap [0, 1]^d$.
2. **Proceso Gaussiano local** con kernel isotrópico **Matérn 5/2** y escala de longitud $\ell = \max(10^{-2}, L\sqrt{d/6})$:

$$k(\mathbf{u}, \mathbf{u}') = \left(1 + s + \frac{s^2}{3}\right)e^{-s}, \qquad s = \frac{\sqrt{5}\,\|\mathbf{u} - \mathbf{u}'\|_2}{\ell}$$

Sobre las observaciones estandarizadas $\tilde{\mathbf{y}}$ y candidatos $\mathbf{U}_*$ (LHS con perturbación dispersa $p = \min(1, 20/d)$), calcula la posterior exacta mediante factorización de Cholesky $\mathbf{K}_{XX} + (\sigma_n^2 + \text{jitter})\mathbf{I} = \mathbf{L}_K\mathbf{L}_K^\top$:

$$\boldsymbol{\mu}_{\text{post}} = \mathbf{V}^\top\mathbf{v}_y, \qquad \boldsymbol{\Sigma}_{\text{post}} = \mathbf{K}_{**} - \mathbf{V}^\top\mathbf{V}$$

donde $\mathbf{L}_K\mathbf{v}_y = \tilde{\mathbf{y}}$ y $\mathbf{L}_K\mathbf{V} = \mathbf{K}_{X*}$.

3. **Selección por Thompson Sampling**: factoriza $\boldsymbol{\Sigma}_{\text{post}} = \mathbf{L}_{\text{post}}\mathbf{L}_{\text{post}}^\top$, dibuja $N$ muestras conjuntas $\mathbf{f}^{(j)} = \boldsymbol{\mu}_{\text{post}} + \mathbf{L}_{\text{post}}\mathbf{z}^{(j)}$ y selecciona sin reemplazo $\arg\min \mathbf{f}^{(j)}$ (con respaldo LCB $\mu - 2\sigma$ o uniforme si Cholesky falla).

**Parentesco y balance:** optimización bayesiana local pura en NumPy. Muy fuerte cuando cada evaluación de $f$ es costosa y el paisaje es multimodal en dimensión baja o media; es el más pesado en CPU por iteración debido a las factorizaciones de Cholesky.

---

## 6. Familia E — Física Estadística / SDE y MCMC

Dos métodos cuyos fundamentos provienen de ecuaciones diferenciales estocásticas y mecánica estadística en lugar de biología o evolución.

### CBO — Consensus-Based Optimization

Archivo: [EvoloPy/optimizers/CBO.py](EvoloPy/optimizers/CBO.py) · Referencias: Pinnau et al. (2017); Carrillo, Choi, Totzeck & Tse (2021)

**En cristiano:** a primera vista podría parecer otro enjambre que sigue al líder, pero hay una diferencia matemática profunda: **ninguna partícula persigue abruptamente al mejor punto actual** (que podría ser un mínimo local engañoso). En cambio, todas calculan un **centro de consenso suave** $\mathbf{v}_\alpha$ promediando sus posiciones con pesos exponenciales $e^{-\alpha f}$ (los mejores pesan mucho más). Al principio $\alpha$ es bajo y el consenso mira a toda la población; al final $\alpha$ es alto y el consenso se enfoca en los mejores. Cada partícula siente un jalón (deriva) hacia ese consenso más un ruido cuya fuerza en cada eje depende de qué tan lejos está de $\mathbf{v}_\alpha$ en ese mismo eje (**difusión anisotrópica**).

**La matemática detrás:**

Hiperparámetros en $[0, 1]^d$: $\lambda = 1.0$, $\Delta t = 0.1$; programas lineales a lo largo de $t \in \{0, \dots, T-1\}$: $\alpha: 5.0 \to 50.0$, $\sigma: 1.2 \to 0.5$, $\text{floor}: 10^{-3} \to 10^{-4}$.

1. **Pesos de Laplace estabilizados** (con $\hat{\sigma}_f = \operatorname{std}(f)$):

$$w_i = \frac{\exp\!\left(-\alpha\,\frac{f_i - f_{\min}}{\hat{\sigma}_f}\right)}{\sum_j \exp\!\left(-\alpha\,\frac{f_j - f_{\min}}{\hat{\sigma}_f}\right)}, \qquad \mathbf{v}_\alpha = \sum_{i} w_i\,\mathbf{u}_i$$

(por el principio de Laplace, $\mathbf{v}_\alpha$ concentra su masa en el minimizador global cuando $\alpha \to \infty$ y $N \to \infty$).

2. **Discretización Euler-Maruyama anisotrópica** de la SDE de partículas:

$$\mathbf{u}_i^{(t+1)} = \operatorname{clip}\!\left(\mathbf{u}_i^{(t)} - \lambda\,\Delta t\,(\mathbf{u}_i^{(t)} - \mathbf{v}_\alpha) + \sigma\,\sqrt{\Delta t}\,\max\!\big(\lvert\mathbf{u}_i^{(t)} - \mathbf{v}_\alpha\rvert,\, \text{floor}\big) \odot \boldsymbol{\xi}_i,\; 0,\; 1\right)$$

con $\boldsymbol{\xi}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$.

**Parentesco y balance:** tiene parecido visual con los enjambres, pero su respaldo teórico (SDE + análisis de campo medio + ruido anisotrópico por coordenada) y la ausencia de saltos bruscos hacia el `best` lo distinguen de `PSO`/`GWO`. Costo $O(Nd)$ muy bajo.

---

### PTSA — Parallel Tempering / Replica Exchange Monte Carlo

Archivo: [EvoloPy/optimizers/PTSA.py](EvoloPy/optimizers/PTSA.py) · Referencias: Swendsen & Wang (1986); Earl & Deem (2005)

**En cristiano:** imagina correr **`PopSize` copias de Recocido Simulado (*Simulated Annealing*) en paralelo**, pero cada copia a una temperatura distinta (escalera de fría a caliente). Las copias **calientes** aceptan casi cualquier subida, así que cruzan fácilmente montañas y exploran valles remotos; las **frías** casi solo bajan, así que refinan con cuidado el fondo del valle donde están. Al final de cada iteración se propone **intercambiar posiciones** entre copias vecinas en la escalera: un hallazgo bueno de una copia caliente baja hacia las frías para pulirse, y una copia fría atascada sube a calentarse para escapar.

**La matemática detrás:**

Hiperparámetros en $[0, 1]^d$: `step_base = 0.05` (rango $[10^{-4}, 0.4]$), `temp_ratio_min = 1e-3`, `temp_ratio_max = 2.0`, tasa de aceptación objetivo `target_acc = 0.35`, `adapt_rate = 0.1`.

1. **Escalera geométrica de temperaturas** auto-escalada a partir de la dispersión inicial $s = \operatorname{std}(f)$ (o rango intercuartil si es casi nula):

$$T_{\min} = \max(10^{-12},\, 10^{-3}\,s), \qquad T_{\max} = \max(10\,T_{\min},\, 2.0\,s), \qquad T_m = T_{\min}\!\left(\frac{T_{\max}}{T_{\min}}\right)^{\frac{m}{M-1}}$$

2. **Movimiento Metropolis-Hastings** por cada réplica $m$: propone $\mathbf{u}'_m = \operatorname{clip}(\mathbf{u}_m + \text{step}_m\,\mathbf{z}, 0, 1)$ y acepta con probabilidad:

$$P_{\text{acc}} = \min\!\left(1,\; \exp\!\left(-\frac{f(\mathbf{x}'_m) - f(\mathbf{x}_m)}{T_m}\right)\right)$$

Luego ajusta $\text{step}_m$ estilo Robbins-Monro: multiplica por $(1 + 0.1(1 - 0.35))$ si acepta o por $(1 - 0.1\cdot 0.35)$ si rechaza.

3. **Intercambio de réplicas adyacentes** (alternando pares $(0,1),(2,3),\dots$ en iteraciones pares y $(1,2),(3,4),\dots$ en impares), preservando **balance detallado**:

$$P_{\text{swap}}(i, j) = \min\!\left(1,\; \exp\!\left(\left(\frac{1}{T_i} - \frac{1}{T_j}\right)(f_i - f_j)\right)\right)$$

**Parentesco y balance:** completamente distinto a enjambres, evolutivos y sustitutos. Su fuerte son los paisajes multimodales rugosos con barreras profundas entre valles; su convergencia fina en valles lisos estrechos es más lenta que `CMAES` o `LSHADE`.

---

## 7. Familia F — Optimización Global Determinista

### DIRECT — Dividing Rectangles

Archivo: [EvoloPy/optimizers/DIRECT.py](EvoloPy/optimizers/DIRECT.py) · Referencia: Jones, Perttunen & Stuckman (1993)

**En cristiano:** el **único optimizador 100% determinista** de todo EvoloPy: no usa un solo número aleatorio. Si lo corres 10 veces sobre la misma función, hace exactamente la misma secuencia de evaluaciones. Empieza evaluando el centro de la caja y va **dividiendo el espacio en hiperrectángulos cada vez más pequeños**. En cada ronda decide cuáles rectángulos son "potencialmente óptimos" trazando una frontera (envolvente convexa inferior) entre el **tamaño** de la caja y el **valor** de $f$ en su centro: así siempre divide a la vez cajas *chiquitas con valor excelente* (explotación) y cajas *enormes poco exploradas* (exploración), trisecándolas por sus ejes más largos.

**La matemática detrás:**

Hiperparámetros en $[0, 1]^d$: $\varepsilon = 10^{-4}$, semiancho mínimo `min_hw = 1e-12`.

Cada hiperrectángulo $i$ se representa por su centro $\mathbf{c}_i$, sus semianchos $\mathbf{h}_i$ y su semidiámetro euclidiano $d_i = \|\mathbf{h}_i\|_2$.

1. **Rectángulos potencialmente óptimos**: $j$ se selecciona si existe una constante de Lipschitz hipotética $\tilde{K} > 0$ tal que:

$$f(\mathbf{c}_j) - \tilde{K}\,d_j \le f(\mathbf{c}_i) - \tilde{K}\,d_i \quad \forall i$$

$$f(\mathbf{c}_j) - \tilde{K}\,d_j \le f_{\min} - \varepsilon\,\max(\lvert f_{\min}\rvert,\, 10^{-12})$$

EvoloPy calcula este conjunto exactamente construyendo la **envolvente convexa inferior 2D** sobre los puntos $(d_i, f_i)$ (conservando el mejor por cada diámetro distinto) mediante el algoritmo de cadena monótona, y comprobando las pendientes $k_{\text{lower}} \le k_{\text{upper}}$ y el umbral $\varepsilon$.

2. **Trisección determinista**: para cada caja seleccionada, identifica los ejes con semiancho máximo $h_{\max}$, fija $\delta = \frac{2}{3}h_{\max}$ y evalúa los puntos $\mathbf{c} \pm \delta\,\mathbf{e}_k$. Ordena los ejes de menor a mayor $\min(f_k^+, f_k^-)$ y parte sucesivamente en tercios ($h_k \leftarrow h_k / 3$) de modo que **las direcciones más prometedoras queden en los rectángulos de mayor volumen**.

3. **Presupuesto por iteración**: usa una cola interna (`deque`) para ejecutar exactamente `PopSize` evaluaciones por iteración, manteniendo total compatibilidad con la interfaz de EvoloPy.

**Parentesco y balance:** clase completamente aparte dentro del repositorio (optimización global Lipschitziana determinista sin necesitar conocer la constante de Lipschitz). Excelente en baja/media dimensión cuando necesitas reproducibilidad estricta y cobertura sistemática del espacio; su costo geométrico y la maldición de la dimensionalidad limitan su eficacia cuando $d$ es grande.
