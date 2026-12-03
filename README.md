<div align="center">

# Modelado y Simulación — Laboratorio Numérico

**Colección de métodos numéricos implementados en Python y aplicaciones interactivas en HTML + JavaScript**

</div>

---

## Descripción

Este repositorio reúne implementaciones prácticas de métodos numéricos para cálculo de raíces, interpolación, integración numérica y probabilística, ecuaciones diferenciales ordinarias y sistemas de ecuaciones lineales.

Cada método cuenta con dos versiones complementarias:
- **Scripts en Python:** cálculo paso a paso por consola, análisis de error y graficación con `matplotlib` (y cálculo simbólico con `sympy` en integración e interpolación).
- **Aplicaciones web autónomas (`*_web.html`):** interfaces interactivas sin dependencias externas para editar funciones, visualizar tablas de convergencia y explorar gráficos en el navegador, accesibles desde `index.html` o desde el espacio unificado `laboratorio_virtual.html`.

---

## Métodos incluidos

### 1. Búsqueda de raíces
| Método | Python | Web interactiva | Descripción |
| :--- | :--- | :--- | :--- |
| **Bisección** | `biseccion.py` | `biseccion_web.html` | Búsqueda en intervalo con cambio de signo, tabla de iteraciones y error. |
| **Punto Fijo** | `punto_fijo.py` | `punto_fijo_web.html` | Iteración $x_{n+1} = g(x_n)$ con diagrama de trayectoria (*cobweb*) y convergencia. |
| **Aceleración de Aitken** | `aceleracion_aitken.py` | `aceleracion_aitken_web.html` | Aceleración $\Delta^2$ de Aitken sobre punto fijo con comparación de secuencia y error. |
| **Newton-Raphson** | `newton_raphson.py` | `newton_raphson_web.html` | Aproximación por tangentes, derivada numérica y evolución del error. |

### 2. Interpolación e integración
| Método | Python | Web interactiva | Descripción |
| :--- | :--- | :--- | :--- |
| **Interpolación de Lagrange** | `interpolacion.py` | `interpolacion_web.html` | Construcción del polinomio interpolante, evaluación y análisis de convergencia. |
| **Integración Numérica** | `metodos_integral.py` | `metodos_integral_web.html` | Reglas del Rectángulo, Trapecio y Simpson; cálculo simbólico de cotas $M_2$ y $M_4$ en Python. |
| **Monte Carlo** | `monte_carlo.py` | `monte_carlo_web.html` | Estimación probabilística de integrales con intervalos de confianza y curva de convergencia. |

### 3. Ecuaciones diferenciales y álgebra lineal
| Método | Python | Web interactiva | Descripción |
| :--- | :--- | :--- | :--- |
| **Ecuaciones Diferenciales (EDO)** | `ecuaciones diferenciales.py` | `ecuaciones_diferenciales_web.html` | Resolución y comparación entre el método de **Euler** y **Runge-Kutta de orden 4 (RK4)**. |
| **Sistemas Lineales** | `sistemas_lineales.py` | `sistemas_lineales_web.html` | Eliminación gaussiana con pivoteo parcial, Gauss-Seidel y representación gráfica en 2D. |

---

## Estructura del repositorio

```text
modelado_simulacion/
├── index.html                        # Panel central de acceso a todas las herramientas web
├── laboratorio_virtual.html          # Laboratorio unificado con todos los métodos embebidos
├── biseccion.py                      # Script Python — Bisección
├── biseccion_web.html                # App Web — Bisección
├── punto_fijo.py                     # Script Python — Punto Fijo
├── punto_fijo_web.html               # App Web — Punto Fijo
├── aceleracion_aitken.py             # Script Python — Aceleración de Aitken
├── aceleracion_aitken_web.html       # App Web — Aceleración de Aitken
├── newton_raphson.py                 # Script Python — Newton-Raphson
├── newton_raphson_web.html           # App Web — Newton-Raphson
├── interpolacion.py                  # Script Python — Interpolación de Lagrange
├── interpolacion_web.html            # App Web — Interpolación de Lagrange
├── metodos_integral.py               # Script Python — Rectángulo, Trapecio y Simpson
├── metodos_integral_web.html         # App Web — Métodos de integración
├── monte_carlo.py                    # Script Python — Simulación Monte Carlo
├── monte_carlo_web.html              # App Web — Monte Carlo 1D
├── ecuaciones diferenciales.py       # Script Python — Euler y RK4
├── ecuaciones_diferenciales_web.html # App Web — EDO (Euler vs RK4)
├── sistemas_lineales.py              # Script Python — Eliminación Gaussiana
└── sistemas_lineales_web.html        # App Web — Sistemas Lineales
```

---

## Cómo utilizarlo

### Versión web (sin instalación)
1. Cloná el repositorio o descargá los archivos.
2. Abrí **`index.html`** (panel general) o **`laboratorio_virtual.html`** (entorno unificado) directamente en cualquier navegador moderno.

### Scripts en Python

```bash
# 1. Clonar el repositorio
git clone https://github.com/tu-usuario/modelado_simulacion.git
cd modelado_simulacion

# 2. Instalar dependencias científicas
pip install numpy matplotlib sympy

# 3. Ejecutar el método deseado
python biseccion.py
python "ecuaciones diferenciales.py"
```
