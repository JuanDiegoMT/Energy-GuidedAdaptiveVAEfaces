# Lección: Etapa 0 (datos) y Etapa 1 (VAE base)

## Etapa 0: datos reproducibles

**Intuición.** Un modelo solo aprende de los datos que le damos. Si las etiquetas están mal unidas a las imágenes, el modelo aprende cosas falsas. Por eso cada imagen tiene una fila en un **manifiesto** (`manifest.csv`).

- La fila tiene: id, ruta, partición (train/val/test), id original de CelebA, identidad y atributos.
- Un atributo vale 1 (sí), 0 (no) o vacío (falta). "Falta" **no** es "no".
- CelebA usa −1/+1. Convertimos −1 → 0 y +1 → 1.
- Una misma persona no debe estar en train y en test. Si está, el test es demasiado fácil. Por eso separamos por **identidad**.
- El manifiesto tiene un hash SHA-256. Cada checkpoint guarda ese hash. Así sabemos con qué datos se entrenó.

**Contrato del lote (batch):** `image` float32 `[B, 3, 64, 64]` en `[0, 1]`; `attributes` `[B, K]`; `attr_mask` `[B, K]` (True si la etiqueta existe); `id` lista de textos.

## Etapa 1: del autoencoder al VAE

**Intuición.** Un autoencoder comprime `x` en un código `z` y lo reconstruye. Pero el espacio de `z` puede tener "huecos". Si eliges un `z` al azar, el decodificador puede dar basura. El VAE cambia dos cosas:

1. El codificador no da un punto. Da una **distribución**: una media `μ(x)` y una varianza `exp(logvar(x))` por dimensión.
2. Una penalización (KL) empuja esas distribuciones hacia `N(0, I)`. Así el espacio latente se llena sin huecos, y podemos generar caras nuevas con `z ~ N(0, I)`.

**Formas de los tensores** (D = dimensión latente, 64 en la config base):

```
x [B,3,64,64] → 4 conv con stride 2 → [B,256,4,4] → aplanar → lineal → μ [B,D], logvar [B,D]
z = μ + exp(0.5·logvar) · ε,  ε ~ N(0, I)        (truco de reparametrización)
z [B,D] → lineal → [B,256,4,4] → 4 deconv → sigmoide → x̂ [B,3,64,64] en [0,1]
```

**Truco de reparametrización.** No podemos derivar "sacar un número al azar". Pero sí podemos derivar `μ + σ·ε` si `ε` viene de fuera. El gradiente pasa por `μ` y `σ`.

**Pérdida (por imagen i, luego promedio):**

```
recon_nll_i = Σ_pixeles [ (x − x̂)² / (2σ²) + log σ + ½ log 2π ]      σ = 0.1 fijo
KL_i        = ½ Σ_j ( μ_ij² + exp(logvar_ij) − 1 − logvar_ij )
L           = media_i ( recon_nll_i + β · KL_i )                     β = 1
```

- La reconstrucción es el **error cuadrático** escalado por `1/(2σ²) = 50`, más una constante. Por eso un autoencoder con MSE es "casi" esta parte.
- Sumamos sobre píxeles y sobre dimensiones latentes. Después promediamos sobre imágenes. Si usáramos la *media* sobre píxeles, la KL pesaría 12 288 veces más sin avisar.
- σ y β están conectados: bajar σ a la mitad es como dividir β entre 4.
- La NLL puede ser negativa. Es una densidad continua, no una probabilidad.

**Diagnósticos que guardamos:** reconstrucción, KL, KL por dimensión, **unidades activas** (dimensión j activa si la varianza de `μ_j` sobre los datos de validación > 0.01), normas de gradiente del codificador y del decodificador, y logvar mínimo/máximo.

## Qué comprobamos (ejecutado)

- 23 pruebas pasan (≈19 s en CPU). La KL coincide con `torch.distributions`. Reanudar un entrenamiento da **exactamente** los mismos pesos que no interrumpirlo.
- Prueba corta en datos **sintéticos** (caras de dibujo, no caras reales): 200 pasos, 10 s. El MSE de validación baja de 0.032 a 0.026. Las 16 dimensiones latentes están activas.
- Esto prueba que el programa funciona. **No** prueba que el modelo genere buenas caras.

## Pregunta de repaso

Si cambias `obs_std` de 0.1 a 0.05 y no cambias β, ¿el modelo da más importancia a la reconstrucción o a la KL? ¿Por qué?

<details><summary>Respuesta</summary>

A la reconstrucción. El peso del error es `1/(2σ²)`: pasa de 50 a 200 (4 veces más). La KL no cambia. Es igual que dejar σ = 0.1 y usar β = 0.25. Las reconstrucciones serán más nítidas, pero las muestras de `N(0, I)` pueden ser peores, porque el espacio latente se ajusta menos al prior.
</details>

## Fallos comunes y qué mirar

- **Colapso posterior** (el decodificador ignora `z`): KL por dimensión casi 0 **y** pocas unidades activas **y** reconstrucciones iguales para todas las imágenes. No basta con una sola señal.
- **Pérdida NaN:** mira logvar min/max en `metrics.jsonl`. Si llega a −30 o 20, el clamp está actuando.
- **Muestras borrosas:** es normal con un modelo gaussiano. Primero revisa σ, la capacidad del decodificador y el número de pasos. Después prueba el calentamiento de KL o "free bits" como experimentos separados.
