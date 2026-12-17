# Lección: Etapas 2 a 6

## Etapa 2: β-VAE

**Intuición.** El VAE tiene dos fuerzas: reconstruir bien y mantener `z` cerca de `N(0, I)`. β cambia el peso de la segunda.
β > 1 empuja más hacia el prior. El código usa menos información. A veces cada dimensión captura un factor más simple.

```
L = media_i ( recon_nll_i + β · KL_i )
```

- β solo multiplica la KL. El test `test_beta_weights_only_kl` lo comprueba.
- La escala importa. Con σ = 0,1 la reconstrucción pesa 50 por unidad de error cuadrático. Entonces β = 4 es un cambio pequeño.
- Un **recorrido latente** (traversal) fija `z` y cambia una sola dimensión de −3 a +3. Muestra qué hace el decodificador en ese eje.
- Un recorrido bonito **no prueba** desenredo. Los atributos de CelebA están correlacionados (ver arXiv 1811.12359).

**Pregunta.** Si duplicas σ (0,1 → 0,2), ¿qué β da casi el mismo equilibrio que β = 4 con σ = 0,1?
*Respuesta:* la reconstrucción pesa 1/(2σ²): 50 con σ = 0,1 y 12,5 con σ = 0,2. La razón KL/recon con β = 4 y σ = 0,1 es 4/50. Con σ = 0,2 se logra con β = 1 (1/12,5 = 4/50).

## Etapa 3: VAE condicional (CVAE)

**Intuición.** Le damos al modelo las etiquetas `y` (Smiling, Eyeglasses, Young). El codificador ya sabe `y`, así que `z` puede guardar "lo demás" (pose, luz, fondo). Al generar, elegimos `y`.

```
q(z | x, y):  x [B,3,64,64] + y como K canales constantes → [B,3+K,64,64] → codificador
p(x | z, y):  concat(z, y) [B, D+K] → decodificador
prior:        p(z) = N(0, I)  (no depende de y)
```

- Las etiquetas son **multi-etiqueta** (0/1 cada una), no clases exclusivas.
- Barrido de condición: mismo `z`, cambias un atributo de 0 a 1. Así se mide el control.
- Que `y` llegue al modelo (test de cableado) **no prueba** control real. Eso lo mide el clasificador independiente (Etapa 6).

**Pregunta.** ¿Por qué no basta con revisar que la imagen cambia cuando cambia `y`?
*Respuesta:* la imagen puede cambiar en algo que no es el atributo (luz, identidad). Hay que medir el atributo con un clasificador independiente y también los cambios no deseados.

## Etapa 4: EBM latente y Langevin

**Intuición.** Las muestras del prior son peores que las reconstrucciones. Motivo: los códigos reales `z ~ q(z|x)` no llenan todo `N(0, I)`. Hay zonas de `N(0, I)` que el decodificador nunca vio.
Un **modelo de energía** corrige el prior: da energía baja donde hay códigos reales y alta donde no.

```
p_ψ(z | y) = N(z; 0, I) · exp(−E_ψ(z, y)) / Z(y)
U(z, y)    = ½‖z‖² + E_ψ(z, y)            (potencial total)
z ← z − h · ∇_z U(z, y) + √(2h) · ε       (Langevin sin ajuste, T = 1)
L_E        = media E(z_pos, y) − media E(z_neg, y)   (+ regularización reg·(E_pos² + E_neg²))
```

- El CVAE queda **congelado**. Solo aprende `E`.
- Positivos: `z ~ q(z|x,y)` de imágenes de train. Negativos: cadenas cortas de Langevin desde `N(0, I)` con la **misma** `y`.
- No se deriva a través de la cadena (`z_neg.detach()`).
- Con `h` y pasos finitos, Langevin tiene sesgo. No da muestras exactas. El test con un potencial gaussiano usa la varianza exacta del ULA: `σ² / (1 − h/(2σ²))`.
- Error común: olvidar el término `½‖z‖²`. Entonces la cadena no muestrea el prior corregido.

**Pregunta.** ¿Por qué la cadena usa `U` y no solo `E`?
*Respuesta:* `E` es solo la corrección. La densidad completa es `N(0,I)·exp(−E)`. Su `−log` es `½‖z‖² + E`. Sin el término base, la cadena se va a regiones de `z` sin sentido.

## Etapa 5A: routing (mezcla de decodificadores)

```
h = concat(z, y);  g = softmax(W h + b)  [B, E];  x̂ = Σ_e g_e · experto_e(h)
```

- La compuerta usa solo `z` y `y`: lo que existe al generar.
- Con un experto, `g = 1` y es igual al decodificador normal (test).
- Todos los expertos corren siempre. El routing suave **no ahorra cómputo**.
- Control justo: un decodificador sin routing con casi los mismos parámetros (`cvae_wide`).

## Etapa 5B: dependencias y supuestos causales

- Primero medimos dependencias observadas: P(Young=1 | Eyeglasses=1) = 0,34, mucho menor que P(Young=1) ≈ 0,78.
- Un grafo causal es un **supuesto**. Aquí: Young → Eyeglasses, Young → Smiling.
- `do(Eyeglasses=1)` fija Eyeglasses y no cambia a sus causas. Con el grafo supuesto, P(Young=1 | do(Eyeglasses=1)) = 0,78.
- Condicionar ≠ intervenir. El código `do()` se prueba con un SCM sintético con confusor conocido.
- Con etiquetas de caras correlacionadas **no** se identifican efectos causales reales. Es una demostración bajo supuestos.

## Etapa 5C: incertidumbre (MC dropout)

- Dropout activo al predecir, varias pasadas. Con `z` y `y` fijos, la variación aproxima la incertidumbre **del modelo** (epistémica).
- Variar `z` mide **diversidad** generativa. No es lo mismo.
- σ = 0,1 es ruido de observación fijo. Tampoco es lo mismo.
- La varianza de píxel **no** es un intervalo de confianza calibrado.

## Etapa 6: evaluación

- Protocolo congelado en `docs/evaluation_protocol.md` antes de usar test.
- FID con InceptionV3 (pytorch-fid), 64→299 bilineal. Con 2.000 muestras el FID tiene sesgo hacia arriba. Solo se comparan números del mismo protocolo.
- Clasificador de atributos independiente: entrenado solo con train, elegido con val. Nunca guía la generación.
- Una sola semilla de entrenamiento por modelo (límite de CPU). Diferencias pequeñas pueden ser ruido.
