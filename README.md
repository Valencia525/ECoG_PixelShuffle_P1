# ECoG_PixelShuffle_P1 (`P1` sin CMR + `A5-PixelShuffle`)

**Autor:** Joel Valencia San Roman (GitHub: [@Valencia525](https://github.com/Valencia525))  
**Licencia:** [MIT](LICENSE)

Proyecto experimental modular e independiente para la decodificación continua de trayectorias de dedos a partir de señales electrocorticográficas (**BCI Competition IV — Dataset 4**), diseñado sobre la metodología de validación sin fuga de datos del Trabajo Terminal (*Rodas & Valencia*) e incorporando **Preprocesamiento `P1` (sin CMR)**, arquitectura **`A5-PixelShuffle`** y entrenamiento **`AdamW` en 2 fases** optimizado para **NVIDIA A100**.

---

## 1. Metodología y Aportaciones

### 1.1. Preprocesamiento `P1` (sin Referencia Común a la Mediana)
* **Limpieza de electrodos dañados (base 0):** exclusión fija de `S1-c54` ($61/62$), `S2-c20/c37` ($46/48$) y `S3-c49` ($63/64$).
* **Recorte robusto MAD:** $\text{mediana} \pm 25 \cdot (1.4826 \cdot \text{MAD})$ ajustado **únicamente** en los bloques de entrenamiento de cada *fold*.
* **Sin CMR espacial (`P1`):** se omite la resta de la mediana espacial común para preservar la estructura espacial original.
* **Filtrado espectral y CWT:** FIR fase cero pasabanda ($40\text{--}200\text{ Hz}$, 331 taps), FIR Notch ($60, 120, 180\text{ Hz}$, 1651 taps), CWT con **40 wavelets de Morlet** ($n_{\text{cycles}} = 7.0$), antialias FIR y decimación a $100\text{ Hz}$ con descarte de bordes ($\pm 125$ columnas).
* **Guante y retardo motor:** interpolación *Cubic Spline* por bloque de $25\text{ Hz} \to 100\text{ Hz}$ con compensación de retardo motor $\tau = 20\text{ ms}$ ($2$ columnas).
* **Validación Cruzada Temporal Estricta (`B1–B5`) y Purga:**
  * División de los $400\text{ s}$ de desarrollo en 5 bloques cronológicos contiguos de $80\text{ s}$ (`B1–B5`).
  * Purga temporal estricta de **$256$ muestras ($2.56\text{ s}$)** en todas las fronteras entre entrenamiento y validación.
  * Ajuste (`fit`) de `RobustScaler` (ECoG) y `MinMaxScaler` (guante) **exclusivamente** sobre las columnas de entrenamiento posteriores a la purga.
  * Caché reproducible en `.npz` con verificación **SHA-256**.

### 1.2. Arquitectura `A5-PixelShuffle`
* **5 niveles de resolución** ($256 \to 128 \to 64 \to 32 \to 16 \to 8$) con canales topados en profundidad: **`f → 2f → 4f → 8f → 8f`** (simétrico en *Decoder*).
* **Kernels escalonados y dilataciones en serrucho:**
  * *Encoder:* kernels `[5, 5, 7, 7, 7]`, dilataciones `[1, 2, 3, 1, 2]`.
  * *Decoder:* kernels `[7, 7, 7, 5, 5]`.
* **Bloques:** `Conv1d(bias=False) → ChannelLayerNorm → GELU → Dropout(0.1)` con *skip connections* concatenadas **antes** de la convolución de fusión.
* **Sub-Pixel Convolution 1D (`PixelShuffle1DDepthwise`):** proyección `Conv1d` *depthwise* (`groups=C`, $C \to 2C$, $k=3$) seguida de intercalado temporal ($T \to 2T$) para reconstrucción aprendible sin artefactos *checkerboard*.

### 1.3. Entrenamiento `AdamW` en 2 Fases, Pérdida y Métricas
* **Función de pérdida híbrida:** $0.5 \cdot \text{MSE} + 0.5 \cdot (1 - \cos(y, \hat{y}))$ (`dim=-1`, $\varepsilon = 10^{-8}$).
* **Hiperparámetros base por sujeto (fijados de TPE):**
  * **S1:** `f = 64`, `LR = 1.38e-4`, `L2 = 2.60e-7`
  * **S2:** `f = 96`, `LR = 5.16e-5`, `L2 = 9.43e-7`
  * **S3:** `f = 64`, `LR = 5.10e-5`, `L2 = 2.39e-6`
* **Fase 1:** `AdamW` con `LR` base (`min=15`, `patience=10`, `max=50`), restaurando el mejor *checkpoint*.
* **Fase 2:** ajuste fino con `LR / 10` y `patience=6`, con auditoría época por época (`val_MSE` y `val_CCC`).
* **Evaluación continua:** reconstrucción por *Overlap-Add*, transformación inversa de `MinMaxScaler`, Pearson con protección $\varepsilon$ (promedio macro de 5 dedos y promedio BCI IV-4 de 4 dedos sin anular), CCC de Lin y MSE.
* **Línea base bibliográfica (`P0 + A5` de Tesis):** Pearson macro `0.6669`, CCC `0.5759`, MSE `0.6257`.

---

## 2. Estructura del Proyecto

```text
ECoG_PixelShuffle_P1/
├── configs/experiment.yaml         # Fuente única de configuración
├── src/
│   ├── config.py                   # Rutas PC / Drive y semillas
│   ├── data_loader.py              # Carga BCI IV-4 e interpolación CubicSpline
│   ├── preprocessing_p1.py         # P1 (sin CMR), MAD, FIR/Morlet, purga 256, SHA-256
│   ├── models_pixelshuffle.py      # A5-PixelShuffle + PixelShuffle1DDepthwise
│   ├── losses_metrics.py           # mse_cosine_loss, Overlap-Add, Pearson, CCC, MSE
│   ├── training_2phase.py          # AdamW 2 fases, TF32/BF16 A100, auditoría
│   ├── evaluation_pipeline.py      # CV B1-B5, B1-B5 completo, Test oficial (3042/4042/5042)
│   └── reporting.py                # CSVs y gráficas 300 DPI en resultados_pc/ y Drive
├── tests/test_suite_v01_v14.py     # 14 pruebas automatizadas (V01–V14)
├── notebooks/                      # Notebooks listos para Colab Pro (A100)
├── resultados_pc/                  # Salidas locales (CSVs y figuras 300 DPI)
├── LICENSE                         # Licencia MIT
└── GUIA_COLAB_GITHUB.md            # Guía rápida GitHub + Drive + Colab A100
```

---

## 3. Ejecución Rápida

### Pruebas automatizadas en local (`V01`–`V14`)
```bash
pip install -r requirements.txt
python -m pytest -v
```

### En Google Colab Pro (GPU A100)
```python
!git clone https://github.com/Valencia525/ECoG_PixelShuffle_P1.git /content/ECoG_PixelShuffle_P1
```
Ejecuta en orden: `01_Preprocesamiento_P1_Drive.ipynb` $\to$ `02_Entrenamiento_2Fases_A100.ipynb` $\to$ `03_Reportes_y_Graficas_300DPI.ipynb`.

---

## 4. Citas y Referencias

Si utilizas este código o metodología en tu investigación, por favor cita:

```bibtex
@software{valencia2026ecog_pixelshuffle_p1,
  author       = {Valencia San Roman, Joel},
  title        = {{ECoG\_PixelShuffle\_P1}: 1D U-Net with Depthwise PixelShuffle and No-CMR Spectral Preprocessing for ECoG Finger Trajectory Decoding},
  year         = {2026},
  url          = {https://github.com/Valencia525/ECoG_PixelShuffle_P1},
  license      = {MIT}
}
```

### Referencias metodológicas
1. **Tangermann, M. et al. (2012).** Review of the BCI Competition IV. *Frontiers in Neuroscience*, 6:55. https://doi.org/10.3389/fnins.2012.00055
2. **Schalk, G. et al. (2007).** Decoding two-dimensional movement trajectories using electrocorticographic signals in humans. *Journal of Neural Engineering*, 4(3):264.
3. **Liu, Y. et al. (2015).** The effects of spatial filtering and artifacts on electrocorticographic signals. *Journal of Neural Engineering*, 12(5):056008.
4. **Shi, W. et al. (2016).** Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network (PixelShuffle). *CVPR 2016*.
5. **Loshchilov, I. & Hutter, F. (2019).** Decoupled Weight Decay Regularization (AdamW). *ICLR 2019*.
6. **Lin, L. I.-K. (1989).** A concordance correlation coefficient to evaluate reproducibility. *Biometrics*, 45(1):255–268.
