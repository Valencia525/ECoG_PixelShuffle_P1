# Manual Rápido: GitHub + Google Drive + Colab A100 (desde VS Code)

**Cuenta Google Drive:** Tu cuenta de Google Drive / Colab Pro  
**GPU objetivo:** NVIDIA A100 (Google Colab Pro)

---

## Paso 1: Subir el código a GitHub (desde tu PC)
En la terminal de VS Code dentro de `ECoG_PixelShuffle_P1/`:
```bash
cd c:\Users\USER\Desktop\U-NET-1D-ECOG\ECoG_PixelShuffle_P1
git init
git add .
git commit -m "Inicial: P1 + A5-PixelShuffle"
git branch -M main
git remote add origin https://github.com/<TU_USUARIO>/<TU_REPO>.git
git push -u origin main
```
*(El `.gitignore` ya excluye `.mat`, `.npz`, `.pt` y `resultados_pc/`).*

---

## Paso 2: Subir los `.mat` una sola vez a Google Drive
En **Mi unidad** de tu Google Drive, crea esta única carpeta con tus datos crudos:
```text
Mi unidad/
└── ECoG_PixelShuffle_P1/
    └── 00_raw_data/
        ├── BCICIV_4_mat/
        │   ├── sub1_comp.mat
        │   ├── sub2_comp.mat
        │   └── sub3_comp.mat
        └── true_labels/
            ├── sub1_testlabels.mat
            ├── sub2_testlabels.mat
            └── sub3_testlabels.mat
```

---

## Paso 3: Conectar VS Code a Colab A100
1. Abre `notebooks/01_Preprocesamiento_P1_Drive.ipynb` en VS Code.
2. Arriba a la derecha clic en **`Select Kernel`** $\to$ **`Select Another Kernel...`** $\to$ **`Colab`** $\to$ **`New Colab Server`** $\to$ **GPU** $\to$ **A100**.
3. Inicia sesión con tu cuenta de Google Colab Pro.

---

## Paso 4: Clonar o actualizar tu código en Colab
En la **primera celda** de Colab (o antes de correr los notebooks), clona tu repo directamente en Drive (solo la primera vez):
```python
!git clone https://github.com/<TU_USUARIO>/<TU_REPO>.git /content/drive/MyDrive/ECoG_PixelShuffle_P1
```
*(Si ya existe la carpeta `00_raw_data/` en Drive, clona en `/content/repo` y copia/enlaza, o clona primero y luego sube `00_raw_data/` dentro).*

Cada vez que hagas cambios en VS Code (`git push`), para actualizar en Colab solo ejecutas:
```python
!git -C /content/drive/MyDrive/ECoG_PixelShuffle_P1 pull
```

---

## Paso 5: Orden de ejecución de los Notebooks
1. `01_Preprocesamiento_P1_Drive.ipynb` $\to$ genera `01_preprocessed_P1/` con caché SHA-256.
2. `02_Entrenamiento_2Fases_A100.ipynb` $\to$ corre CV `B1–B5`, fija medianas, entrena `B1–B5` y evalúa Test oficial (`3042, 4042, 5042`).
3. `03_Reportes_y_Graficas_300DPI.ipynb` $\to$ genera CSVs en `04_metricas_csv/` y gráficas 300 DPI en `05_graficas_300dpi/`.
