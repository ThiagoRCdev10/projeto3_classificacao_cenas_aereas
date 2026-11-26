from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dados" / "raw" / "NWPU-RESISC45"
SPLITS_DIR = ROOT / "dados" / "splits"
RESULTS_DIR = ROOT / "resultados"
FIGURES_DIR = RESULTS_DIR / "figuras"
MODELS_DIR = ROOT / "modelos"

CLASSES = [
    "airport", "beach", "circular_farmland", "dense_residential",
    "desert", "forest", "harbor", "mountain", "river", "storage_tank",
]
CLASS_NAMES_PT = [
    "Aeroporto", "Praia", "Áreas agrícolas circulares", "Área residencial densa",
    "Deserto", "Floresta", "Porto", "Montanha", "Rio", "Tanques de armazenamento",
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Ajuste estes valores se a memória da máquina exigir; registre a alteração.
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 1e-3
PATIENCE = 7
