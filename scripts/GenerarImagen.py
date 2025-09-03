import os
import matplotlib.pyplot as plt
import numpy as np

# Ruta al archivo .npy
file_path = "2025-08-01_a_2025-08-31.npy"
npy_path = os.path.join(r"C:\Users\Juan Camilo\CONESTUDIOS\Interventoria Catastro Cartografia - Imagenes GOES\Resultados", file_path)
fig_path = os.path.join(os.path.dirname(npy_path), file_path.replace('.npy', '.png'))
# Leer el archivo .npy
data = np.load(npy_path)

masked_data = np.ma.masked_where((data == 0) | np.isnan(data), data)

plt.imshow(masked_data, cmap='Greens', interpolation='nearest')
plt.colorbar(label='Valor')
plt.title('Análisis meteorológico - Agosto 2025')
plt.axis('off')
plt.savefig(fig_path, dpi=1200, bbox_inches='tight', pad_inches=0.1)
plt.close()