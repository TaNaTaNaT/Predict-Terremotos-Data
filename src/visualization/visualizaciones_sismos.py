import pandas as pd
import matplotlib.pyplot as plt
import glob

# ---------------------------
# 1) Histograma de magnitud
# ---------------------------
files_mag = glob.glob("eda/magnitude/part-*.csv")
df_mag = pd.concat((pd.read_csv(f) for f in files_mag), ignore_index=True)

plt.figure()
plt.hist(df_mag["Magnitude"], bins=20)
plt.xlabel("Magnitud")
plt.ylabel("Frecuencia")
plt.title("Distribución de magnitud de sismos")
plt.grid(True)
plt.tight_layout()
plt.savefig("hist_magnitude.png", dpi=200)

# ---------------------------
# 2) Histograma de profundidad
# ---------------------------
files_depth = glob.glob("eda/depth/part-*.csv")
df_depth = pd.concat((pd.read_csv(f) for f in files_depth), ignore_index=True)

plt.figure()
plt.hist(df_depth["Depth"], bins=20)
plt.xlabel("Profundidad (km)")
plt.ylabel("Frecuencia")
plt.title("Distribución de profundidad de sismos")
plt.grid(True)
plt.tight_layout()
plt.savefig("hist_depth.png", dpi=200)

# -----------------------------------------
# 3) Barras: sismos fuertes vs no fuertes
# -----------------------------------------
files_label = glob.glob("eda/is_fuerte_count/part-*.csv")
df_label = pd.concat((pd.read_csv(f) for f in files_label), ignore_index=True)

df_label["categoria"] = df_label["is_fuerte"].map({
    0: "No fuerte (<6.0)",
    1: "Fuerte (>=6.0)"
})

plt.figure()
plt.bar(df_label["categoria"], df_label["count"])
plt.xlabel("Tipo de sismo")
plt.ylabel("Cantidad de eventos")
plt.title("Cantidad de sismos fuertes vs no fuertes")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("barras_is_fuerte.png", dpi=200)

print("✅ Gráficos guardados correctamente como PNG.")
