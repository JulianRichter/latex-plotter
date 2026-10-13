import numpy as np
from latex_plotter import Plotter, get_latex_figsize_one_column_style, saveFigure

# ===============================================
# Init plotter
# ===============================================

plotter = Plotter()
colors = plotter.getColorOrder()

# ===============================================
# Plot 2D Data
# ===============================================

# Generate dummy data.
t = np.linspace(-np.pi, +np.pi, 200)
f1 = np.sin(t)
f2 = np.cos(t)
f3 = np.linspace(-0.5, +0.5, 200)

# Create 2D figure with desired properties.
fig, ax = plotter.figure2D(1, 1, title="Figure Title", x_label="Time $t$", y_label="State $f(t)$")
# Plot data in 2D.
plotter.plotData2D(ax[0], t, f1, label="sin(t)")
plotter.plotData2D(ax[0], t, f2, label="cos(t)")
plotter.plotData2D(ax[0], t, f3, label="LIN(t)", color=(0, 1, 0))
# Show legend.
ax[0].legend()

# Export figure to png and pdf into 'figures/file_name' folder.
saveFigure("./figures/example_plot_2d")

# ===============================================
# Plot 3D Data
# ===============================================

# Generate dummy data.
t = np.linspace(-np.pi, +np.pi, 200)
f1 = np.sin(t)
f2 = np.cos(t)
f3 = np.linspace(-0.5, +0.5, 200)

# Create 3D figure with desired properties.
fig, ax = plotter.figure3D(1, 1, title="Figure Title", x_label="x", y_label="y", z_label="z", axis="equal")
# Plot data in 3D.
plotter.plotData3D(ax[0], f1, f2, f3, label="Data")
# Show legend.
ax[0].legend()

# Export figure to png and pdf into 'figures/file_name' folder.
saveFigure("./figures/example_plot_3d")

# ===============================================
# Plot 2D Subplots for LaTeX figure spanning one column in two column IEEE format
# ===============================================

# Generate dummy data.
t = np.linspace(-np.pi, +np.pi, 200)
f1 = np.sin(t)
f2 = np.cos(t)
f3 = np.linspace(-0.5, +0.5, 200)

nb_rows = 2
nb_cols = 2
width, height = get_latex_figsize_one_column_style()
# Create 2D figure with desired properties.
fig, ax = plotter.figure2D(nb_rows, nb_cols, title="Figure Title", x_label="Time $t$", y_label="State $f(t)$", figsize=(width, height))
# Plot data in 2D.
for idx in range(nb_rows * nb_cols):
    plotter.plotData2D(ax[idx], t, f1, label="sin(t)")
    plotter.plotData2D(ax[idx], t, f2, label="cos(t)")
    plotter.plotData2D(ax[idx], t, f3, label="LIN(t)", color=(0, 1, 0))

# Export figure to png and pdf into 'figures/file_name' folder.
saveFigure("./figures/example_subplot_2d")

# ===============================================
# Plot 3D Subplots for LaTeX figure spanning one column in two column IEEE format
# ===============================================

# Generate dummy data.
t = np.linspace(-np.pi, +np.pi, 200)
f1 = np.sin(t)
f2 = np.cos(t)
f3 = np.linspace(-0.5, +0.5, 200)

nb_rows = 1
nb_cols = 2
width, _ = get_latex_figsize_one_column_style()
# Create 3D figure with desired properties.
fig, ax = plotter.figure3D(nb_rows, nb_cols, title="3D Plot", x_label="x", y_label="y", z_label="z", figsize=(width, width / 2))
# Plot data in 3D.
for idx in range(nb_rows * nb_cols):
    plotter.plotData3D(ax[idx], f1, f2, f3)

# Export figure to png and pdf into 'figures/file_name' folder.
saveFigure("./figures/example_subplot_3d")

# ===============================================
# Historygram plot
# ===============================================

# Init figure
fig, ax = plotter.figure2D()

# Plot random histogram data
data_1 = np.random.randn(1000)
data_2 = np.random.randn(1000)
counts, bins, bars = ax[0].hist([data_1, data_2], bins=10)
# Label each bin.
bin_centers = np.array(bins[0:-1] + bins[1:]) / 2
bin_labels = []
for i in range(len(bin_centers)):
    bin_labels.append(f"Bin {i}")
ax[0].set_xticks(bin_centers)
ax[0].set_xticklabels(bin_labels, rotation=45)
# Add legend manually.
ax[0].legend(["Method1", "Method2"])

# Export figure to png and pdf into 'figures/file_name' folder.
saveFigure("./figures/example_histogram")
