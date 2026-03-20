"""
CiberShield — Proyecto de Minería de Datos con IA
Pregunta: ¿Qué factores del comportamiento de los empleados predicen
          la probabilidad de caer en un ataque de phishing?
Técnica: Clasificación (Random Forest) + Clustering (K-Means)
Autor: Valeria Guarin Grass | EAN Universidad 2025
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# ── Paleta CiberShield ────────────────────────────────────────────────────────
TEAL    = "#007A6B"
MAGENTA = "#C0166C"
DARK    = "#1A1A2E"
LIGHT   = "#E8F8F6"
COLORS  = [TEAL, MAGENTA, "#F59E0B", "#6D28D9", "#EF4444"]
WHITE   = "#FFFFFF"

np.random.seed(42)
N = 500

# ── 1. GENERAR DATASET ────────────────────────────────────────────────────────
print("=" * 60)
print("  CIBERSHIELD — ANÁLISIS DE RIESGO DE PHISHING")
print("  Minería de Datos con IA | EAN Universidad 2025")
print("=" * 60)
print("\n[1/6] Generando dataset de empleados...\n")

departamentos = ['Finanzas', 'RRHH', 'TI', 'Ventas', 'Operaciones', 'Marketing', 'Legal']
niveles       = ['Junior', 'Semi-Senior', 'Senior', 'Directivo']
ciudades      = ['Bogotá', 'Medellín', 'Cali', 'Barranquilla', 'Bucaramanga']

dep_probs = {
    'Finanzas': 0.68, 'RRHH': 0.72, 'TI': 0.25, 'Ventas': 0.65,
    'Operaciones': 0.58, 'Marketing': 0.60, 'Legal': 0.55
}
nivel_efecto = {'Junior': 0.18, 'Semi-Senior': 0.08, 'Senior': -0.05, 'Directivo': -0.10}

dep_col    = np.random.choice(departamentos, N, p=[0.18,0.14,0.12,0.20,0.15,0.12,0.09])
nivel_col  = np.random.choice(niveles, N, p=[0.30,0.35,0.25,0.10])
ciudad_col = np.random.choice(ciudades, N, p=[0.40,0.25,0.15,0.12,0.08])
antiguedad = np.random.randint(1, 121, N)           # meses
capacitaciones = np.random.randint(0, 8, N)
horas_semana   = np.random.randint(20, 55, N)
simulacros     = np.random.randint(0, 5, N)
score_previo   = np.clip(np.random.normal(55, 20, N), 0, 100).astype(int)
dispositivo    = np.random.choice(['Corporativo', 'Personal', 'Mixto'], N, p=[0.55,0.20,0.25])
vpn_uso        = np.random.choice(['Siempre', 'A veces', 'Nunca'], N, p=[0.35,0.40,0.25])

# Calcular probabilidad de caer en phishing
prob_phishing = np.array([dep_probs[d] for d in dep_col])
prob_phishing += np.array([nivel_efecto[n] for n in nivel_col])
prob_phishing -= capacitaciones * 0.04
prob_phishing -= simulacros * 0.06
prob_phishing -= score_previo * 0.002
prob_phishing += (horas_semana > 45) * 0.08
prob_phishing += (antiguedad < 6) * 0.12
prob_phishing += (dispositivo == 'Personal') * 0.10
prob_phishing += (vpn_uso == 'Nunca') * 0.07
prob_phishing += np.random.normal(0, 0.05, N)
prob_phishing = np.clip(prob_phishing, 0.05, 0.95)

cayo_phishing = (np.random.rand(N) < prob_phishing).astype(int)

df = pd.DataFrame({
    'empleado_id':      [f'EMP{str(i+1).zfill(4)}' for i in range(N)],
    'departamento':     dep_col,
    'nivel':            nivel_col,
    'ciudad':           ciudad_col,
    'antiguedad_meses': antiguedad,
    'capacitaciones':   capacitaciones,
    'horas_semana':     horas_semana,
    'simulacros':       simulacros,
    'score_previo':     score_previo,
    'dispositivo':      dispositivo,
    'vpn_uso':          vpn_uso,
    'cayo_phishing':    cayo_phishing
})

# Introducir imperfecciones realistas (5% missings en score_previo)
mask = np.random.rand(N) < 0.05
df.loc[mask, 'score_previo'] = np.nan

print(f"  ✓ Dataset generado: {N} empleados, {df.shape[1]} variables")
print(f"  ✓ Tasa de phishing: {cayo_phishing.mean()*100:.1f}% cayeron en el simulacro\n")

# ── 2. LIMPIEZA DE DATOS ──────────────────────────────────────────────────────
print("[2/6] Limpiando datos...\n")

print(f"  Valores faltantes antes de limpieza:")
print(df.isnull().sum()[df.isnull().sum()>0].to_string())

# Imputar con mediana
df['score_previo'].fillna(df['score_previo'].median(), inplace=True)

# Verificar duplicados
dups = df.duplicated().sum()
print(f"\n  Duplicados encontrados: {dups}")
print(f"  Valores faltantes después: {df.isnull().sum().sum()}")
print(f"  ✓ Dataset limpio guardado\n")

df.to_csv('/home/claude/cibershield_dataset_limpio.csv', index=False)

# ── 3. ANÁLISIS EXPLORATORIO ──────────────────────────────────────────────────
print("[3/6] Análisis exploratorio...\n")
print(df.describe().round(2).to_string())

# ── 4. VISUALIZACIONES ────────────────────────────────────────────────────────
print("\n[4/6] Generando visualizaciones...\n")

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'axes.spines.top': False,
    'axes.spines.right': False, 'figure.facecolor': 'white',
    'axes.facecolor': '#FAFAF7'
})

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('CiberShield — Análisis de Riesgo de Phishing\nEAN Universidad 2025 | Valeria Guarin Grass',
             fontsize=14, fontweight='bold', color=DARK, y=1.01)

# Plot 1: Tasa de phishing por departamento
ax1 = axes[0, 0]
dep_rate = df.groupby('departamento')['cayo_phishing'].mean().sort_values(ascending=True) * 100
bars = ax1.barh(dep_rate.index, dep_rate.values, color=[MAGENTA if v > 60 else TEAL for v in dep_rate.values])
ax1.set_xlabel('% Empleados que cayeron en phishing', fontsize=10)
ax1.set_title('Tasa de Phishing por Departamento', fontweight='bold', color=DARK)
ax1.axvline(60, color=MAGENTA, linestyle='--', alpha=0.5, label='Umbral 60%')
for bar, val in zip(bars, dep_rate.values):
    ax1.text(val + 0.5, bar.get_y() + bar.get_height()/2, f'{val:.1f}%',
             va='center', fontsize=9, color=DARK)
ax1.legend(fontsize=8)

# Plot 2: Capacitaciones vs tasa de phishing
ax2 = axes[0, 1]
cap_rate = df.groupby('capacitaciones')['cayo_phishing'].mean() * 100
ax2.plot(cap_rate.index, cap_rate.values, 'o-', color=TEAL, linewidth=2.5,
         markersize=8, markerfacecolor=MAGENTA, markeredgecolor=WHITE, markeredgewidth=1.5)
ax2.fill_between(cap_rate.index, cap_rate.values, alpha=0.15, color=TEAL)
ax2.set_xlabel('Número de capacitaciones recibidas', fontsize=10)
ax2.set_ylabel('% Caídas en phishing', fontsize=10)
ax2.set_title('Efecto de Capacitaciones en Riesgo', fontweight='bold', color=DARK)
ax2.grid(axis='y', alpha=0.3)

# Plot 3: Score previo vs caída
ax3 = axes[0, 2]
cayo = df[df['cayo_phishing'] == 1]['score_previo']
no_cayo = df[df['cayo_phishing'] == 0]['score_previo']
ax3.hist(no_cayo, bins=20, alpha=0.7, color=TEAL, label='No cayó', edgecolor='white')
ax3.hist(cayo, bins=20, alpha=0.7, color=MAGENTA, label='Cayó en phishing', edgecolor='white')
ax3.set_xlabel('Score de seguridad previo', fontsize=10)
ax3.set_ylabel('Número de empleados', fontsize=10)
ax3.set_title('Score Previo vs Caída en Phishing', fontweight='bold', color=DARK)
ax3.legend()
ax3.axvline(df['score_previo'].median(), color=DARK, linestyle=':', alpha=0.7, label='Mediana')

# Plot 4: Dispositivo y VPN
ax4 = axes[1, 0]
disp_rate = df.groupby('dispositivo')['cayo_phishing'].mean() * 100
bars4 = ax4.bar(disp_rate.index, disp_rate.values,
                color=[TEAL, MAGENTA, '#F59E0B'][:len(disp_rate)], edgecolor='white')
ax4.set_xlabel('Tipo de dispositivo', fontsize=10)
ax4.set_ylabel('% Caídas en phishing', fontsize=10)
ax4.set_title('Riesgo por Tipo de Dispositivo', fontweight='bold', color=DARK)
for bar, val in zip(bars4, disp_rate.values):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}%', ha='center', fontsize=10, fontweight='bold', color=DARK)

# Plot 5: Heatmap correlación numérica
ax5 = axes[1, 1]
num_cols = ['antiguedad_meses','capacitaciones','horas_semana','simulacros','score_previo','cayo_phishing']
corr = df[num_cols].corr()
mask_upper = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, ax=ax5, cmap='RdYlGn', center=0, annot=True, fmt='.2f',
            linewidths=0.5, square=True, cbar_kws={'shrink': 0.8},
            xticklabels=['Antigüedad','Capac.','Horas','Simul.','Score','Phishing'],
            yticklabels=['Antigüedad','Capac.','Horas','Simul.','Score','Phishing'])
ax5.set_title('Mapa de Correlaciones', fontweight='bold', color=DARK)
ax5.tick_params(axis='x', rotation=45)

# Plot 6: VPN vs phishing
ax6 = axes[1, 2]
vpn_rate = df.groupby('vpn_uso')['cayo_phishing'].mean() * 100
order = ['Siempre', 'A veces', 'Nunca']
vpn_ordered = vpn_rate.reindex(order)
bars6 = ax6.bar(vpn_ordered.index, vpn_ordered.values,
                color=[TEAL, '#F59E0B', MAGENTA], edgecolor='white')
ax6.set_xlabel('Uso de VPN', fontsize=10)
ax6.set_ylabel('% Caídas en phishing', fontsize=10)
ax6.set_title('Riesgo según Uso de VPN', fontweight='bold', color=DARK)
for bar, val in zip(bars6, vpn_ordered.values):
    ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}%', ha='center', fontsize=10, fontweight='bold', color=DARK)

plt.tight_layout()
plt.savefig('/home/claude/fig1_exploratorio.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Figura 1 guardada: Análisis exploratorio")

# ── 5. MODELO DE CLASIFICACIÓN (Random Forest) ────────────────────────────────
print("\n[5/6] Entrenando modelo de clasificación (Random Forest)...\n")

le = LabelEncoder()
df_model = df.copy()
for col in ['departamento','nivel','ciudad','dispositivo','vpn_uso']:
    df_model[col] = le.fit_transform(df_model[col])

features = ['departamento','nivel','antiguedad_meses','capacitaciones',
            'horas_semana','simulacros','score_previo','dispositivo','vpn_uso']
X = df_model[features]
y = df_model['cayo_phishing']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"  Accuracy del modelo: {acc*100:.1f}%\n")
print("  Reporte de clasificación:")
print(classification_report(y_test, y_pred, target_names=['No cayó','Cayó en phishing']))

# Feature importance + confusion matrix
fig2, (ax_fi, ax_cm) = plt.subplots(1, 2, figsize=(14, 6))
fig2.suptitle('CiberShield — Modelo Predictivo de Riesgo de Phishing',
              fontsize=13, fontweight='bold', color=DARK)

feat_names_clean = ['Departamento','Nivel','Antigüedad','Capacitaciones',
                    'Horas/semana','Simulacros','Score previo','Dispositivo','VPN']
imp = pd.Series(rf.feature_importances_, index=feat_names_clean).sort_values()
colors_fi = [MAGENTA if v == imp.max() else TEAL for v in imp.values]
imp.plot(kind='barh', ax=ax_fi, color=colors_fi, edgecolor='white')
ax_fi.set_title(f'Importancia de Variables\n(Accuracy: {acc*100:.1f}%)', fontweight='bold', color=DARK)
ax_fi.set_xlabel('Importancia relativa')
for i, (idx, val) in enumerate(imp.items()):
    ax_fi.text(val + 0.001, i, f'{val:.3f}', va='center', fontsize=9)

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', ax=ax_cm,
            cmap=sns.light_palette(TEAL, as_cmap=True),
            xticklabels=['No cayó','Cayó'], yticklabels=['No cayó','Cayó'],
            linewidths=2, linecolor='white', cbar=False)
ax_cm.set_title('Matriz de Confusión', fontweight='bold', color=DARK)
ax_cm.set_xlabel('Predicción', fontsize=11)
ax_cm.set_ylabel('Real', fontsize=11)

plt.tight_layout()
plt.savefig('/home/claude/fig2_modelo.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  ✓ Figura 2 guardada: Modelo y feature importance")

# ── 6. CLUSTERING K-MEANS ─────────────────────────────────────────────────────
print("\n[6/6] Clustering K-Means — segmentación de empleados...\n")

scaler = StandardScaler()
cluster_features = ['capacitaciones','simulacros','score_previo','horas_semana']
df[cluster_features] = df[cluster_features].fillna(df[cluster_features].median())
X_cluster = scaler.fit_transform(df[cluster_features])

km = KMeans(n_clusters=3, random_state=42, n_init=10)
df['cluster'] = km.fit_predict(X_cluster)

cluster_summary = df.groupby('cluster').agg(
    n_empleados=('empleado_id','count'),
    tasa_phishing=('cayo_phishing','mean'),
    capacitaciones_prom=('capacitaciones','mean'),
    score_prom=('score_previo','mean'),
    simulacros_prom=('simulacros','mean')
).round(2)
cluster_summary['tasa_phishing'] = (cluster_summary['tasa_phishing'] * 100).round(1)

labels_map = {}
for c in cluster_summary.index:
    if cluster_summary.loc[c,'tasa_phishing'] > 65:
        labels_map[c] = 'Alto Riesgo'
    elif cluster_summary.loc[c,'tasa_phishing'] > 45:
        labels_map[c] = 'Riesgo Medio'
    else:
        labels_map[c] = 'Bajo Riesgo'

df['perfil_riesgo'] = df['cluster'].map(labels_map)
cluster_summary['perfil'] = pd.Series(labels_map)
print("  Perfiles de riesgo identificados:")
print(cluster_summary.to_string())

fig3, axes3 = plt.subplots(1, 3, figsize=(16, 6))
fig3.suptitle('CiberShield — Segmentación de Empleados por Perfil de Riesgo (K-Means)',
              fontsize=13, fontweight='bold', color=DARK)

cluster_colors = {'Alto Riesgo': MAGENTA, 'Riesgo Medio': '#F59E0B', 'Bajo Riesgo': TEAL}
palette = {c: cluster_colors[labels_map[c]] for c in df['cluster'].unique()}

# Scatter: score vs capacitaciones por cluster
ax_s = axes3[0]
for c in df['cluster'].unique():
    sub = df[df['cluster'] == c]
    lbl = labels_map[c]
    ax_s.scatter(sub['score_previo'], sub['capacitaciones'],
                 color=cluster_colors[lbl], alpha=0.6, s=30, label=lbl, edgecolors='white', linewidth=0.3)
ax_s.set_xlabel('Score de seguridad previo', fontsize=10)
ax_s.set_ylabel('Capacitaciones recibidas', fontsize=10)
ax_s.set_title('Score vs Capacitaciones\npor Cluster', fontweight='bold', color=DARK)
ax_s.legend(fontsize=9)

# Tasa de phishing por cluster
ax_t = axes3[1]
perfil_rate = df.groupby('perfil_riesgo')['cayo_phishing'].mean() * 100
order_p = ['Alto Riesgo', 'Riesgo Medio', 'Bajo Riesgo']
perfil_ordered = perfil_rate.reindex([p for p in order_p if p in perfil_rate.index])
colors_c = [cluster_colors[p] for p in perfil_ordered.index]
bars_t = ax_t.bar(perfil_ordered.index, perfil_ordered.values, color=colors_c, edgecolor='white')
ax_t.set_ylabel('% Caídas en phishing', fontsize=10)
ax_t.set_title('Tasa de Phishing\npor Perfil de Riesgo', fontweight='bold', color=DARK)
for bar, val in zip(bars_t, perfil_ordered.values):
    ax_t.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
              f'{val:.1f}%', ha='center', fontsize=11, fontweight='bold', color=DARK)

# Distribución de perfiles
ax_p = axes3[2]
counts = df['perfil_riesgo'].value_counts()
order_c = [p for p in order_p if p in counts.index]
counts_ordered = counts.reindex(order_c)
wedges, texts, autotexts = ax_p.pie(
    counts_ordered.values,
    labels=counts_ordered.index,
    colors=[cluster_colors[p] for p in counts_ordered.index],
    autopct='%1.1f%%', startangle=90,
    wedgeprops={'edgecolor': 'white', 'linewidth': 2}
)
for at in autotexts:
    at.set_fontsize(11); at.set_fontweight('bold'); at.set_color('white')
ax_p.set_title(f'Distribución de Empleados\npor Perfil de Riesgo (N={N})', fontweight='bold', color=DARK)

plt.tight_layout()
plt.savefig('/home/claude/fig3_clustering.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  ✓ Figura 3 guardada: Clustering y segmentación")

# ── SUMMARY ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  RESUMEN DE RESULTADOS")
print("=" * 60)
top3 = pd.Series(rf.feature_importances_, index=feat_names_clean).nlargest(3)
print(f"\n  Top 3 factores predictores de riesgo:")
for i, (feat, val) in enumerate(top3.items(), 1):
    print(f"  {i}. {feat}: {val:.3f}")

print(f"\n  Accuracy del modelo: {acc*100:.1f}%")
print(f"\n  Perfiles identificados:")
for perfil, tasa in perfil_ordered.items():
    n = counts_ordered[perfil]
    print(f"  · {perfil}: {n} empleados ({n/N*100:.0f}%) — tasa phishing {tasa:.1f}%")

print("\n  Archivos generados:")
print("  ✓ cibershield_dataset_limpio.csv")
print("  ✓ fig1_exploratorio.png")
print("  ✓ fig2_modelo.png")
print("  ✓ fig3_clustering.png")
print("\n  ✓ Análisis completo finalizado.")
