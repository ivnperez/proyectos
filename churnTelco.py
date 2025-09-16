import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# URL del conjunto de datos
url = 'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv'
df = pd.read_csv(url)

df['Churn'] = df['Churn'].replace({'Yes': 'Sí'})
print(df.head())

print("\nInformación general y tipos de datos:")
df.info()

print("\nResumen estadístico de datos numéricos:")
print(df.describe())

# --- Visualización ---
sns.set(style="ticks", palette="viridis")
colores_churn = {"No": "#1f77b4", "Sí": "#ff7f0e"} # Azul para 'No', Naranja para 'Sí'
# Gráfico 1: Distribución General de la Fuga de Clientes
plt.figure(figsize=(8, 6))
ax = sns.countplot(x='Churn', data=df, palette=colores_churn)
plt.title('Distribución de Fuga de Clientes', fontsize=16)
plt.xlabel('¿Cliente se dio de baja?', fontsize=12)
plt.ylabel('Cantidad de Clientes', fontsize=12)

# Añade porcentajes sobre las barras
total = len(df['Churn'])
for p in ax.patches:
    height = p.get_height()
    ax.text(p.get_x() + p.get_width() / 2.,
            height + 3,
            '{:1.2f}%'.format((height / total) * 100),
            ha="center", fontsize=12)

plt.show()

# Gráfico 2: Fuga de clientes según el Tipo de Contrato
plt.figure(figsize=(12, 8))
ax = sns.countplot(x='Contract', hue='Churn', data=df, palette=colores_churn)
plt.title('Impacto del Tipo de Contrato en la Fuga de Clientes', fontsize=16)
plt.xlabel('Tipo de Contrato', fontsize=12)
plt.ylabel('Cantidad de Clientes', fontsize=12)
plt.xticks([0, 1, 2], ['Mes a Mes', 'Un Año', 'Dos Años'])
plt.legend(title='Fuga')
plt.show()


# Gráfico 3: Fuga de clientes y su relación con el Soporte Técnico
plt.figure(figsize=(12, 8))
ax = sns.countplot(x='TechSupport', hue='Churn', data=df, palette=colores_churn)
plt.title('Influencia del Soporte Técnico en la Retención', fontsize=16)
plt.xlabel('Servicio de Soporte Técnico', fontsize=12)
plt.ylabel('Cantidad de Clientes', fontsize=12)
plt.xticks([0, 1, 2], ['No', 'Sí', 'Sin servicio de internet'])
plt.legend(title='Fuga')
plt.show()

# Gráfico 4: Distribución de la Antigüedad
plt.figure(figsize=(14, 8))
sns.histplot(data=df, x='tenure', hue='Churn', multiple='stack',
             palette=colores_churn, kde=True, bins=30)
plt.title('Distribución de Antigüedad de Clientes por Fuga', fontsize=16)
plt.xlabel('Antigüedad (en meses)', fontsize=12)
plt.ylabel('Cantidad de Clientes', fontsize=12)
plt.legend(title='Fuga', labels=['Sí', 'No'])
plt.show()
