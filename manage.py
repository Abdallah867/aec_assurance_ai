import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# 1. CHARGEMENT
df = pd.read_csv('cleaned&joined_data - joined_data.csv')

# 2. NETTOYAGE DES ENTRÉES (X)
df['TYPE'] = df['TYPE'].astype(str).fillna('Inconnu')
df['WILAYA'] = df['WILAYA'].astype(str).fillna('Inconnu')
df['ZONE_RPA'] = df['ZONE_RPA'].astype(str).fillna('0')
df['CAPITAL_ASSURE'] = pd.to_numeric(df['CAPITAL_ASSURE'], errors='coerce').fillna(0)

# 3. CALCUL DU TARGET SCORE (y)
rpa_map = {'0': 0, 'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6}
df['RPA_num'] = df['ZONE_RPA'].map(rpa_map).fillna(0)

# Encodage pour le calcul
df['TYPE_idx'] = df['TYPE'].astype('category').cat.codes

# Normalisation Capital
cap_min, cap_max = df['CAPITAL_ASSURE'].min(), df['CAPITAL_ASSURE'].max()
df['CAPITAL_norm'] = (df['CAPITAL_ASSURE'] - cap_min) / (cap_max - cap_min + 1e-6)

# Calcul du Score
df['TARGET_SCORE'] = (df['RPA_num'] * 0.5) + (df['TYPE_idx'] * 0.2) + (df['CAPITAL_norm'] * 0.3)

# --- ÉTAPE CRUCIALE : ANTI-NAN DANS LE TARGET ---
df = df.dropna(subset=['TARGET_SCORE']) 

# 4. PRÉPARATION
features = ['TYPE', 'ZONE_RPA', 'CAPITAL_ASSURE']
X = df[features]
y = df['TARGET_SCORE']

cat_features = ['TYPE', 'ZONE_RPA']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. ENTRAÎNEMENT
model = CatBoostRegressor(
    iterations=1000,
    learning_rate=0.1,
    depth=6,
    loss_function='RMSE',
    verbose=100
)

print(f"Entraînement sur {len(df)} lignes...")
model.fit(X_train, y_train, cat_features=cat_features, eval_set=(X_test, y_test), plot=False)

# 6. SCORE FINAL
df['risk_score_ia'] = model.predict(X)
df.to_csv('gam_portfolio_catboost_final.csv', index=False)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Erreur Moyenne (MAE) : {mae:.4f}") 
print(f"Score R2 (Précision) : {r2:.4f}")

importances = model.get_feature_importance()
feature_names = features



plt.barh(feature_names, importances)
plt.title("Qu'est-ce qui influence le score de risque ?")
plt.show()