# VolCast — Prédiction de la volatilité du S&P 500

Premier projet de machine learning appliqué à la finance : comparer honnêtement un LSTM à des méthodes de référence pour la prédiction de volatilité.

## Objectif

Prédire la **volatilité réalisée** du S&P 500 sur les 5 jours de bourse suivants, et déterminer si un réseau de neurones récurrent (LSTM) apporte une vraie valeur ajoutée par rapport à une méthode naïve et à un modèle statistique classique (GARCH), via une comparaison rigoureuse — pas juste "faire marcher" un LSTM.

**Pourquoi la volatilité, pas le prix :** le prix suit une marche quasi aléatoire, essentiellement imprévisible. La volatilité présente un phénomène de *clustering* (les jours agités arrivent groupés), ce qui la rend réellement apprenable.

## Données

- **Source :** S&P 500 (`^GSPC`), via `yfinance`
- **Période :** 2000-01-10 à 2026-10-05
- **Fréquence :** quotidienne (clôture)
- **Taille après nettoyage :** 6719 lignes

## Méthode

1. Rendements logarithmiques journaliers (`Log-Return`)
2. Volatilité réalisée glissante sur 5 jours, passée (`Vol_Past_5d`) et future (`Target_Vol_Future_5d`, la cible à prédire)
3. **Split temporel strict** (jamais aléatoire) : train avant le 2020-01-01, test après
   - Train : 5026 jours (2000-01-10 → 2019-12-31)
   - Test : 1693 jours (2020-01-02 → 2026-09-28), incluant le choc COVID
4. Fenêtres glissantes de 20 jours pour le LSTM, construites séparément sur train et test (aucune fuite à la frontière)

## Modèles comparés

| Modèle | Description |
|---|---|
| Baseline naïve | "volatilité de demain = volatilité d'aujourd'hui" |
| GARCH(1,1) | `mean='Zero'`, estimé sur les rendements du train uniquement, paramètres fixes ensuite |
| LSTM | `hidden_size=32`, séquences de 20 jours, PyTorch, 50 epochs |

## Résultats — out-of-sample (test, 2020-2026)

| Modèle | MAE | RMSE | Amélioration vs Naïve |
|---|---|---|---|
| Baseline Naïve | 0.004497 | 0.006997 | — |
| **GARCH(1,1)** | **0.004139** | **0.006626** | **+7.9 %** |
| LSTM (PyTorch), graine 42 | 0.004316 | 0.006880 | +4.0 % |

Selon la graine aléatoire (42, 1, 2), le gain du LSTM varie de +2.5 % à +6.9 %.

### Test de Diebold-Mariano (significativité statistique)

Les cibles à 5 jours se chevauchent : la variance du test tient compte de la corrélation des erreurs (h = 5).

| Comparaison | Statistique DM | p-value | Conclusion |
|---|---|---|---|
| GARCH vs Baseline | -2.23 | 0.026 | GARCH significativement meilleur |
| GARCH vs LSTM (graines 42 / 1 / 2) | -1.14 / -0.30 / -1.27 | 0.25 / 0.77 / 0.20 | Différence non significative |
| LSTM vs Baseline (graines 42 / 1 / 2) | -0.84 / -1.44 / -0.48 | 0.40 / 0.15 / 0.63 | Différence non significative |

### Correction par rapport à la première version

La première version annonçait « GARCH bat le LSTM, p = 0.000081 ». Deux erreurs : GARCH était estimé sur tout l'historique, test compris, et le test statistique supposait des erreurs indépendantes. Une fois corrigé, le gain de GARCH passe de 8.2 % à 7.9 % et son avance sur le LSTM n'est plus significative.

## Conclusion

**GARCH(1,1) est le seul modèle qui bat la baseline de façon statistiquement significative.** Son erreur est la plus faible avec chaque graine testée, mais son avance sur le LSTM n'est pas prouvée. À performance comparable, GARCH reste préférable : plus simple, plus rapide et stable d'une exécution à l'autre.

## Limites

- **Paramètres GARCH fixes après 2019** : une ré-estimation glissante serait plus réaliste.
- **LSTM univarié** : une seule variable d'entrée (le rendement journalier). Pas de volume, de VIX, ni d'autres indices.
- **Période de test hétérogène** : COVID (2020), reprise, inflation 2022 — régimes très différents moyennés dans un seul score.
- **Architecture LSTM simple** : une seule couche, pas de réglage fin des hyperparamètres (taille cachée, nombre d'epochs, dropout).

## Pistes d'amélioration

- Ajouter des features au LSTM (volume, VIX, rendements d'autres indices)
- Essayer GARCH avec rolling re-estimation (ré-ajustement glissant plutôt que paramètres fixes)
- Explorer une architecture plus riche (LSTM multi-couches, GRU, ou Transformer léger)
- Tester d'autres tailles de fenêtre (10, 30, 60 jours) et d'autres horizons de prédiction

## Stack

Python 3.11.9 · yfinance · pandas / numpy · PyTorch · arch (GARCH) · scikit-learn · matplotlib · Jupyter Notebook

## Application réelle

Ce type de modèle de prédiction de volatilité sert au calcul du risque de portefeuille (VaR), au pricing d'options, et à la gestion de position.