`1. 🟦 `LEFT JOIN` — On garde tout à gauche`

**df = left.merge(right, on="key", how="left")**


```
✔ Ce que ça fait
• Conserve toutes les lignes du DataFrame de gauche
• Ajoute les colonnes du DataFrame de droite
• Si la clé n’existe pas à droite → valeurs NaN
✔ Quand l’utiliser
• Quand le DataFrame de gauche est la source de vérité
• Quand on enrichit une table principale avec des attributs secondaires
• Exemple :
	◦ PC → BusinessGroupp
	◦ Business_Group → TSS
	◦ TopAsset → Country/Continent
✔ Pourquoi c’est le choix institutionnel
Parce qu’on ne perd jamais une observation.
Dans un pipeline analytique, c’est le comportement attendu.
---
2. 🟩 `INNER JOIN` — Intersection stricte

df = left.merge(right, on="key", how="inner")

```

```
✔ Ce que ça fait
• Ne garde que les lignes où la clé existe dans les deux tables
• Supprime tout le reste
⚠️ Risques
• Perte silencieuse de données
• Alignement cassé
• Matrices non synchronisées
• Pipeline instable
❌ À éviter dans un pipeline géométrique
Tu ne veux jamais perdre un PC, un secteur ou un asset.
---
```

```
✔ Ce que ça fait
• Ne garde que les lignes où la clé existe dans les deux tables
• Supprime tout le reste
⚠️ Risques
• Perte silencieuse de données
• Alignement cassé
• Matrices non synchronisées
• Pipeline instable
❌ À éviter dans un pipeline géométrique
Tu ne veux jamais perdre un PC, un secteur ou un asset.
---
```

`3. 🟧 `RIGHT JOIN` — On garde tout à droite`


df = left.merge(right, on="key", how="right")

```
Ce que ça fait
• Conserve toutes les lignes du DataFrame de droite
• Supprime celles de gauche qui ne matchent pas
❌ Rarement utile
Dans 99% des pipelines analytiques, c’est une source de confusion.
---
```

`4. 🟥 `OUTER JOIN` — Union totale`


df = left.merge(right, on="key", how="outer")


```
✔ Ce que ça fait
• Conserve toutes les lignes des deux tables
• Remplit les trous avec NaN
⚠️ Risques
• Apparition de lignes orphelines
• Clés inconnues
• Données incohérentes
• Explosion du nombre de lignes
❌ À éviter dans un pipeline institutionnel
Sauf cas très particulier (audit, QA, diagnostic).
```
