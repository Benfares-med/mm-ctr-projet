# Prédiction de clics multimodale (MM-CTR) : embeddings collaboratifs et DINPlus

Projet réalisé dans le cadre du challenge **MM-CTR** de l'atelier WWW 2025 EReL@MIR ([page du challenge](https://www.codabench.org/competitions/5372/)).

Nom d'utilisateur Codabench : `benfares_meed`.

## Vidéo explicative du projet

🎥 **Présentation vidéo :** [[Ajouter ici le lien de la vidéo explicative](https://drive.google.com/file/d/18KJ_cidIcsxyyJ7rM3yBFQi47cYr8ltM/view?usp=drive_link)]

Cette vidéo présente le problème étudié, l'approche proposée, l'architecture du système, les expériences réalisées et les résultats obtenus.

---

## 1. Problème

L'objectif est de prédire la **probabilité qu'un utilisateur clique** sur une micro-vidéo (le *pCTR*), à partir de son historique et du contenu de la vidéo (texte et image).

La qualité des prédictions est mesurée par l'**AUC** sur un jeu de test dont les labels sont cachés, via la plateforme Codabench.

Le challenge propose trois façons de participer :

| Type | Ce qu'on modifie | Ce qui est fixé |
|---|---|---|
| Tâche 1 | Les embeddings d'items (128 dimensions) | Le modèle CTR de base (DIN) |
| Tâche 2 | Le modèle CTR | Les embeddings fournis |
| Tâches 1 et 2 | Les deux, avec deux modèles séparés | Les données et les features |

Ce dépôt couvre les trois : un bloc d'embeddings collaboratifs (Tâche 1), un modèle `DINPlus` (Tâche 2) et leur combinaison.

## 2. Données

Dataset **MicroLens-1M, version x2** ([ModelScope : `reczoo/MicroLens_1M_x2`](https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2)).

Les données ne sont pas incluses dans ce dépôt en raison de leur taille et de leur licence. Voir la section 6 pour les télécharger.

| Ensemble | Lignes |
|---|---:|
| Entraînement (900 000 utilisateurs) | 6 155 540 |
| Validation | 340 220 |
| Test (sans label) | 343 025 |

- **Interactions** : `user_id`, `item_id` (vidéo candidate), `hist_seq` (historique des vidéos vues), `likes_level`, `views_level`, `label` (clic ou non).
- **Contenu des 91 717 vidéos** (`item_raw_feature.parquet`) : un vecteur de texte `txt_emb_BERT` (768 dimensions) et un vecteur d'image `img_emb_CLIPRN50` (1 024 dimensions), tous deux fournis par les organisateurs, plus des tags. La version exacte des checkpoints BERT et CLIP n'est pas documentée.
- **`item_info.parquet`** contient l'embedding de 128 dimensions (`item_emb_d128`) utilisé par le modèle ; c'est la seule colonne que ce projet remplace. La ligne `item_id = 0` est un padding à zéro.
- La configuration limite l'historique aux **64 derniers items** (`max_len: 64`).
- Les utilisateurs de validation et de test sont absents du train : le découpage se fait par utilisateur (vérifié : 0 % d'utilisateurs communs).

## 3. Méthode

### Baseline

Le baseline du challenge est un **DIN** (*Deep Interest Network*) construit avec [FuxiCTR](https://github.com/reczoo/FuxiCTR).

Il compare l'item cible aux 64 derniers items vus par une attention, puis un réseau de neurones donne la probabilité. D'après le dépôt du challenge, son embedding de 128 dimensions s'obtient en concaténant les embeddings de texte et d'image puis en appliquant une PCA.

### Tâche 1 : embedding de 128 dimensions (`make_embeddings.py`)

| Bloc | Dimensions (version finale) | Source |
|---|---:|---|
| Texte | 16 | BERT fourni, standardisé puis réduit par PCA |
| Image | 16 | CLIP fourni, standardisé puis réduit par PCA |
| **Collaboratif** | **96** | Historiques `hist_seq` du **train uniquement** |

Le bloc de contenu reproduit ce que fait déjà le baseline : aucun nouvel encodeur de texte ou d'image n'a été exécuté. L'apport du projet est le **bloc collaboratif**, construit ainsi :

1. **Co-occurrences** : on garde une séquence par utilisateur (la plus longue) et on compte les couples d'items vus à moins de `window` positions l'un de l'autre.
2. **PPMI** (*Positive Pointwise Mutual Information*) : on compare ces comptes à ce qu'on attendrait si les items étaient indépendants (contexte lissé avec l'exposant 0,75) ; on ne garde que les valeurs positives.
3. **SVD tronquée** (aléatoire) de la matrice PPMI, qui donne un vecteur dense par vidéo.
4. Chaque bloc est ramené à un écart-type de 1, le bloc collaboratif est multiplié par un poids (`--cf-weight`), puis les trois blocs sont concaténés. La ligne de padding reste à zéro.

Aucun label n'est utilisé, aucune donnée externe non plus.

### Tâche 2 : DINPlus (`src/DINPlus.py`)

`DINPlus` étend le DIN du baseline, en **un seul réseau entraîné de bout en bout** :

- L'attention DIN entre l'item cible et les 64 derniers items est conservée.
- Un **dropout** (0,1) est appliqué aux embeddings d'items.
- On ajoute un **résumé moyen** de l'historique et deux **produits terme à terme** : cible × résumé pondéré par l'attention, et cible × résumé moyen.
- Un MLP de couches cachées 1024, 512 et 256 (batch norm, ReLU, dropout 0,3) se termine par un neurone à sortie sigmoïde, qui donne le pCTR.

### Hyperparamètres de la version finale

| Paramètre | Valeur |
|---|---|
| Dimension des embeddings | 64 |
| Dropout du MLP / sur les embeddings | 0,3 / 0,1 |
| Régularisation des embeddings | 1e-5 |
| Optimiseur, learning rate | Adam, 1e-3 (réduit quand l'AUC stagne) |
| Batch | 4096 |
| Arrêt | 3 époques sans amélioration de l'AUC de validation |
| Graine | 20242025 |

Le fichier de configuration est `config/DIN_microlens_mmctr_tuner_config_01.yaml`.

## 4. Résultats

AUC de validation (mesurée en local) et AUC du test (Codabench) :

| Configuration | AUC validation | AUC test (Codabench) |
|---|---:|---:|
| Baseline DIN, embeddings d'origine | 0,7626 | 0.7638 |
| PCA du contenu seul | 0,7632 | 0,7638 |
| Tâche 1 : contenu + collaboratif (32/32/64, fenêtre 5) | 0,7806 | 0,7819 |
| Tâche 2 : DINPlus seul, embeddings d'origine | 0,7739 | 0.7748 |
| Tâches 1 et 2 combinées | 0,7859 | 0,7876 |
| Tâches 1 et 2, fenêtre 10, poids 2 (cf2, 32/32/64) | 0,8053 | 0.8068 |
| **Tâches 1 et 2, fenêtre 10, poids 2 (cf4, 16/16/96)** | **0,8071** | non soumis |

Les soumissions Codabench de référence sont les numéros 1075565 (0,7819) et 1075575 (0,7638).

Le fichier `results/resultats_auc.csv` contient les AUC de validation de chaque entraînement, dans l'ordre chronologique.

### Lecture des résultats

- Le contenu seul n'apporte rien par rapport au baseline (+0,0006).
- Le signal collaboratif est le levier principal : +0,018 en validation, puis +0,02 en élargissant la fenêtre et en augmentant son poids.
- Le gain de DINPlus (+0,0113 sur les embeddings d'origine) **mélange l'effet de l'architecture et celui d'une régularisation plus forte** (dropout 0,3, régularisation 1e-5) : les deux n'ont pas été séparés.
- Dans la comparaison cf2 / cf4, les réglages (déplacement de dimensions du contenu vers le signal collaboratif) ne sont testés que sur un essai : l'écart de +0,0018 n'est pas démontré.

## 5. Respect des règles

- Aucune donnée externe ; seuls les fichiers du dataset sont utilisés.
- Les embeddings de la Tâche 1 n'utilisent que les `hist_seq` du **train** et aucun label ; les utilisateurs de validation et de test n'y figurent pas.
- Tâche 2 : un seul réseau, entraîné de bout en bout sur le découpage fourni ; ni ensemble, ni arbre, ni modèle pré-entraîné pour la prédiction.
- Les deux modèles (embeddings, puis CTR) sont entraînés **séparément**.
- Seule la colonne `item_emb_d128` de `item_info.parquet` est modifiée ; aucune feature n'est ajoutée.

## 6. Reproduire

### Environnement

Projet testé sous **Windows** avec un GPU **RTX 4050 Laptop (6 Go de VRAM)** et environ 16 Go de RAM. Comptez **3 à 5 heures par entraînement** sur cette configuration.

### Installation

```bash
# 0. Environnement
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### Téléchargement des données

Les données ne sont pas incluses dans le dépôt.

```bash
modelscope download --dataset reczoo/MicroLens_1M_x2 --local_dir data
```

Extraire `MicroLens_1M_x2.zip` de façon à obtenir :

```text
data/
└── MicroLens_1M_x2/
    ├── train.parquet
    ├── valid.parquet
    ├── test_unlabeled.parquet
    ├── item_info.parquet
    └── item_raw_feature.parquet
```

Sauvegarder l'embedding d'origine :

```powershell
copy data/MicroLens_1M_x2/item_info.parquet data/item_info_original.parquet
```

### Tâche 1 : génération des embeddings (version finale, cf4)

```bash
python make_embeddings.py --data data/MicroLens_1M_x2 --out data/emb_cf4 --window 10 --min-count 1 --cf-weight 2 --txt-dim 16 --img-dim 16 --cf-dim 96
```

Ce script écrit `item_info.parquet` dans le dossier `--out` (et y copie les autres fichiers).

Remplacer ensuite l'embedding utilisé par l'entraînement :

```powershell
copy data/emb_cf4/item_info.parquet data/MicroLens_1M_x2/item_info.parquet
```

### Tâche 2 : entraînement de DINPlus

```bash
python run_param_tuner.py --config config/DIN_microlens_mmctr_tuner_config_01.yaml --gpu 0
```

L'identifiant du modèle (`model_id`) s'affiche au début ; l'AUC de validation est ajoutée à `DIN_microlens_mmctr_tuner_config_01.csv`.

### Prédiction sur le test

```bash
python prediction.py --config config/DIN_microlens_mmctr_tuner_config_01 --expid <model_id> --gpu 0
```

Le fichier produit par `prediction.py` (`submission/prediction.csv`) a une colonne `Task1` ; Codabench attend `Task1&2`. Il faut renommer la colonne avant de zipper :

```python
import pandas as pd

d = pd.read_csv("submission/prediction.csv")
d = d.rename(columns={"Task1": "Task1&2"})
d.to_csv("submission/prediction.csv", index=False)  # puis zipper ce seul fichier
```

Pour reproduire d'autres lignes du tableau, changer les options de `make_embeddings.py` (`--window`, `--min-count`, `--cf-weight`, `--txt-dim`, `--img-dim`, `--cf-dim`) et remettre `data/item_info_original.parquet` pour les essais de la Tâche 2 seule.

## 7. Modifications par rapport au dépôt du challenge

Le code de départ vient de [`reczoo/WWW2025_MMCTR_Challenge`](https://github.com/reczoo/WWW2025_MMCTR_Challenge) (licence Apache 2.0).

Ce projet y ajoute ou modifie :

- `make_embeddings.py` : embeddings de la Tâche 1 (nouveau).
- `src/DINPlus.py` : modèle de la Tâche 2 (nouveau), enregistré dans `src/__init__.py`.
- `config/din_config/model_config.yaml` : ajout du modèle de configuration `DINPlus_default`.
- `config/DIN_microlens_mmctr_tuner_config_01.yaml` : hyperparamètres (voir la section 3).
- `src/mmctr_dataloader.py` : lecture du train par morceaux en `int32` (le chargement d'origine dépasse la mémoire disponible), et `num_workers: 0` dans la configuration (limitation de Windows).

## 8. Limites

- **Un seul entraînement par configuration** : les écarts de quelques dix-millièmes peuvent venir du hasard de la graine.
- Le **bloc collaboratif seul** n'a pas été testé : on ne peut pas dire quelle part du gain revient au contenu et quelle part au signal collaboratif.
- Environ **15,5 % des vidéos** (14 233 sur 91 717, dans la première version) n'ont aucune co-occurrence exploitable et ne sont représentées que par leur contenu.
- Les AUC de validation servent à choisir les réglages : elles sont donc un peu optimistes. Le score du test Codabench est la mesure de référence.
- Le gain de DINPlus mélange architecture et régularisation (voir la section 4).

## 9. Structure du dépôt

```text
mm-ctr-projet/
├── README.md
├── .gitignore
├── LICENSE
├── requirements.txt
├── make_embeddings.py
├── run_expid.py
├── run_param_tuner.py
├── prediction.py
├── fuxictr_version.py
├── config/
│   ├── DIN_microlens_mmctr_tuner_config_01.yaml
│   ├── DIN_microlens_mmctr_tuner_config_01/
│   │   ├── dataset_config.yaml
│   │   └── model_config.yaml
│   └── din_config/
│       └── model_config.yaml
├── src/
│   ├── DIN.py
│   ├── DINPlus.py
│   ├── mmctr_dataloader.py
│   └── __init__.py
└── results/
    └── resultats_auc.csv
```

## 10. Références

- J. Zhu, J. Liu, S. Yang, Q. Zhang, X. He. *Open Benchmarking for Click-Through Rate Prediction.* CIKM 2021 ([FuxiCTR](https://github.com/reczoo/FuxiCTR)).
- Dépôt du challenge : https://github.com/reczoo/WWW2025_MMCTR_Challenge.
- Plateforme d'évaluation : https://www.codabench.org/competitions/5372/.
- Dataset : https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2.
