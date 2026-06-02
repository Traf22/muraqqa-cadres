# Le muraqqa comme objet — détection et segmentation automatiques des cadres

> Code, données d'annotation et modèles du mémoire de master *Humanités numériques et computationnelles* (École nationale des chartes – Université PSL, 2026) :
> **« Le muraqqa comme objet : définition, fonctions et matérialité. Pour une approche codicologique et computationnelle des albums illustrés persans »**, par Thaïs Raffray.

Ce dépôt accompagne le chapitre 2 du mémoire (*Constitution du corpus et pipeline d'annotation automatique des cadres*). Il rassemble la chaîne de traitement complète qui va de l'annotation manuelle des pages d'albums illustrés (*muraqqa*) à l'entraînement d'un modèle de segmentation d'instances capable de localiser automatiquement le **cadre** — la bordure colorée et enluminée qui sertit chaque œuvre sur la page.

## Sommaire

- [Contexte](#contexte)
- [Corpus et données](#corpus-et-données)
- [Objectifs](#objectifs)
- [Stratégie adoptée](#stratégie-adoptée)
- [Difficultés rencontrées](#difficultés-rencontrées)
- [Résultats](#résultats)
- [Organisation du dépôt](#organisation-du-dépôt)
- [Installation et reproduction](#installation-et-reproduction)
- [Crédits et licence](#crédits-et-licence)

---

## Contexte

Un *muraqqa*, ou album illustré, est un objet composite qui rassemble calligraphies, peintures et dessins issus des collections princières du monde islamique. La recherche en histoire de l'art a longtemps réduit l'album à une simple boîte à images, éclipsé par les œuvres qu'il contient. Ce travail prend le parti inverse : analyser l'album **comme une œuvre à part entière**, dont l'unité visuelle se loge dans les éléments de mise en page et de décor.

Parmi ces éléments, le **cadre** présente une propriété remarquable : à la différence des motifs décoratifs des marges, qui circulent librement d'une tradition picturale à l'autre, les cadres d'un même album obéissent à une logique systématique (largeurs de bandes, couleurs, présence de filets dorés). Cette régularité en fait un **marqueur d'appartenance** candidat, que des méthodes computationnelles peuvent espérer détecter et quantifier afin de rattacher un feuillet isolé à l'album dont il est issu.

## Corpus et données

Le corpus rassemble **234 pages** issues de **quatre albums complets**, couvrant l'Iran safavide, l'Inde moghole et la Turquie ottomane, de la première moitié du XVIe siècle à la première moitié du XVIIe.

| Album | Provenance | Cote | N | % | Composition |
|---|---|---|--:|--:|---|
| Bahram Mirza (1544-45) | Iran safavide | TSM H.2154 | 27 | 11 | 22 peintures, 3 calligraphies, 1 dessin, 1 colophon |
| Murad III (1572) | Turquie ottomane | ÖNB Cod. Mixt. 313 | 96 | 39 | 53 calligraphies, 20 peintures, 13 dessins, 2 enluminées, 8 ajouts XIXᵉ |
| Kevorkian (1628-57) | Inde moghole | MMA 55.121.10 / Freer | 81 | 33 | 56 peintures, 41 calligraphies |
| Minto album (1612-40) | Inde moghole | CBL In 07A / V&A IM.A-1925 | 30 | 12 | 22 peintures, 13 dessins, 7 calligraphies, 2 enluminées |
| **Total** | — | — | **234** | **100** | 127 peintures (52 %), 102 calligraphies (42 %), 14 dessins (6 %) |

Les images ont été **téléchargées manuellement** sur les portails de chaque institution de conservation (l'identifiant des fichiers conserve la trace de cette provenance), un *scraping* à grande échelle étant impossible du fait de la dispersion des pages d'un même album entre plusieurs collections.

Les fichiers d'annotation et les tableaux de composition du corpus sont versionnés dans ce dépôt (voir [Organisation du dépôt](#organisation-du-dépôt)). Les images sources elles-mêmes ne sont **pas** redistribuées ici : elles relèvent des conditions de réutilisation propres à chaque institution.

## Objectifs

- Définir une **cible d'annotation** stable, présente sur toutes les pages et discriminante entre albums : le cadre.
- Construire un jeu d'annotation exploitable à partir d'exports Label Studio, en modélisant le cadre comme un **anneau** (contour externe + contour interne) plutôt que comme une zone pleine.
- Entraîner, malgré un corpus d'entraînement réduit, un modèle capable de **généraliser** la localisation du cadre à l'ensemble du corpus et à trois traditions picturales distinctes.
- Apporter une **preuve par l'image** que le cadre constitue un élément structurant et cohérent de la mise en page de l'album.

## Stratégie adoptée

La pipeline suit une progression en trois temps :

1. **Exploration non supervisée par *clustering*** — Les images sont encodées avec **EfficientNet-B7** (pré-entraîné sur le fonds Thierry dans le cadre du projet [ThierryNum-ENC](https://github.com/DeniseAtzori/ThierryNum-ENC), une approche de transfert de domaine), puis regroupées. Les clusters obtenus reflètent davantage la nature de l'œuvre représentée (calligraphie *vs* peinture) que l'appartenance à un album, ce qui **justifie le passage à une approche supervisée ciblée**.
2. **Annotation manuelle ciblée** (Label Studio) — Pour chaque image, deux annotations complémentaires (boîte *image* de l'œuvre, boîte *région* du décor) permettent de calculer par soustraction le cadre proprement dit, réinjecté au format YOLO. **55 images** ont été annotées selon ce protocole.
3. **Généralisation supervisée par détection d'instances** — Deux architectures de la famille **YOLO11 (nano)** sont comparées :
   - `YOLO11n` (détection) : prédit la **boîte rectangulaire** englobant le cadre ;
   - `YOLO11n-seg` (segmentation) : prédit le **masque exact** du cadre (anneau décoratif).

   La géométrie du cadre — un anneau et non une région pleine — est précisément ce que la segmentation d'instances est conçue pour modéliser : c'est **`YOLO11n-seg` qui a été retenu** comme solution principale.

## Difficultés rencontrées

- **Recadrage institutionnel** → les numérisations sont souvent centrées sur l'œuvre, coupant partiellement le cadre. *Solution :* augmentation de données simulant cadrage incomplet et débordements (translation, zoom, mosaïque, occlusions, variations HSV).
- **Géométrie en anneau** non prise en charge nativement par les outils de segmentation. *Solution :* annotation par polygones (contour externe + interne) convertis en masques binaires, le « trou » central étant préservé par la règle de remplissage pair-impair.
- **Petit corpus d'entraînement** (43 images d'entraînement / 11 de validation). *Solution :* variante *nano* à faible coût mémoire + augmentation agressive + jeu de test indépendant exclu dès le dédoublonnage.
- **Double cadre imbriqué** → confusion du modèle, qui ne retient qu'un seul niveau d'encadrement. *Piste :* introduire deux classes distinctes (cadre interne / cadre externe) — voir la conclusion du mémoire.

## Résultats

Les deux modèles ont été évalués sur le **même jeu de test indépendant de 20 folios**, jamais vus à l'entraînement.

| Critère | Détection (`YOLO11n`) | Segmentation (`YOLO11n-seg`) |
|---|--:|--:|
| Box — mAP@50 | 0,870 | **0,912** |
| Box — mAP@50-95 | 0,409 | **0,630** |
| Box — Précision | 0,742 | **0,944** |
| Box — Rappel | **0,950** | 0,841 |
| Masque — mAP@50 | — | 0,159 |
| Masque — mAP@50-95 | — | 0,031 |

À tâche égale (localiser le cadre), la segmentation fait mieux que la détection pure sur l'ensemble des métriques de boîte. Sur l'ensemble du corpus (197 images inférées), une large majorité de folios voient leur cadre correctement localisé et détouré, avec des scores de confiance élevés (souvent 0,98-0,99). Les métriques de masque paraissent modestes : cet écart tient à la sévérité de la métrique IoU appliquée à un objet aussi fin qu'un anneau, alors que le cadre est visuellement bien restitué.

Ces résultats valident la faisabilité de l'approche et confirment la pertinence du passage de la détection de boîtes à la segmentation d'instances pour un objet géométriquement aussi spécifique que le cadre d'album.

## Organisation du dépôt

```
.
├── annotation/                  # Préparation des données d'annotation
│   ├── extraction_cadres_1.ipynb        # Conversion des exports Label Studio,
│   │                                    # calcul du cadre (anneau) par soustraction,
│   │                                    # génération des masques
│   ├── annotations_lb.json              # Export Label Studio brut (entraînement)
│   ├── annotations_enrichies.json       # Annotations enrichies du label « cadre » (train)
│   ├── annotations_test.json            # Export brut du jeu de test
│   └── annotations_enrichies_test.json  # Vérité terrain du jeu de test (image/region)
│
├── explo_clustering/            # Exploration non supervisée
│   ├── muraqqa1.ipynb                   # Clustering EfficientNet-B7 (transfert ThierryNum)
│   └── efficientnet_embeddings.npy      # Embeddings pré-calculés
│
├── yolo11n/                     # Approche par DÉTECTION de boîtes
│   ├── train_cadres.py                  # Entraînement + évaluation + inférence
│   ├── crop_only.py                     # Réutilise best.pt : inférence seule
│   └── resultats_hedy/runs_yolo/
│       ├── cadre_yolo11n/               # Run d'entraînement (poids, courbes, matrices)
│       │   └── weights/best.pt
│       ├── cadre_yolo11n_test/          # Évaluation sur le jeu de test
│       ├── visualisations/              # Prédictions, cas problématiques
│       └── predictions_dataset_album.json
│
├── yolo11n_seg/                 # Approche par SEGMENTATION (retenue)
│   ├── train_cadres_seg.py              # Entraînement segmentation + évaluation + inférence
│   ├── seg_infer.py                     # Réutilise best.pt : inférence seule
│   ├── job.sh                           # Script SLURM (mésocentre Hedy, 1 GPU)
│   └── resultats_seg/
│       ├── cadre_yolo11n_seg/           # Run d'entraînement (poids, courbes box + masque)
│       │   └── weights/best.pt
│       ├── cadre_yolo11n_seg_test/      # Évaluation sur le jeu de test
│       └── predictions_seg.json
│
└── visualisations/              # Tableaux et figures du mémoire
    ├── tableaux.ipynb
    ├── tableaux_memoire.ipynb
    ├── tableau_dataset_1.csv            # Composition du corpus (par œuvre)
    └── tableau_dataset_cadres.csv
```

## Installation et reproduction

### Dépendances

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Entraînement (segmentation, modèle retenu)

Les scripts sont autonomes (ni Colab ni Google Drive) et paramétrés par la variable d'environnement `CADRE_BASE`, qui doit pointer vers un dossier contenant les images et les annotations :

```bash
export CADRE_BASE=/chemin/vers/memoire   # doit contenir images_annotations_lb/,
                                         # dataset_albums/, annotations_enrichies*.json
python yolo11n_seg/train_cadres_seg.py
```

Sur un calculateur SLURM (le mémoire utilise le mésocentre Hedy, 1 GPU / 64 Go / 4 CPU) :

```bash
sbatch yolo11n_seg/job.sh
```

> ⚠️ Les nœuds de calcul étant souvent hors-ligne, pré-télécharger les poids `yolo11n-seg.pt` et exporter `YOLO_OFFLINE=True` (voir `job.sh`).

### Inférence seule (à partir des poids fournis)

```bash
export CADRE_BASE=/chemin/vers/memoire
python yolo11n_seg/seg_infer.py        # masques + predictions_seg.json
# ou, pour la détection :
python yolo11n/crop_only.py            # boîtes + predictions_dataset_album.json
```

Les poids entraînés (`best.pt`) sont fournis dans `resultats_seg/` et `resultats_hedy/` pour rejouer l'inférence sans ré-entraîner.

## Crédits et licence

**Auteur :** Thaïs Raffray — mémoire de master *Humanités numériques et computationnelles*, École nationale des chartes (Université PSL), 2026.

Le modèle EfficientNet-B7 de pré-entraînement provient du projet **[ThierryNum-ENC](https://github.com/DeniseAtzori/ThierryNum-ENC)** (Denise Atzori et Chiara Tedesco, hackathon ENC autour du fonds Thierry / INHA). La détection et la segmentation reposent sur **[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)**.

Le **code** de ce dépôt est distribué sous licence **MIT** (voir [`LICENSE`](LICENSE)). Les **annotations** produites pour ce travail peuvent être réutilisées à des fins de recherche, avec citation. Les **images sources** des albums ne sont pas redistribuées et restent soumises aux conditions de chaque institution de conservation.
