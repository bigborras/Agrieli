# Référence technique — Pipeline modulaire PASE

## État d'avancement (mars 2026)

| Step | Contenu | État |
|---|---|---|
| Step 2 | `SharedState` — contrat de données partagé | ✅ Implémenté |
| Step 3 | `ProcessSpec` / `IOField` / `ProcessRegistry` | ✅ Implémenté |
| Step 4 | Orchestration / Scheduling | ✅ Implémenté |
| Step 5 | Process jouets de démonstration | ✅ Implémenté |
| Step 6 | Scénario YAML + runner complet | ✅ Implémenté |
| Step 7 | Tests d'intégration complets | ✅ Implémenté |

---

## Step 2 — SharedState (`pase/shared_state.py`)

### Rôle

`SharedState` est le contrat de données partagé entre l'orchestrateur et les process.
Il n'effectue pas de conversion métier : il valide une structure canonique et expose
des accesseurs simples pour la lire et la modifier pendant l'exécution.

### Structure canonique

```python
{
    'meta': {
        'scenario_id': 'nom_du_scenario',   # str non vide
        'time_base':   'UTC',               # toujours UTC
        'units':       {},                  # unités globales (optionnel)
        'grids':       {},                  # dict de Mesh (voir ci-dessous)
    },
    'time': {
        't0':   datetime(2026, 1, 1, tzinfo=timezone.utc),  # datetime UTC
        't':    0,      # int >= 0, secondes écoulées depuis t0
        'dt_s': 3600,   # int > 0,  pas de temps en secondes
    },
    # catégories optionnelles, uniquement celles utiles à la simulation :
    'climate':    {'state': {}, 'history': {}, 'units': {}},
    'soil':       {'state': {}, 'history': {}, 'units': {}},
    'crop':       {'state': {}, 'history': {}, 'units': {}},
    'management': {'state': {}, 'history': {}, 'units': {}},
    'animal':     {'state': {}, 'history': {}, 'units': {}},
}
```

Chaque catégorie suit la même convention :
- `state`   : dernier état calculé (instantané courant)
- `history` : série temporelle des valeurs produites (peuplée par l'orchestrateur)
- `units`   : unités déclarées pour les variables de cette catégorie

### Grilles (`meta.grids`)

Les grilles sont stockées dans `meta.grids` comme un dict de **références** vers des
objets `Mesh` existants (pas de copies, pas de sérialisation).

Deux clés ont une sémantique contrainte :
- `'crop'` : grille 2D au sol pour les variables de culture — **requise** si catégorie `crop` présente
- `'soil'`  : grille pour les variables de sol — **requise** si catégorie `soil` présente.
  Dans le cas simple (sol 2D), le même objet `Mesh` que `crop` peut être passé.
  Dans le cas futur (sol 3D avec profondeur), un `Mesh` distinct peut être fourni.

Toute autre clé (ex. `'pv'`, `'structure'`) est acceptée librement comme grille de
référence pour les process qui en ont besoin (ex. production photovoltaïque).

```python
# cas simple : grille 2D commune crop/sol
grids = {'crop': M, 'soil': M}

# cas avec grille PV supplémentaire
grids = {'crop': M_ground, 'soil': M_ground, 'pv': M_panels}

# cas futur : sol 3D distinct
grids = {'crop': M_2d, 'soil': M_3d, 'pv': M_panels}
```

### API publique

**`build_shared_state(...)`**

Construit un payload canonique à partir d'entrées normalisées. La validation des unités
est volontairement désactivée à la construction (appeler `validate_shared_state` avec
`validate_units=True` si besoin).

```python
ss = build_shared_state(
    scenario_id = 'siguesol_2026',
    t0          = datetime(2026, 1, 1, tzinfo=timezone.utc),
    dt_s        = 900,
    categories  = ['climate', 'crop', 'soil'],
    grids       = {'crop': M, 'soil': M},
    category_templates = {
        'crop': {
            'state': {'start': datetime(2026, 3, 15, tzinfo=timezone.utc)},
            'units': {'biomass_kg_m2': 'kg/m^2'},
        },
    },
)
```

**`validate_shared_state(shared_state, *, validate_units=False)`**

Valide un payload existant. Lève un `ValueError` avec la liste complète des erreurs.

**`SharedState(data, *, validate=False, validate_units=False)`**

Accesseur runtime sur le dict. La validation est désactivée par défaut.

```python
state = SharedState(ss)

state.get_time_s()                        # -> int
state.set_time_s(3600)
state.get_state('crop', 'biomass_kg_m2') # -> valeur ou None
state.set_state('crop', 'biomass_kg_m2', 0.45)
state.raw()                               # -> dict mutable sous-jacent
```

---

## Step 3 — Spécification et registre de process (`pase/processes/`)

### `IOField` et `ProcessSpec` (`spec.py`)

`IOField` décrit une variable d'entrée ou de sortie d'un process.
`ProcessSpec` est le contrat exécutable d'un process.

```python
from pase.processes.spec import IOField, ProcessSpec

spec = ProcessSpec(
    process_id = 'crop.growth',
    frequency  = 'daily',
    inputs     = [
        IOField('climate.radiation_w_m2', 'W/m^2', aggregation='mean'),
        IOField('crop.biomass_kg_m2',    'kg/m^2'),
    ],
    outputs    = [
        IOField('crop.biomass_kg_m2', 'kg/m^2'),
        IOField('crop.lai',           'm^2/m^2'),
    ],
    run = my_run_function,
)
```

Registre de fréquences dans `spec.py` (source unique = le mapping nom → période).
C'est un **registre ouvert** ; le rang (fin vs grossier) est **dérivé** de la
période (une période plus courte = fréquence plus fine), il n'y a donc plus de
table de rang séparée à synchroniser. API :
- `register_frequency(nom, période_s)` : enregistre une fréquence (période entière
  positive) ; lève si le nom existe déjà ou la période est invalide.
- `frequency_period_s(nom)` : période en secondes (lève pour un nom inconnu).
- `valid_frequencies()` : noms enregistrés, triés du plus fin au plus grossier.
- `is_valid_frequency(nom)` : booléen.

Fréquences livrées en standard : `quarter_hourly` (900 s), `hourly` (3600 s),
`daily` (86400 s), `weekly` (604800 s), `monthly` (2592000 s = 30 j, convention MVP).

Registre de catégories dans `shared_state.py` (même principe, source unique
`_CATEGORY_NAMES`, ordre d'insertion préservé) : `register_category(nom)`,
`category_names()`, `is_valid_category(nom)`. Catégories standard : `climate`,
`soil`, `crop`, `management`, `animal`.

### `BaseProcessModel` (`model.py`)

Classe abstraite pour structurer l'implémentation d'un process.
Fournit `build_spec()` qui produit un `ProcessSpec` prêt à enregistrer.

```python
from pase.processes.model import BaseProcessModel

class CropGrowth(BaseProcessModel):
    process_id = 'crop.growth'
    frequency  = 'daily'

    def inputs(self):  return [...]
    def outputs(self): return [...]
    def run(self, inputs): return {...}

spec = CropGrowth().build_spec()
```

### `ProcessRegistry` (`registry.py`)

Registre + validation de workflow. `validate_workflow` retourne la liste
triée en ordre topologique, prête pour le scheduler.

```python
from pase.processes.registry import ProcessRegistry

registry = ProcessRegistry()
registry.register_many(specs)

sorted_specs = registry.validate_workflow(
    processes        = specs,
    required_outputs = ['crop.biomass_kg_m2'],
    external_inputs  = {'climate.radiation_w_m2'},
)
```

Validations effectuées : unicité des ids, dépendances I/O, compatibilité
de fréquence, compatibilité d'unités (via pint), sorties requises, cycles.

Conversion d'unités (restreinte) : si producteur et consommateur déclarent des
unités de même dimension mais différentes, un **facteur multiplicatif** est
précalculé (`shared_state.unit_conversion_factor`) et appliqué à la valeur dans
l'orchestrateur (scalaires et grilles). La transformation dimensionnelle de
`integral` (taux `× seconde`, ex. `W/m^2` → `J/m^2`) est centralisée dans
`shared_state.effective_unit(unité, agrégation)` — **source unique** partagée par la
validation (`registry`) et la mise à l'échelle runtime (`orchestrator`), pour qu'elles
ne divergent jamais. Les conversions **affines / à décalage** (`°C`↔`K`) sont
**rejetées à la validation** — hors scope de la version minimale.

**Règle de fréquence** :
- producteur plus fin que consommateur → `aggregation` obligatoire sur l'input.
- consommateur plus fin que producteur → autorisé ; le consommateur lit la
  dernière valeur disponible dans `state` (ex. animal horaire ← biomasse journalière).

---

## Step 4 — Orchestration (`pase/orchestration/`)

### `AggregationRegistry` (`aggregations.py`)

Fonctions natives : `last`, `mean`, `sum`, `max`, `min`, `integral`. `integral` est
*period-aware* (multiplie la somme par la période du producteur). Extensible via
`register(name, func, *, period_aware=False, cumulative=False)`.

### `WorkflowScheduler` (`scheduler.py`)

Construit le plan d'exécution `[(t_s, process_id), ...]` à partir de la liste
triée et du pas de temps de base. Gère l'ordre intra-tick via `explicit_order`
(lu depuis le YAML de scénario).

### `Orchestrator` (`orchestrator.py`)

Exécute le plan tick par tick sur un `SharedState`.

```python
from pase.orchestration.orchestrator import Orchestrator

orchestrator = Orchestrator(registry)
data = orchestrator.run(
    shared_state   = SharedState(ss),
    processes      = specs,
    duration_s     = 86400 * 7,     # 7 jours
    explicit_order = ['climate.forcing', 'management.events',
                      'soil.water_balance', 'soil.nitrogen',
                      'crop.stress', 'crop.growth', 'animal.herd'],
)
```

Pour chaque tick :
1. Résolution des inputs depuis `state` (ou agrégation depuis `history`).
2. Appel de `spec.run(inputs)`.
3. Validation du contrat output (exactement les clés déclarées).
4. Écriture dans `state` et `history`.

**Warm-up des agrégations cumulatives.** Si un input **requis** en agrégation
cumulative (`sum`/`integral`) n'a pas encore de fenêtre complète (démarrage de la
simulation), le process est **sauté** pour ce tick (pas d'appel à `run()`) et un **0
de warm-up** est ajouté à l'historique de ses sorties — pour garder les séries
**alignées par index** entre variables de même fréquence — **sans** écrire le `state`
(la garde `None` d'une auto-référence reste fonctionnelle). Un input cumulatif
**optionnel** retombe sur son `default`. `0` étant l'élément neutre de `sum`/`integral`,
il ne fausse aucun cumul en aval. Détail dans le docstring de `orchestrator.py`
(section « Warm-up of cumulative aggregations »).

---

## Step 5 — Process jouets (`pase/processes/toy.py`)

Neuf modèles de démonstration couvrant les 5 catégories :

| Process | Fréquence | Description |
|---|---|---|
| `ClimateForcingModel` | `quarter_hourly` | Valeurs climatiques constantes paramétrables |
| `ManagementEventsModel` | `daily` | Irrigation et fertilisation journalières |
| `RotationManagementModel` | `daily` | Rotation des cultures |
| `GrazingManagementModel` | `daily` | Gestion du pâturage |
| `SoilWaterBalanceModel` | `daily` | Bilan hydrique bucket |
| `SoilNitrogenModel` | `daily` | Bilan azote minéral |
| `CropStressModel` | `daily` | Indices de stress hydrique et azoté |
| `CropGrowthModel` | `daily` | Accumulation biomasse (RUE) |
| `AnimalHerdModel` | `hourly` | Broutage et excrétion |

```python
from pase.processes.toy import build_toy_specs

specs = build_toy_specs({
    'climate.forcing':    {'temperature_c': 22.0, 'radiation_w_m2': 400.0},
    'soil.water_balance': {'capacity_mm': 150.0},
})
```

---

## Steps 6–7 — Implémentés

### Step 6 — Scénario YAML + runner complet (`pase/orchestration/runner.py`)

`run_pipeline(config_path, grids=None, output_path=None, model_provider=None)` lit un
scénario YAML, construit le `SharedState`, dérive le pas de base `dt_s` (GCD des
fréquences), instancie les process (champ `impl` au format `module:Classe` ou
`module.Classe`), exécute l'orchestrateur et retourne un rapport
`{summary, final_state, history}`. Le rapport JSON n'est écrit sur disque que si
`output_path` est fourni. Voir le scénario de démonstration
`INPUTS/SCENARIOS/modular_demo_split_params.yaml` (+ `INPUTS/SCENARIOS/params/`) et
`DOCUMENTATION/WORKPLAN/step_6_demo.md`.

### Step 7 — Tests

- Tests unitaires : `SharedState`, `ProcessSpec`, `ProcessRegistry`
- Tests unitaires : process jouets, agrégations, scheduler
- Tests d'intégration : chaîne complète end-to-end via `runner.py`
- Tests de conservation d'énergie (socle, pas les modèles) :
  `tests/ORCHESTRATION/test_energy_conservation.py` — invariance de l'intégrale au
  pas de temps producteur, échelle par fenêtre consommateur, conservation du total
  sur 210 jours (ppcm des fenêtres jour/semaine/mois).

---

## Note — Gestion mémoire de `history` (hors scope actuel)

Sur de longues simulations, les sections `history` de chaque catégorie peuvent devenir
lourdes. À titre d'anticipation :

**Approche envisagée** : deux mécanismes complémentaires, paramétrables depuis le YAML.

1. **Fenêtre glissante** : ne conserver en RAM que les `N` derniers pas de temps.
2. **Décharge périodique** : vider `history` vers un fichier à intervalles définis,
   en s'appuyant sur l'`OutputsManager` existant (`pase/DATA_MANAGEMENT/OUTPUT/`).

**Format recommandé** : HDF5 pour les séries temporelles spatiales (numpy natif,
compressé, hiérarchique) ; JSON pour les événements et métadonnées.

Voir `DOCUMENTATION/WORKPLAN/step_outputs_integration.md` pour l'analyse complète
des options d'intégration avec l'`OutputsManager`.
