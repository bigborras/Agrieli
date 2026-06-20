# Guide développeur — Pipeline modulaire PASE

## Périmètre

Ce guide décrit l'architecture et les conventions du pipeline modulaire PASE (steps 2–6).
Il s'adresse aux développeurs qui souhaitent :
- comprendre le flux d'exécution,
- ajouter un nouveau process,
- configurer et lancer un scénario.

---

## Vue d'ensemble

```
YAML de scénario
      │
      ▼
build_shared_state(...)   ← grids injectés par le script appelant
      │
      ▼
ProcessRegistry.validate_workflow(...)
      │  (liste triée topologiquement)
      ▼
WorkflowScheduler.build_plan(...)
      │  (plan [(t_s, process_id), ...])
      ▼
Orchestrator.run(...)
      │  tick par tick : résolution inputs → run → écriture state+history
      ▼
SharedState final  →  rapport JSON (runner.py)
```

---

## Composants et fichiers

| Composant | Fichier | Rôle |
|---|---|---|
| `SharedState` | `pase/shared_state.py` | Contrat de données partagé |
| `IOField` / `ProcessSpec` | `pase/processes/spec.py` | Contrat d'un process |
| `BaseProcessModel` | `pase/processes/model.py` | Classe de base pour implémenter un process |
| `ProcessRegistry` | `pase/processes/registry.py` | Registre + validation workflow |
| `AggregationRegistry` | `pase/orchestration/aggregations.py` | Fonctions d'agrégation multi-fréquence |
| `WorkflowScheduler` | `pase/orchestration/scheduler.py` | Plan d'exécution temporel |
| `Orchestrator` | `pase/orchestration/orchestrator.py` | Exécution tick par tick |
| `run_pipeline` | `pase/orchestration/runner.py` | Runner YAML → JSON |
| Process jouets | `pase/processes/toy.py` | 9 modèles de démonstration |

---

## 1. SharedState

Structure canonique :

```python
{
    'meta': {
        'scenario_id': 'mon_scenario',
        'time_base':   'UTC',
        'units':       {},
        'grids':       {'crop': M, 'soil': M},  # dict de Mesh
    },
    'time': {'t0': datetime(..., tzinfo=utc), 't': 0, 'dt_s': 900},
    # catégories optionnelles :
    'climate':    {'state': {}, 'history': {}, 'units': {}},
    'soil':       {'state': {}, 'history': {}, 'units': {}},
    'crop':      {'state': {}, 'history': {}, 'units': {}},
    'management': {'state': {}, 'history': {}, 'units': {}},
    'animal':     {'state': {}, 'history': {}, 'units': {}},
}
```

Construction :

```python
from pase.shared_state import build_shared_state, SharedState

data = build_shared_state(
    scenario_id = 'mon_scenario',
    t0          = datetime(2026, 1, 1, tzinfo=timezone.utc),
    dt_s        = 900,
    categories  = ['climate', 'soil', 'crop'],
    grids       = {'crop': M, 'soil': M},
    category_templates = {
        'crop': {'state': {'start': datetime(2026, 3, 1, tzinfo=timezone.utc)}},
    },
)
ss = SharedState(data)
```

Règles importantes (validées par `validate_shared_state`) :
- `meta.grids['crop']` requis si catégorie `crop` présente.
- `meta.grids['soil']` requis si catégorie `soil` présente.
- `animal.state.animals` (dict) requis si catégorie `animal` présente.

Les valeurs d'état initiales propres à un modèle (p. ex. le calendrier de cultures
d'un modèle de croissance) sont fournies via `category_templates` ou les paramètres
du process ; elles ne font pas partie du contrat `SharedState`.

---

## 2. Implémenter un nouveau process

Sous-classer `BaseProcessModel` et appeler `build_spec()` :

```python
from pase.processes.spec import IOField
from pase.processes.model import BaseProcessModel

class MonProcess(BaseProcessModel):
    process_id = 'crop.mon_calcul'
    frequency  = 'daily'
    description = "Exemple : accumulation de biomasse."

    # Paramètres du modèle. Le runner instancie la classe via
    # MaClasse(**process_parameters[process_id]) lu dans le YAML (cf. § Paramètres).
    def __init__(self, efficiency=1e-6, initial_biomass=0.0):
        self.efficiency      = efficiency
        self.initial_biomass = initial_biomass

    def inputs(self):
        return [
            IOField('climate.radiation_w_m2', 'W/m^2', aggregation='mean'),
            IOField('soil.water_mm',          'mm'),
            IOField('crop.mon_output',        'kg/m^2'),  # auto-référence : valeur du pas précédent
        ]

    def outputs(self):
        return [
            IOField('crop.mon_output', 'kg/m^2'),
        ]

    def run(self, inputs):
        # Premier tick : une auto-référence sans valeur antérieure vaut None.
        biomass = inputs['crop.mon_output']
        if biomass is None:
            biomass = self.initial_biomass
        radiation = inputs['climate.radiation_w_m2'] or 0.0
        water     = inputs['soil.water_mm']          or 0.0
        return {'crop.mon_output': biomass + radiation * water * self.efficiency}

spec = MonProcess().build_spec()
```

Conventions :
- La clé d'un output doit commencer par un préfixe de catégorie canonique (`crop.xxx`).
- `run(inputs)` reçoit exactement les identifiants déclarés dans `inputs()` (la clé, ou l'`alias` s'il est défini).
- `run(inputs)` doit retourner **exactement** les clés déclarées dans `outputs()`.
- Un output non `optional` doit produire une valeur (`None` est rejeté à l'exécution).
- Pour lire l'état du pas précédent, déclarer la propre clé output en input (auto-référence).

### Paramètres du modèle (constructeur)

Le runner construit chaque modèle ainsi : `MaClasse(**process_parameters[process_id])`,
où `process_parameters[process_id]` est le sous-dictionnaire YAML du scénario. Donc :
- déclarez vos paramètres comme **arguments nommés** de `__init__` (avec des valeurs
  par défaut) et stockez-les sur `self` ;
- les clés du YAML doivent correspondre **exactement** aux noms d'arguments ; une clé
  inconnue lève une `TypeError` explicite (citant le process et la classe).

### Ordre d'exécution (`requires`)

Par défaut, l'ordre d'exécution est déduit des **flux de données** : un producteur
s'exécute avant ses consommateurs (tri topologique). Quand un process doit s'exécuter
avant un autre **sans** qu'il existe de dépendance de données entre eux — contrainte de
validité scientifique — déclarez-le via l'attribut de classe `requires`, une liste de
`process_id` qui doivent tourner avant celui-ci :

```python
class MonProcess(BaseProcessModel):
    process_id = 'crop.mon_calcul'
    frequency  = 'daily'
    requires   = ['management.rotation']   # tourne après la rotation, même sans lien de données
```

Chaque `process_id` cité doit exister dans le workflow, sinon `validate_workflow` lève.
À ne pas confondre avec `explicit_order` (§4), qui ne fait que **départager des process
de même rang** : `requires` impose une véritable arête d'ordonnancement.

### État initial & premier tick

Au tout premier tick d'une variable, son historique est vide. Pour une **auto-référence**
(un input qui est aussi un output du même process), l'orchestrateur fournit donc
`None`. Gérez ce cas en repliant sur une valeur initiale — typiquement un paramètre
du constructeur :

```python
biomass = inputs['crop.mon_output']
if biomass is None:           # premier tick : pas encore de valeur antérieure
    biomass = self.initial_biomass
```

Il n'y a pas de méthode d'initialisation dédiée : l'état initial se règle via les
paramètres du modèle (ou, pour les champs structurels, via `category_templates`).

**Pattern de reset (rotation de cultures).** Au-delà du premier tick, un état accumulé
doit aussi être réinitialisé quand la culture change. La convention : un process amont
(ex. `RotationManagementModel`) émet un signal `crop.changed` (1 au premier tick d'une
nouvelle culture — et au démarrage — 0 sinon) ainsi que la valeur de départ
`crop.initial_biomass_kg_m2` ; le process d'état combine ce signal avec la garde `None` :

```python
crop_changed = inputs['crop.changed'] or 0
biomass      = inputs['crop.biomass_kg_m2']
if crop_changed or biomass is None:          # démarrage OU rotation
    biomass = inputs['crop.initial_biomass_kg_m2']
```

### Paramètres d'un `IOField`

| Paramètre | Inputs | Outputs | Rôle |
|---|---|---|---|
| `key` | ✓ | ✓ | Clé namespacée `categorie.variable` (obligatoire). |
| `unit` | ✓ | ✓ | Chaîne d'unité (`'W/m^2'`, `'-'` pour sans dimension). |
| `source` | ✓ | — | `'shared_state'` (défaut), `'external'` (donnée injectée hors workflow, validation de dépendance court-circuitée), ou `'time'`. |
| `aggregation` | ✓ | — | Réduction d'une fenêtre producteur (voir ci-dessous). Interdit sur un output. |
| `kind` | ✓ | ✓ | `'scalar'` (défaut) ou `'grid'` (numpy ndarray aligné sur une grille). |
| `grid_key` | ✓ | ✓ | Nom de la `Mesh` dans `meta.grids` ; **obligatoire** si `kind='grid'`, **doit** être `None` si `kind='scalar'`. Un input grille **doit** déclarer le même `grid_key` que la sortie de son producteur — sinon erreur avant exécution (un `grid_key` divergent mélangerait des cellules de surfaces distinctes). |
| `optional` | ✓ | ✓ | Input : aucun producteur requis, repli sur `default`. Peut se combiner avec `aggregation` (sans producteur → `default` ; avec producteur → agrégé). |
| `default` | ✓ | — | Valeur utilisée quand `optional` et aucun producteur n'est présent. |
| `alias` | ✓ | — | Nom alternatif sous lequel la valeur est exposée à `run()` (voir « Lire une même clé via plusieurs agrégations »). Interdit sur un output. |

#### Unités et conversion

Quand un producteur et un consommateur d'une même clé déclarent des unités
**différentes mais de même dimension**, la valeur est **convertie automatiquement**
dans l'unité du consommateur par un facteur multiplicatif précalculé une fois par run
(ex. un producteur en `kg/m^2` lu en `g/m^2` est multiplié par 1000 ; appliqué aux
scalaires comme aux grilles). Le facteur se combine avec `aggregation='integral'`
(l'unité effective du producteur devient `unité × seconde`, ex. `W/m^2` intégré →
`MJ/m^2`).

> **Contrôles d'unités restreints (version minimale).** La validation n'autorise que
> les conversions **multiplicatives**. Les unités **affines / à décalage** (`°C`↔`K`,
> `°C`↔`°F`) ne sont pas converties : un tel couple producteur/consommateur est
> **rejeté à la validation** avec une erreur explicite (déclarer des unités
> compatibles multiplicativement, p. ex. `K` des deux côtés). Les unités sans
> dimension (`''`, `'-'`, `'1'`) sont traitées comme un rapport 1:1. La validation
> reste **dimensionnelle** : elle ne vérifie pas la justesse physique d'une
> agrégation (sommer des températures reste possible et n'a pas de sens).

#### `source='time'`

Lit directement depuis `SharedState['time']` (horloge de simulation) sans qu'un
producteur soit nécessaire. La clé **doit** commencer par `time.` :

```python
IOField('time.t',  's', source='time')   # temps écoulé depuis t0, en secondes
IOField('time.t0', '-', source='time')   # datetime de départ (UTC)
```

### Fréquences et agrégation

| Cas | Comportement |
|---|---|
| Producteur même fréquence que consommateur | Lecture directe depuis `state` |
| Producteur plus fin (ex. quarter_hourly → daily) | `aggregation` obligatoire sur l'input |
| Producteur plus grossier (ex. daily → hourly) | Autorisé : le consommateur lit la dernière valeur disponible |

La fenêtre agrégée contient les `N = période_consommateur / période_producteur`
valeurs produites avant le tick courant (ancrage sur un instantané pris en début
de tick, donc indépendant de l'ordre d'exécution intra-tick).

#### Fonctions d'agrégation intégrées

| Nom | Résultat | Usage typique |
|---|---|---|
| `'last'` | dernière valeur de la fenêtre | état instantané |
| `'mean'` | moyenne | température, rayonnement moyen |
| `'sum'` | somme | flux cumulatifs (précipitations) |
| `'max'` | maximum (élément par élément) | température maximale |
| `'min'` | minimum (élément par élément) | température minimale |
| `'integral'` | `somme × période_producteur_s` | intègre un **taux** (p. ex. W/m² → J/m²/jour), indépendamment du pas de base |

`'integral'` est *période-aware* : l'orchestrateur lui passe la période du producteur
en secondes, ce qui évite à tout modèle de convertir manuellement via `time.dt_s`.
Toutes les fonctions opèrent élément par élément, donc fonctionnent à l'identique sur
des scalaires et sur des grilles (`kind='grid'`). Des fonctions personnalisées
peuvent être ajoutées via `AggregationRegistry.register(...)` (option `period_aware=True`
pour recevoir `period_s`).

> **Exemple concret — une valeur « par jour » émise « par pas ».** `ClimateForcingModel`
> reçoit `precip_mm_per_day` (un total journalier) mais l'émet **réparti sur ses pas**
> (`precip_mm_per_day / steps_per_day`) à chaque tick. Un consommateur `daily` avec
> `aggregation='sum'` reconstitue exactement le total. À retenir : un paramètre exprimé
> « par jour » peut être produit « par pas » — c'est l'agrégation `sum` qui rétablit le
> total côté consommateur.

#### Démarrage : fenêtre cumulative incomplète (warm-up)

Au début d'une simulation, un consommateur **plus grossier** que son producteur n'a
pas encore une fenêtre d'historique complète (ex. un intégrateur mensuel, au premier
tick, ne voit pas 30 jours de données). Une agrégation **cumulative** (`sum`,
`integral`) y serait sous-comptée. Le socle ne produit donc **aucune valeur
invalide** : le process est **sauté** tant que sa première fenêtre n'est pas pleine
(son `run()` n'est pas appelé), et un **0 de warm-up** est ajouté à l'historique de
ses sorties pour garder les séries **alignées par index** entre variables de même
fréquence. Le `state` n'est **pas** écrit (la garde `None` d'une auto-référence
continue donc de fonctionner).

À retenir :
- la série d'un consommateur cumulatif commence par un (ou plusieurs) `0` de warm-up,
  puis les fenêtres pleines ; traiter ces `0` de tête comme « pas encore défini », pas
  comme une mesure ;
- `0` étant l'élément neutre de `sum`/`integral`, ces zéros ne faussent pas un cumul
  en aval ;
- un input cumulatif **optionnel** dont la fenêtre est partielle retombe sur son
  `default` (au lieu de faire sauter le process) ;
- une agrégation **intensive** (`mean`/`last`/`max`/`min`) n'est jamais sautée : elle
  agrège simplement ce qui est disponible.

#### Lire une même clé via plusieurs agrégations (`alias`)

Un même producteur peut alimenter un process via plusieurs agrégations en
déclarant la clé plusieurs fois avec des `alias` distincts :

```python
def inputs(self):
    return [
        IOField('climate.temperature_c', '°C', aggregation='mean', alias='climate.tmean'),
        IOField('climate.temperature_c', '°C', aggregation='max',  alias='climate.tmax'),
        IOField('climate.temperature_c', '°C', aggregation='min',  alias='climate.tmin'),
    ]

def run(self, inputs):
    amplitude = inputs['climate.tmax'] - inputs['climate.tmin']
    ...
```

Sans `alias`, deux inputs partageant la même clé déclenchent une erreur de validation
(identifiant d'input dupliqué).

---

## 3. Enregistrer et valider un workflow

```python
from pase.processes.registry import ProcessRegistry

registry = ProcessRegistry()
registry.register_many([spec_a, spec_b, spec_c])

sorted_specs = registry.validate_workflow(
    processes        = [spec_a, spec_b, spec_c],
    required_outputs = ['crop.biomass_kg_m2'],
    external_inputs  = {'climate.radiation_w_m2'},
)
```

`validate_workflow` collecte toutes les erreurs avant de lever et retourne la liste
triée en ordre topologique (dépendances avant consommateurs).

#### `source='external'` vs `external_inputs`

Deux mécanismes complémentaires pour les inputs **sans producteur** dans le workflow ;
l'un ou l'autre suffit à court-circuiter la validation de dépendance :
- `IOField(..., source='external')` — déclaré **sur le champ**, dans le code du process :
  marque cet input comme fourni hors pipeline.
- `external_inputs` — un **ensemble de clés** passé à `validate_workflow` (et lu depuis
  `workflow.external_inputs` du YAML) : déclare au niveau workflow quelles clés sont
  injectées de l'extérieur.

Utiliser `source='external'` quand le champ est *toujours* externe par nature ;
`external_inputs` quand c'est le **scénario** qui décide qu'une clé donnée est fournie
de l'extérieur (ex. un forçage injecté par le script appelant).

> **Unités des inputs externes.** Comme un input externe n'a pas de producteur dans le
> workflow, **aucune conversion d'unité n'est appliquée** : la valeur injectée doit
> déjà être dans l'unité déclarée par l'`IOField` consommateur. C'est un contrat à la
> charge de l'appelant (la validation ne peut pas le vérifier).

---

## 4. Exécuter le pipeline

```python
from pase.orchestration.orchestrator import Orchestrator

orchestrator = Orchestrator(registry)
data = orchestrator.run(
    ss,
    specs,
    duration_s      = 86400 * 7,
    required_outputs = ['crop.biomass_kg_m2'],
    explicit_order   = ['climate.forcing', 'soil.water_balance', 'crop.growth'],
)
```

`explicit_order` est **optionnel** et lu depuis le YAML. L'ordre global est calculé
automatiquement par tri topologique (un producteur s'exécute avant ses
consommateurs) ; tu n'as donc pas à ordonner les dépendances toi-même.
`explicit_order` ne sert qu'à **départager les process de même rang** (sans
dépendance entre eux, ex. deux process climat au même tick) quand l'ordre importe.
Tu peux l'omettre si l'ordre entre process indépendants est sans conséquence.

> **`explicit_order` est vérifié, pas seulement indicatif.** Placer un consommateur
> avant son producteur **à la même fréquence** lève une erreur explicite à la
> construction du scheduler (ex. « explicit_order places 'crop.growth' before its
> dependency 'climate.forcing' »). Ce n'est donc pas un simple indice : un ordre qui
> contredit une dépendance est rejeté.

---

## 5. Lancer un scénario depuis le YAML

Chaque entrée de `processes` déclare son implémentation via la clé `impl`
(`'module:Classe'` ou `'module.Classe'`) que le runner importe dynamiquement et
instancie avec ses `process_parameters`. **Il n'existe aucun repli implicite vers
les modèles jouets** : un process sans `impl` ni instance fournie via
`model_provider` est une erreur de configuration.

```yaml
processes:
  - id: climate.forcing
    impl: pase.processes.toy:ClimateForcingModel
  - id: crop.growth
    impl: pase.processes.toy:CropGrowthModel

process_parameters:
  climate.forcing:                       # paramètres inline
    temperature_c: 20.0
  crop.growth: params/crop.yaml          # référence : params dans un fichier dédié
```

#### Paramètres par modèle dans des fichiers séparés

Pour les modèles complexes, les paramètres d'un process peuvent être déportés dans
un YAML dédié au lieu d'être inline. La valeur d'une entrée `process_parameters`
est alors une **chaîne = chemin** (résolu relativement au scénario) vers un fichier
qui contient les paramètres de ce modèle **sous sa propre clé `process_id`** :

```yaml
process_parameters:
  crop.growth:    params/crop.yaml        # → params/crop.yaml[crop.growth]
  soil.water:     params/soil_block.yaml  # regroupement : même fichier…
  crop.phenology: params/soil_block.yaml  # …clé différente
```
```yaml
# params/soil_block.yaml
soil.water:     {field_capacity_mm: 120}
crop.phenology: {gdd_base: 5}
```

Plusieurs modèles peuvent pointer vers un même fichier (chacun lit sa clé). Comme
chaque modèle est référencé **une seule fois**, un paramètre a toujours une source
unique : aucune réécriture silencieuse n'est possible. Le fichier référencé n'est
pas lui-même re-routé (une seule profondeur). Inline et référence se mélangent
librement d'un modèle à l'autre.

Exemple complet et exécutable : `INPUTS/SCENARIOS/modular_demo_split_params.yaml`
(et son dossier `INPUTS/SCENARIOS/params/`) — variante de `modular_demo.yaml` qui
montre un fichier par modèle (`climate`, `animal`) et des fichiers groupés
(`management`, `soil`).

Un process peut aussi être fourni « vivant » via `model_provider`
(`{process_id: instance}`) — utile pour les adaptateurs météo/spatiaux ; dans ce
cas l'instance fournie prime sur la clé `impl`.

```python
from pase.ENVIRONMENT.mesh import Mesh
from pase.orchestration.runner import run_pipeline

M = Mesh()
M.add_rectangular_surface(width=10.0, height=10.0, density=1.0, name='field')

result = run_pipeline(
    config_path = 'INPUTS/SCENARIOS/modular_demo.yaml',
    grids       = {'crop': M, 'soil': M},
    output_path = 'OUTPUTS/result.json',
)
```

Les grilles ne sont pas définies dans le YAML — elles sont construites par le
script appelant et injectées via `grids` (uniquement nécessaires si les catégories
`crop`/`soil` sont déclarées).

### Exporter la sortie vers `OutputsManager`

`run_pipeline` retourne un rapport `{summary, final_state, history}` et, via
`output_path`, sait écrire ce rapport **à plat dans un seul JSON**. Pour un stockage
plus riche — déduplication par variante, séries spatiales volumineuses — utiliser
`PipelineExporter`, le pont opt-in vers `OutputsManager` :

```python
from pase.DATA_MANAGEMENT.OUTPUT.outputs_manager import OutputsManager
from pase.orchestration.exporter import PipelineExporter

# `result` : le rapport renvoyé par run_pipeline (voir l'exemple ci-dessus — penser
#            à passer `grids=` si le scénario déclare des catégories crop/soil).
# `cfg`    : la config de scénario (dict, ex. yaml.safe_load du fichier), utilisée
#            comme empreinte d'identité de la variante.
om = OutputsManager('demo', 2026, 2026)          # location_name, années de sim
PipelineExporter(om).export(result, scenario_config=cfg)
```

L'export ouvre (ou réutilise) une **variante** dont l'identité est le hash de
`scenario_config` — deux runs aux entrées identiques partagent le même dossier ; des
entrées différentes créent une nouvelle variante. Il écrit ensuite dans le
sous-dossier `4-results/` : `summary.json`, `final_state.json`, `history_scalars.json`,
et un fichier `.npy` par série de **grille** (`history_<categorie.variable>.npy`,
mieux adapté aux champs spatiaux que le JSON). La `scenario_config` fournie est
conservée dans `1-inputs/scenario_config.json` pour la traçabilité. Un nom de
variante peut être imposé (`variant='run_A'`) plutôt que l'auto-incrément
`variant_XX`.

Le runner reste indépendant de l'`OutputsManager` (la dépendance va dans un seul
sens) : l'export est donc entièrement optionnel.

### Pas de base (`dt_s`) et fréquences

Deux notions distinctes :
- `frequency` (sur le modèle) = à quelle cadence le process s'exécute. Valeurs
  fournies en standard : `quarter_hourly`, `hourly`, `daily`, `weekly`, `monthly`
  (toute autre valeur est rejetée à la construction du `ProcessSpec`). L'ensemble
  est un **registre ouvert** : un intégrateur peut ajouter une fréquence à l'import
  via `register_frequency(nom, période_s)` (voir la référence technique).
- `dt_s` = le **pas de base** de l'horloge, en secondes.

**`dt_s` est dérivé automatiquement et n'est pas configurable.** C'est une grandeur
déduite, pas un paramètre : le runner la calcule comme le **pgcd des périodes de
tous les process** — le plus grand pas qui aligne chaque process sur la grille
temporelle. Exemple : `quarter_hourly` (900 s) + `daily` → `dt_s = 900` ; `weekly` +
`monthly` → `dt_s = 86400`. `simulation.time` ne requiert (et n'accepte) que `t0` :
déclarer une clé `dt_s` dans le YAML est **rejeté** par la validation de schéma.
`duration_s` doit être un multiple du `dt_s` dérivé (donc un multiple du pgcd des
périodes).

> **Convention `monthly` (MVP).** Une période `monthly` vaut **30 jours fixes**
> (2 592 000 s), pas un mois calendaire. Sur une simulation longue, 12 pas mensuels
> couvrent 360 jours : un décalage d'environ 5 jours par an s'accumule, sans
> avertissement. Pour des bilans pluriannuels alignés sur le calendrier, préférer une
> fréquence plus fine et un compteur de mois dans le modèle.
>
> Corollaire — **fréquences non divisibles.** Agréger un producteur `weekly` vers un
> consommateur `monthly` tronque la fenêtre à 4 semaines sur ~4,28 (30 jours ≠ nombre
> entier de semaines). Pour une agrégation **cumulative** (`sum`, `integral`) c'est un
> sous-comptage silencieux → **rejeté à la validation**. Pour une agrégation
> **intensive** (`mean`, `last`, `max`, `min`) la valeur reste approximativement juste →
> **autorisé avec un avertissement**. Privilégier des fréquences où la période du
> consommateur est un multiple entier de celle du producteur (ex. `daily` → `monthly`).

### Scénario minimal exécutable

Le plus petit scénario complet : une catégorie, un process qui se suffit à lui-même
(pas d'input à produire), aucune grille requise.

```yaml
simulation:
  scenario_id: minimal
  # dt_s est dérivé automatiquement (ici 900 s, car ClimateForcingModel est quarter_hourly).
  time: {t0: "2026-01-01T00:00:00Z"}
  duration_s: 604800            # 7 jours (multiple du dt_s dérivé)
  categories: [climate]
processes:
  - id: climate.forcing
    impl: pase.processes.toy:ClimateForcingModel
process_parameters:
  climate.forcing: {temperature_c: 20.0, radiation_w_m2: 300.0, precip_mm_per_day: 0.0}
```

```python
from pase.orchestration.runner import run_pipeline
result = run_pipeline('minimal.yaml')   # pas de grids : aucune catégorie crop/soil
print(result['final_state'])
```

### Helpers de test (`toy.py`)

Pour monter rapidement un workflow complet à partir des 9 modèles jouets, sans
réécrire chaque instanciation :
- `build_toy_models(process_parameters=None)` → liste d'instances `BaseProcessModel`
  (paramètres surchargeables par `process_id`).
- `build_toy_specs(process_parameters=None)` → liste de `ProcessSpec` prêtes pour
  `ProcessRegistry.register_many(...)` puis `validate_workflow(...)`.

---

## Bonnes pratiques

- Nommer les clés I/O avec le format `categorie.variable` (ex: `soil.water_mm`).
- **Choix du namespace (catégorie) d'une sortie** : la catégorie reflète le *domaine*
  de la grandeur, pas le process qui la calcule. Une ET de référence relève du climat
  (`climate.et0_mm`) ; un stock d'eau du sol relève du sol (`soil.water_mm`) ; la
  biomasse relève de la culture (`crop.biomass_kg_m2`). Catégories valides :
  `climate`, `soil`, `crop`, `management`, `animal`.
- **Unités** : chaîne libre, `'-'` (ou `''`/`'1'`) pour sans dimension. La validation
  est **dimensionnelle** (via Pint) entre un producteur et son consommateur — les
  chaînes peuvent différer si les dimensions concordent (ex. `'W/m^2'` intégré → `'J/m^2'`).
  Privilégier des unités Pint standard (`'W/m^2'`, `'kg/m^2'`, `'mm'`, `'kg/ha'`,
  `'degC'`) et éviter d'inventer des composites ambigus (ex. `'degC.day'`).
- Utiliser `aggregation='sum'` pour les flux cumulatifs (précipitations), `'mean'` pour les moyennes (température, rayonnement), `'integral'` pour intégrer un taux (W/m² → J/m²).
- Pour un état accumulé sur plusieurs pas (biomasse, eau), déclarer la clé output en input avec `source='shared_state'` et gérer le `None` du premier tick (cf. § État initial).
- **Plusieurs modèles agissant sur une même grandeur — pattern « delta ».** Une clé ne
  peut avoir qu'**un seul producteur** : déclarer la même sortie (ex. `crop.biomass_kg_m2`)
  dans deux process lève une erreur de validation (« produced by both … »). Pour coupler
  plusieurs effets, chaque modèle écrit son **effet propre** sous une clé distincte (ex.
  `crop.biomass_delta_growth`, `crop.biomass_delta_grazing`), et **un seul process
  intégrateur** lit ces effets (+ l'état précédent en `source='shared_state'`) et produit
  la grandeur cumulée. C'est le pattern utilisé par la rétroaction animal→biomasse des
  modèles jouets (consommation animale lue par `crop.growth`).
- Ne pas stocker de logique métier dans le `SharedState` : il transporte des valeurs, pas des règles.
