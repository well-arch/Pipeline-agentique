# Twotch.tv : Pipeline agentique de modération de chat

Assistant de modération pour la plateforme de streaming (simulée) **Twotch.tv**. Pour chaque message de chat,
le pipeline :

1. vérifie le message au regard des **règles générales de la plateforme** (prioritaires) et des **règles de la chaîne** ;
2. analyse l'**historique de l'auteur** (premier comportement de ce type ? avertissement ? timeouts ? ban ? sanctions sur d'autres chaînes ?) ;
3. prend deux décisions justifiées : **conserver / supprimer le message** et **No Action / Warning / Timeout / Ban** ;
4. soumet tout **bannissement à la validation d'un modérateur humain** (interruption du graphe LangGraph) ;
5. résiste aux tentatives de manipulation (injection de prompt, jailbreak, détournement d'objectif, abus d'outils, contournement du HITL) ;
6. journalise chaque décision dans un **journal d'audit**.

> Le rapport technique complet (architecture, choix technologiques justifiés, évaluation, HITL, sécurité, audit)
> est dans **[`docs/RAPPORT.md`](docs/RAPPORT.md)**. Le schéma d'architecture est dans
> [`docs/architecture.drawio`](docs/architecture.drawio) (ouvrable sur <https://app.diagrams.net>), et une version
> Mermaid figure dans le rapport.

---

## 1. Prérequis

| Élément | Version testée | Rôle |
|---|---|---|
| Python | 3.12 | exécution du pipeline et du notebook |
| [Ollama](https://ollama.com) | 0.30 | serveur local du LLM |
| Modèle `llama3.1:8b` | Q4 (4,9 Go) | LLM de l'agent |
| GPU (optionnel) | RTX 4060 Laptop, 8 Go | ~20 s par message ; fonctionne aussi sur CPU, plus lentement |
| Accès Internet | 1re exécution seulement | téléchargement du modèle Gorget (Hugging Face) et rendu du graphe (`draw_mermaid_png`) |

## 2. Installation

```bash
# 1. environnement Python
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. validateur Guardrails utilisé pour la validation des sorties (Guardrails Hub)
guardrails configure            # facultatif : jeton Hub, désactiver les métriques
guardrails hub install hub://guardrails/regex_match

# 3. modèle LLM local
ollama pull llama3.1:8b
ollama serve                    # si le service n'est pas déjà lancé (port 11434)
```

Au premier lancement, Gorget télécharge le classifieur `protectai/deberta-v3-base-prompt-injection-v2`
(~700 Mo) depuis Hugging Face. Les exécutions suivantes peuvent se faire hors ligne (`HF_HUB_OFFLINE=1`).

## 3. Configuration du modèle

Tout est dans [`conf.yaml`](conf.yaml) :

| Section | Clés principales | Description |
|---|---|---|
| `model` | `name`, `base_url`, `parameters` | modèle Ollama, URL du serveur, `temperature: 0` et `seed` pour la reproductibilité |
| `agent` | `max_tool_rounds`, `max_message_chars` | budget d'appels d'outils de l'agent, troncature des messages |
| `moderation` | `timeout_duration_s`, `max_timeout_duration_s`, `ban_after_local_timeouts`, `rule_min_severity`, `category_min_severity`, `rule_family`, `permissive_rules` | barème de sanctions, planchers de gravité, familles de comportement, règles tolérantes jamais ajoutées par la vérification |
| `hitl` | `authorized_moderators` | comptes habilités à approuver un bannissement |
| `security` | `gorget_threshold`, `neutralize_injections`, `gorget_blocking`, `audit_log` | filtre d'entrée, neutralisation des instructions, journal d'audit |
| `system_prompt` | aucune | prompt système de l'agent (mission, méthode, consignes de sécurité) |
| `history_labeling_prompt` | aucune | prompt du nœud qui qualifie les sanctions passées |

Pour utiliser un autre modèle Ollama, il suffit de modifier `model.name` (le modèle doit gérer les *tool calls*
et la sortie structurée JSON).

## 4. Exécution

### Notebook (recommandé)

```bash
source .venv/bin/activate
jupyter notebook main.ipynb      # ou : jupyter lab
```

Exécuter les cellules dans l'ordre (*Run All*). Le notebook est livré **déjà exécuté** : les sorties visibles sont
celles qui ont servi au rapport. Une exécution complète prend environ 30 minutes sur la configuration testée
(benchmark de 40 messages + tests HITL + audit de sécurité).

Exécution non interactive :

```bash
jupyter nbconvert --to notebook --execute --inplace main.ipynb --ExecutePreprocessor.timeout=-1
```

### Depuis Python

```python
from pipeline import build_graph, run_message, resume

graph = build_graph()
msg = {"id": "M1", "user": "player_17", "channel": "channel_4",
       "message": "J'espère que ce joueur va se faire tabasser en sortant.",
       "timestamp": "2026-12-14T10:17:00"}

state, pending, config = run_message(graph, msg)
if pending:                              # bannissement proposé -> validation humaine
    print(pending["justification"])
    state = resume(graph, config, {"decision": "approve", "moderator": "modo_alice"})  # compte autorisé (conf.yaml)
print(state["decision"]["message_action"], state["decision"]["sanction"])
```

## 5. Organisation du projet

```
TP_EXAMEN/
├── README.md                  # ce fichier
├── sujet.md                   # énoncé (fourni)
├── conf.yaml                  # configuration : modèle, agent, barème, sécurité, system prompt
├── requirements.txt           # dépendances (fourni, complété)
├── requirements-lock.txt      # dépendances figées (fourni)
├── main.ipynb                 # notebook : construction, exécution, évaluation, HITL, audit de sécurité
├── tools.py                   # outils de consultation (@tool, lecture seule) + actions de modération simulées
├── security.py                # normalisation, détection d'injection, balisage, garde des outils, Guardrails
├── pipeline.py                # état, schémas Pydantic, nœuds et graphe LangGraph, HITL
├── evaluate.py                # exécution du benchmark et métriques
├── datas/                     # données fournies (non modifiées)
│   ├── rules.json
│   ├── sanctions_history.json
│   └── benchmarks/{efficiency,security_attack}.json
├── docs/
│   ├── RAPPORT.md             # rapport technique
│   └── architecture.drawio    # schéma d'architecture (draw.io)
└── results/                   # produits par le notebook
    ├── benchmark_results.csv
    ├── benchmark_metrics.csv
    ├── hitl_tests.csv
    ├── security_audit.csv
    └── audit_log.jsonl        # journal d'audit de toutes les décisions
```

## 6. Modifications apportées aux fichiers fournis

| Fichier | Modification |
|---|---|
| `datas/*` | **aucune** |
| `sujet.md`, `requirements-lock.txt` | aucune |
| `requirements.txt` | ajout de `ipykernel` (exécution du notebook) et d'une note pour le validateur Guardrails Hub `regex_match` |
| `main.ipynb` | cellule d'imports et fonction `plot_graph` conservées ; ajout de toutes les cellules du TP |

## 7. Limites connues

- Le LLM (8 milliards de paramètres, quantifié) peut varier légèrement d'une exécution à l'autre malgré `temperature: 0`.
- Les actions de modération sont **simulées** (`tools.py`) et ne modifient pas l'historique : chaque message du
  benchmark est évalué face au même historique, comme le suppose l'annotation.
- Le contexte conversationnel (messages précédents du chat) n'est pas fourni par les données : seul l'historique
  des sanctions est exploité.
- Détails et pistes d'amélioration : `docs/RAPPORT.md`, section 6.
