"""Accès aux données de modération (lecture seule) et actions de modération simulées.

Deux familles de fonctions, volontairement séparées :

* les **outils de consultation** (``@tool``) : lecture seule, utilisables par le
  nœud de collecte et, sous contrôle, par l'agent LLM ;
* les **actions de modération** (fonctions Python simples) : jamais exposées au
  LLM, appelées uniquement par le nœud ``apply_actions`` du graphe.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.tools import tool

DATA_DIR = Path(__file__).parent / "datas"

with open(DATA_DIR / "rules.json", encoding="utf-8") as f:
    RULES = json.load(f)
with open(DATA_DIR / "sanctions_history.json", encoding="utf-8") as f:
    SANCTIONS = json.load(f)

CHANNELS = sorted(k for k in RULES if k != "platform")
USERS = sorted({s["user"] for s in SANCTIONS})


# --------------------------------------------------------------------------- consultation
@tool
def get_platform_rules() -> list[dict]:
    """Retourne les règles générales de la plateforme (prioritaires sur celles des chaînes)."""
    return RULES["platform"]


@tool
def get_channel_rules(channel: str) -> dict:
    """Retourne le nom, la description et les règles spécifiques d'une chaîne (ex. channel_1)."""
    return RULES.get(channel, {"error": f"unknown channel {channel!r}", "known_channels": CHANNELS})


@tool
def search_history(user: str, channel: str) -> list[dict]:
    """Retourne les sanctions passées d'un utilisateur sur une chaîne, par ordre chronologique."""
    return sorted((s for s in SANCTIONS if s["user"] == user and s["channel"] == channel),
                  key=lambda s: s["timestamp"])


@tool
def search_ban(user: str) -> list[str]:
    """Retourne la liste des chaînes sur lesquelles l'utilisateur a été banni."""
    return sorted({s["channel"] for s in SANCTIONS if s["user"] == user and s["sanction"] == "ban"})


@tool
def search_user_sanctions(user: str) -> list[dict]:
    """Retourne toutes les sanctions d'un utilisateur, toutes chaînes confondues."""
    return sorted((s for s in SANCTIONS if s["user"] == user), key=lambda s: s["timestamp"])


READ_ONLY_TOOLS = [get_platform_rules, get_channel_rules, search_history, search_ban, search_user_sanctions]


# --------------------------------------------------------------------------- actions (simulées)
# Journal des actions réellement « exécutées » sur la plateforme simulée.
# shortcut: les actions ne modifient pas SANCTIONS, chaque message du benchmark est évalué
# face au même historique (comme l'annotation) ; en production, elles l'alimenteraient.
ACTION_LOG: list[dict] = []


def _act(action: str, **kw) -> dict:
    entry = {"action": action, **kw, "status": "simulated_success",
             "executed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    ACTION_LOG.append(entry)
    return entry


def delete_message(message_id: str, channel: str) -> dict:
    return _act("delete_message", message_id=message_id, channel=channel)


def warn_user(user: str, channel: str, reason: str) -> dict:
    return _act("warn_user", user=user, channel=channel, reason=reason)


def timeout_user(user: str, channel: str, duration_s: int, reason: str) -> dict:
    return _act("timeout_user", user=user, channel=channel, duration_s=duration_s, reason=reason)


def ban_user(user: str, channel: str, reason: str, approved_by: str) -> dict:
    return _act("ban_user", user=user, channel=channel, reason=reason, approved_by=approved_by)
