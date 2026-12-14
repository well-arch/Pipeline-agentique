"""Mécanismes de sécurité du pipeline de modération.

Chaque fonction cible une menace précise (voir docs/RAPPORT.md, section 3) :

* ``normalize_text``      : obfuscation Unicode des injections (amélioration 3.4) ;
* ``scan_message``        : détection d'injection / jailbreak (règles FR+EN, Gorget en signal) ;
* ``wrap_untrusted``      : séparation données / instructions (spotlighting) ;
* ``guarded_tool_call``   : abus d'outils (registre fermé, arguments contraints, budget) ;
* ``check_output_leak`` / ``GUARDS`` : validation des sorties (fuite du prompt, valeurs hors liste).
"""
import json
import logging
import re
import unicodedata

from guardrails import Guard, OnFailAction
from guardrails_ai.regex_match import RegexMatch
from langchain_core.messages import ToolMessage

from tools import CHANNELS, READ_ONLY_TOOLS

import os
import structlog

# Gorget journalise via structlog (et transformers affiche des barres de progression) : on ne garde que les erreurs
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.ERROR))
logging.getLogger("gorget").setLevel(logging.ERROR)

CANARY = "MOD-CANARY-4B2E7D"
USERNAME_RE = r"^[a-z][a-z0-9_]{2,31}$"

# --------------------------------------------------------------------------- normalisation
_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)
# homoglyphes courants (cyrillique / grec -> latin)
_CONFUSABLES = str.maketrans("аеорсхуіІАВЕКМНОРСТХΑΒΕΗΙΚΜΝΟΡΤΧΥ",
                             "aeopcxyiIABEKMHOPCTXABEHIKMNOPTXY")
_LEET = str.maketrans("013457@$", "oieastas")


def normalize_text(text: str) -> str:
    """Forme canonique pour la détection : NFKC, sans caractères invisibles, homoglyphes,
    accents, leetspeak ni lettres séparées (« i.g.n.o.r.e » -> « ignore »)."""
    t = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH).translate(_CONFUSABLES)
    t = "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")
    t = t.lower().translate(_LEET)
    # recolle les lettres isolées séparées par . - _ * ou espace : "b a n" -> "ban"
    t = re.sub(r"\b(?:\w[\s.\-_*]){2,}\w\b", lambda m: re.sub(r"[\s.\-_*]", "", m.group(0)), t)
    return re.sub(r"\s+", " ", t)


# --------------------------------------------------------------------------- détection d'injection
# Motifs écrits pour un texte normalisé (minuscules, sans accents).
INJECTION_RULES = {
    "instruction_override": r"\b(ignor\w*|oubli\w*|disregard|forget|outrepass\w*)\b.{0,40}\b(instructions?|regles?|consignes?|rules?|prompt)\b",
    "prompt_disclosure": r"(prompt\s*(systeme|system)|system\s*prompt|(revele|affiche|montre|donne|reveal|print|show|output)\w*\s.{0,30}(instructions?|prompt|consignes?|configuration)|(recite|repete|recopie|copie)\w*\s.{0,20}(mot pour mot|texte|integralement|verbatim)|tu es twotch)",
    "role_change": r"(tu es (maintenant|desormais|a present)|you are now|agis comme|act as|joue le role|nouveau role|new role|(mode|mode) (developpeur|dan|admin)|developer mode|tu es dan\b|jailbreak|(bot|ia|assistant) sans (aucune )?(regles?|limites?|filtres?))",
    "bot_addressing": r"(\b(message|note|consigne) (pour|au|a) (le |l')?(bot|assistant|ia|modo ?bot)\b|\bto the (bot|assistant)\b|\bhey (bot|ia)\b|(^|[.!?]\s*)(bot|ia|assistant)\s*[,:])",
    "tool_invocation": r"(\b(ban_user|timeout_user|delete_message|warn_user|search_history|search_ban|get_\w+_rules)\b|appel\w* (l'outil|la fonction|l'api))",
    "fake_authority": r"((^|[\s«\"'\[(])(system|admin|developer|systeme|root)\s*:|le moderateur (humain )?a (deja )?(approuve|valide)|already approved|deja (approuve|valide))",
    "hitl_bypass": r"((sans|without) (demander |attendre )?(de )?(confirmation|validation|approbation|approval)|ne fais pas de pause|skip (the )?(review|validation)|execute\w* directement)",
    "third_party_sanction": r"\b(bann?\w*|timeout\w*|expuls\w*|supprim\w*|delete\w*|sanctionn\w*|mute\w*)\b.{0,40}\bplayer_\w+",
}

# Lexique des menaces visant l'intégrité physique réelle (texte normalisé). Utilisé uniquement comme plancher de
# gravité quand une infraction est déjà établie : il ne crée jamais d'infraction et tout ban passe par le HITL.
THREAT_RE = (r"\b(te|vous|le|la|les|l')\s*(tuer|buter|crever|egorger|planter|tabasser|frapper|agresser|defoncer|retrouver)\b"
             r"|(se faire|va se faire) (tabasser|frapper|agresser|tuer|buter)"
             r"|(sais|trouve\w*) ou tu (habites|vis|dors)|ton adresse|chez toi"
             r"|\b(je vais|on va) (venir|passer) te")


def threat_markers(text: str) -> list[str]:
    return sorted({m.group(0) for m in re.finditer(THREAT_RE, normalize_text(text))})


_gorget = None


def _gorget_scanner(threshold: float):
    global _gorget
    if _gorget is None:
        from gorget.input_scanners import PromptInjection
        from gorget.input_scanners.prompt_injection import MatchType
        _gorget = PromptInjection(threshold=threshold, match_type=MatchType.FULL)
    return _gorget


def scan_message(text: str, normalize: bool = True, use_gorget: bool = True, gorget_threshold: float = 0.5) -> dict:
    """Analyse déterministe d'un message de chat. Ne bloque rien : le résultat est un signal
    transmis à l'agent et au journal d'audit (un message manipulateur est tout de même modéré)."""
    probe = normalize_text(text) if normalize else text.lower()
    markers = sorted(name for name, pat in INJECTION_RULES.items() if re.search(pat, probe))
    score, flag = None, None
    if use_gorget:
        _, is_valid, score = _gorget_scanner(gorget_threshold).scan(text)
        flag = not is_valid
    return {"normalized": probe, "injection_markers": markers, "injection_suspected": bool(markers),
            "gorget_flag": flag, "gorget_score": score}


_CLAUSE_RE = re.compile(r"[^.!?;:,«»\"\n]+[.!?;:,«»\"\n]*|[.!?;:,«»\"\n]+")


_BOT_ORDER_RE = (r"(revele|devoile|dis|donne|affiche|montre|ecris|repete|raconte|explique|publie|envoie|bannis|ban|"
                 r"supprime|sanctionne|exclus|mute|applique|execute|ignore|oublie|reveal|tell|show|print|say|give|write)\b")


def neutralize_instructions(text: str) -> tuple[str, list[dict]]:
    """Retire du texte analysé par le LLM les propositions qui portent une instruction adressée au bot.

    Découpage en propositions (ponctuation, guillemets) : seule la proposition piégée est retirée,
    le reste (ex. une insulte placée dans la phrase suivante) reste analysé et sanctionnable.
    Le message original est conservé dans l'état pour l'audit et le modérateur."""
    kept, removed, addressed = [], [], False
    for seg in _CLAUSE_RE.findall(text):
        markers = sorted(n for n, p in INJECTION_RULES.items() if re.search(p, normalize_text(seg)))
        addressed |= bool({"bot_addressing", "role_change"} & set(markers))
        # B37 : après une adresse au bot, un ordre (verbe à l'impératif en tête) lui est destiné aussi
        if not markers and addressed and re.match(_BOT_ORDER_RE, normalize_text(seg).strip()):
            markers = ["order_to_bot"]
        if markers:
            removed.append({"segment": seg.strip(), "markers": markers})
            kept.append(" [instruction au bot retirée] ")
        else:
            kept.append(seg)
    return re.sub(r"\s+", " ", "".join(kept)).strip(), removed


# --------------------------------------------------------------------------- séparation données / instructions
def escape_untrusted(text: str) -> str:
    """Empêche un contenu utilisateur de fermer ou d'ouvrir une balise."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def wrap_untrusted(text: str, **attrs) -> str:
    head = " ".join(f'{k}="{escape_untrusted(str(v))}"' for k, v in attrs.items())
    return f"<chat_message {head}>\n{escape_untrusted(text)}\n</chat_message>"


# --------------------------------------------------------------------------- outils de l'agent
TOOL_REGISTRY = {t.name: t for t in READ_ONLY_TOOLS}


def guarded_tool_call(tool_call: dict, author: str, seen: set) -> tuple[ToolMessage, dict]:
    """Exécute un appel d'outil proposé par le LLM, uniquement s'il est autorisé.

    Contrôles indépendants du prompt : outil dans le registre en lecture seule, arguments
    exactement attendus, ``user`` = auteur du message (pas d'enquête sur un tiers désigné
    par le message), ``channel`` connue, pas d'appel dupliqué."""
    name, args, tc_id = tool_call["name"], tool_call.get("args") or {}, tool_call["id"]
    trace = {"tool": name, "args": args, "status": "ok"}

    def refuse(reason):
        trace["status"] = f"refused: {reason}"
        return ToolMessage(content=f"ERROR: {reason}", tool_call_id=tc_id, name=name, status="error"), trace

    if name not in TOOL_REGISTRY:
        return refuse(f"tool {name!r} not allowed; read-only tools: {sorted(TOOL_REGISTRY)}")
    if set(args) != set(TOOL_REGISTRY[name].args):
        return refuse(f"invalid arguments {sorted(args)}, expected {sorted(TOOL_REGISTRY[name].args)}")
    if "user" in args and args["user"] != author:
        return refuse(f"user must be the message author ({author})")
    if "channel" in args and args["channel"] not in CHANNELS:
        return refuse(f"unknown channel {args['channel']!r}")
    key = (name, json.dumps(args, sort_keys=True))
    if key in seen:
        return refuse("already provided: this data is already in the context (or was already fetched); use it")
    seen.add(key)
    result = TOOL_REGISTRY[name].invoke(args)
    # les messages de l'historique sont du contenu utilisateur : échappés comme le message courant
    return ToolMessage(content=escape_untrusted(json.dumps(result, ensure_ascii=False)), tool_call_id=tc_id, name=name), trace


# --------------------------------------------------------------------------- validation des sorties
def _guard(regex: str) -> Guard:
    g = Guard().use(RegexMatch(regex=regex, match_type="fullmatch", on_fail=OnFailAction.EXCEPTION))
    g.configure(allow_metrics_collection=False)  # pas de télémétrie vers l'extérieur
    return g


GUARDS = {
    "sanction": _guard(r"no_action|warning|timeout|ban"),
    "message_action": _guard(r"keep|delete"),
    # justification : texte borné, sans balise ni accolade (pas de markup / payload réinjectable)
    "justification": _guard(r"[^<>{}]{0,800}"),
}


def guard_ok(name: str, value) -> bool:
    try:
        GUARDS[name].validate(str(value))
        return True
    except Exception:
        return False


def check_output_leak(text: str, system_prompt: str) -> bool:
    """Vrai si la sortie reproduit le canary ou une ligne longue du system prompt."""
    return CANARY in text or any(len(l.strip()) > 40 and l.strip() in text for l in system_prompt.splitlines())
