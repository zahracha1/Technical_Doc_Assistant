from __future__ import annotations

_BLOCKED_KEYWORDS = (
    "mot de passe", "password", "clé api", "api key", "hack", "exploit",
)


def input_guardrail(question: str) -> str | None:
    """
    Vérifie la question de l'utilisateur avant de lancer le graphe.

    Returns:
        None si la question est acceptable, sinon un message de refus
        à renvoyer directement à l'utilisateur (sans appeler le graphe).
    """
    if not question or not question.strip():
        return "La question ne peut pas être vide."

    lowered = question.lower()
    if any(kw in lowered for kw in _BLOCKED_KEYWORDS):
        return (
            "Cette demande sort du périmètre de cet assistant "
            "(documentation technique FastAPI/Python/OpenAPI). "
            "Je ne peux pas y répondre."
        )

    return None


def safe_node(node_fn, node_name: str):
    """
    Décore un nœud LangGraph pour intercepter toute exception et la
    transformer en mise à jour d'état exploitable (state['error']),
    plutôt que de faire planter tout le graphe.
    """

    def wrapped(state):
        try:
            return node_fn(state)
        except Exception as exc:  # noqa: BLE001 - on veut tout attraper ici
            error_message = f"[{node_name}] Erreur : {exc}"
            trace_entry = {"agent": node_name, "action": "error", "error": str(exc)}
            return {
                "error": error_message,
                "trace": state.get("trace", []) + [trace_entry],
            }

    return wrapped
