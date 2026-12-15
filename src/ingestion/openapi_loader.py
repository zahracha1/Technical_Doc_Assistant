
import json
import yaml
from pathlib import Path


def load_openapi(file_path: str, document_id: str) -> dict:
    """
    Charge une spécification OpenAPI YAML ou JSON.
    Extrait les endpoints et construit un texte
    exploitable par le moteur de recherche.
    """

    path = Path(file_path)

    # Lecture du fichier
    if path.suffix.lower() in [".yaml", ".yml"]:
        with open(path, "r", encoding="utf-8") as file:
            api_data = yaml.safe_load(file)

    elif path.suffix.lower() == ".json":
        with open(path, "r", encoding="utf-8") as file:
            api_data = json.load(file)

    else:
        raise ValueError("Format OpenAPI non supporté")

    if not isinstance(api_data, dict):
        raise ValueError("Le fichier OpenAPI est invalide")

    info = api_data.get("info", {})
    endpoints = []

    # Extraction des endpoints
    for route, methods in api_data.get("paths", {}).items():

        if not isinstance(methods, dict):
            continue

        for method, details in methods.items():

            if method.lower() not in {
                "get", "post", "put",
                "patch", "delete", "options", "head"
            }:
                continue

            if not isinstance(details, dict):
                continue

            endpoint = {
                "path": route,
                "method": method.upper(),
                "summary": details.get("summary", ""),
                "operation_id": details.get("operationId", ""),
                "parameters": details.get("parameters", []),
                "request_body": details.get("requestBody", {}),
                "responses": details.get("responses", {})
            }

            endpoints.append(endpoint)

    # Construction du texte destiné à la recherche
    text_content = []

    text_content.append(
        f"API: {info.get('title', path.stem)}"
    )

    text_content.append(
        f"Version: {info.get('version', '')}"
    )

    text_content.append(
        f"Description: {info.get('description', '')}"
    )

    for endpoint in endpoints:

        endpoint_text = [
            f"Endpoint: {endpoint['method']} {endpoint['path']}",
            f"Description: {endpoint['summary']}",
            f"Operation ID: {endpoint['operation_id']}",
            f"Parameters: {json.dumps(endpoint['parameters'], ensure_ascii=False)}",
            f"Request body: {json.dumps(endpoint['request_body'], ensure_ascii=False)}",
            f"Responses: {json.dumps(endpoint['responses'], ensure_ascii=False)}"
        ]

        text_content.append("\n".join(endpoint_text))

    # Structure finale
    return {
        "document_id": document_id,
        "title": info.get("title", path.stem),
        "source": str(path),
        "format": "openapi",
        "content": "\n\n".join(text_content),
        "structured_data": endpoints,
        "metadata": {
            "version": info.get("version", ""),
            "description": info.get("description", ""),
            "endpoint_count": len(endpoints)
        }
    }
