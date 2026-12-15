from pathlib import Path
import yaml

BASE_DIR = Path(__file__).parent

markdown_dir = BASE_DIR / "data/raw/markdown/fastapi"
html_dir = BASE_DIR / "data/raw/html"
openapi_file = BASE_DIR / "data/raw/openapi/users_api.yaml"

print("========== VERIFICATION DU CORPUS ==========")

# 1. Verification des fichiers Markdown
markdown_files = list(markdown_dir.rglob("*.md"))

print("\nDocuments Markdown :", len(markdown_files))

for file in markdown_files:
    content = file.read_text(encoding="utf-8")
    print(f"- {file.name} : {len(content)} caracteres")

# 2. Verification des fichiers HTML
html_files = list(html_dir.glob("*.html"))

print("\nDocuments HTML :", len(html_files))

for file in html_files:
    content = file.read_text(encoding="utf-8")
    print(f"- {file.name} : {len(content)} caracteres")

# 3. Verification du fichier OpenAPI
print("\nVerification OpenAPI :")

with open(openapi_file, "r", encoding="utf-8") as file:
    api_data = yaml.safe_load(file)

print("Titre :", api_data["info"]["title"])
print("Version :", api_data["info"]["version"])

print("\nEndpoints disponibles :")

for path, methods in api_data["paths"].items():
    for method, details in methods.items():
        print(
            f"- {method.upper()} {path} "
            f": {details.get('summary', 'Sans description')}"
        )

print("\n========== VERIFICATION TERMINEE ==========")