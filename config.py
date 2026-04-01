from dotenv import load_dotenv
import os

load_dotenv()

# ── YouTube credentials (from .env) ─────────────────────────────────────────
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")

# Search queries sent to YouTube — targeted at Colombian electoral content
YOUTUBE_QUERIES = [
    "Colombia elecciones 2026",
    "candidato presidente Colombia 2026",
    "campaña electoral Colombia 2026",
]
# Videos fetched per query (100 API units each — stay well within 10k/day)
YOUTUBE_VIDEOS_PER_QUERY = 20
# Comments fetched per video (1 API unit each)
YOUTUBE_COMMENTS_PER_VIDEO = 20

# ── Output paths ─────────────────────────────────────────────────────────────
RAW_CSV      = "data/raw_posts.csv"
ANALYZED_CSV = "data/analyzed_posts.csv"
MODEL_CSV    = "data/electoral_model.csv"

# ── Colombia 2026 presidential candidates ────────────────────────────────────
# Keys = canonical name; values = list of aliases to match (case-insensitive)
CANDIDATES = {
    "Paloma Valencia":           ["paloma valencia"],
    "Iván Cepeda":               ["iván cepeda", "ivan cepeda", "cepeda"],
    "Claudia López":             ["claudia lópez", "claudia lopez"],
    "Clara López":               ["clara lópez", "clara lopez"],
    "Abelardo de la Espriella":  ["abelardo de la espriella", "espriella", "abelardo espriella"],
    "Mauricio Lizcano":          ["mauricio lizcano", "lizcano"],
    "Miguel Uribe Londoño":      ["miguel uribe", "uribe londoño", "uribe londono"],
    "Roy Barreras":              ["roy barreras", "barreras"],
    "Sondra Macollins":          ["sondra macollins", "macollins"],
    "Luis Gilberto Murillo":     ["luis gilberto murillo", "murillo"],
}

# ── Colombia municipalities ───────────────────────────────────────────────────
MUNICIPALITIES = [
    "Bogotá", "Medellín", "Cali", "Barranquilla", "Cartagena",
    "Cúcuta", "Bucaramanga", "Pereira", "Santa Marta", "Ibagué",
    "Pasto", "Manizales", "Neiva", "Villavicencio", "Armenia",
    "Valledupar", "Montería", "Sincelejo", "Popayán", "Tunja",
    "Florencia", "Quibdó", "Riohacha", "Mocoa", "Yopal",
    "Leticia", "Mitú", "Puerto Carreño", "San José del Guaviare", "Inírida",
]
