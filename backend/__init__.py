from pathlib import Path
import warnings

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# LangChain still imports pydantic.v1 internally on some code paths. We expose
# the unsupported Python runtime through explicit startup diagnostics instead of
# repeating this transitive warning on every import under Python 3.14+.
warnings.filterwarnings(
    "ignore",
    message=r"Core Pydantic V1 functionality isn't compatible with Python 3\.14 or greater\.",
    category=UserWarning,
)
