"""
Day 4: Pydantic Validation, Business Tools, and Enquiry Storage (Google Sheets or Local CSV fallback).
Never invents prices or material rates.
"""

import csv
import hashlib
import os
from datetime import date
from pathlib import Path
from typing import Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ENQUIRIES_CSV = DATA_DIR / "enquiries.csv"

ENQUIRY_COLUMNS = [
    "Enquiry ID",
    "Customer Name",
    "Contact",
    "Enquiry Type",
    "Room Type",
    "Requirements",
    "Budget",
    "Preferred Style",
    "Status",
    "Date",
]

# Clearly labelled SAMPLE data for testing (no invented prices)
SAMPLE_CATALOGUE: dict[str, dict[str, str]] = {
    "Modern L-Shape Sofa": {
        "category": "Sofas",
        "materials": "Fabric, Velvet, or Leatherette",
        "dimensions_sample": "9 ft x 6 ft (customizable)",
        "price": "Price needs owner confirmation.",
    },
    "Sliding 3-Door Wardrobe": {
        "category": "Wardrobes",
        "materials": "Commercial Plywood or HDHMR with Laminate/Acrylic",
        "dimensions_sample": "7 ft (W) x 7 ft (H) x 2 ft (D)",
        "price": "Price needs owner confirmation.",
    },
    "Queen Storage Bed": {
        "category": "Bedroom Furniture",
        "materials": "Engineered Wood or Solid Wood",
        "dimensions_sample": "60 in x 78 in mattress size",
        "price": "Price needs owner confirmation.",
    },
    "L-Shape Modular Kitchen": {
        "category": "Kitchen",
        "materials": "Marine Plywood (BWR/BWP) with Matte or Gloss Laminate",
        "dimensions_sample": "Custom to kitchen layout",
        "price": "Price needs owner confirmation.",
    },
    "Wall-Mounted TV Unit": {
        "category": "Living Room",
        "materials": "Plywood with Laminate or Veneer",
        "dimensions_sample": "6 ft (W) x 4.5 ft (H)",
        "price": "Price needs owner confirmation.",
    },
}

# Verified business hours (sample placeholder clearly marked)
SAMPLE_BUSINESS_HOURS = (
    "[Sample Business Hours] Monday to Saturday: 10:00 AM - 7:30 PM. "
    "Sunday: By prior appointment only. Please confirm exact timings with the owner."
)


# --- Pydantic Models ---

class RoomMeasurement(BaseModel):
    length_ft: float = Field(..., gt=0, description="Room length in feet (must be positive)")
    width_ft: float = Field(..., gt=0, description="Room width in feet (must be positive)")
    height_ft: Optional[float] = Field(default=None, gt=0, description="Optional ceiling height in feet")


class ProductInfo(BaseModel):
    name: str = Field(..., min_length=2)
    category: str = Field(..., min_length=2)
    materials: str
    price_status: str = "Price needs owner confirmation."


class MaterialEstimateInput(BaseModel):
    material_name: Literal["Plywood", "HDHMR", "Laminate", "Acrylic", "Fabric", "Solid Wood"]
    quantity_sqft: float = Field(..., gt=0, description="Area/quantity in sq.ft (must be positive)")


class CustomerEnquiry(BaseModel):
    customer_name: str = Field(..., min_length=2, description="Customer full or first name")
    contact: str = Field(default="Not provided", description="Phone or email if provided")
    enquiry_type: Literal["Furniture", "Interior Design", "Full Home", "Quotation", "Other"]
    room_type: Literal["Living Room", "Bedroom", "Kitchen", "Dining", "Office", "Full Home", "Other"]
    requirements: str = Field(..., min_length=3, description="Summary of furniture or design needs")
    budget: str = Field(default="Not specified")
    preferred_style: str = Field(default="Not specified")


class DraftQuotation(BaseModel):
    enquiry_id: str
    customer_name: str
    items_summary: str
    estimated_total: str = "Price needs owner confirmation."
    approval_status: Literal["Pending Owner Approval", "Approved", "Rejected"] = "Pending Owner Approval"


# --- Storage Helper (Google Sheets if configured, else Local CSV) ---

def _make_enquiry_id(enquiry: CustomerEnquiry) -> str:
    """Create a deterministic ID from core enquiry fields so retries do not create duplicates."""
    raw = f"{enquiry.customer_name.strip().lower()}|{enquiry.contact.strip().lower()}|{enquiry.room_type}|{enquiry.requirements.strip().lower()}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8].upper()
    return f"ENQ-{digest}"


def _save_to_csv(row: list[str], csv_path: Path = ENQUIRIES_CSV) -> str:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids: set[str] = set()
    file_exists = csv_path.exists()

    if file_exists:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                if r.get("Enquiry ID"):
                    existing_ids.add(r["Enquiry ID"])

    enquiry_id = row[0]
    if enquiry_id in existing_ids:
        return f"Enquiry {enquiry_id} is already saved in local CSV (duplicate skipped)."

    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(ENQUIRY_COLUMNS)
        writer.writerow(row)

    return f"Saved enquiry {enquiry_id} to local CSV ({csv_path.name})."


def save_enquiry_record(enquiry: CustomerEnquiry, csv_path: Path = ENQUIRIES_CSV) -> dict[str, str]:
    """Save a validated CustomerEnquiry to Google Sheets (if configured) or local CSV."""
    enquiry_id = _make_enquiry_id(enquiry)
    row = [
        enquiry_id,
        enquiry.customer_name.strip(),
        enquiry.contact.strip(),
        enquiry.enquiry_type,
        enquiry.room_type,
        enquiry.requirements.strip(),
        enquiry.budget.strip(),
        enquiry.preferred_style.strip(),
        "New - Pending Owner Review",
        date.today().isoformat(),
    ]

    creds_file = os.getenv("GOOGLE_SHEETS_CREDENTIALS_FILE", "").strip()
    sheet_name = os.getenv("GOOGLE_SHEET_NAME", "").strip()

    if creds_file and sheet_name and Path(creds_file).exists():
        try:
            import gspread  # optional dependency

            gc = gspread.service_account(filename=creds_file)
            ws = gc.open(sheet_name).worksheet("Enquiries")
            existing = ws.col_values(1)
            if enquiry_id in existing:
                return {"enquiry_id": enquiry_id, "storage": "google_sheets", "message": f"Enquiry {enquiry_id} already exists in Google Sheets (duplicate skipped)."}
            ws.append_row(row)
            return {"enquiry_id": enquiry_id, "storage": "google_sheets", "message": f"Saved enquiry {enquiry_id} to Google Sheets."}
        except Exception as exc:
            # Safe fallback to local CSV if Sheets fails
            msg = _save_to_csv(row, csv_path=csv_path)
            return {"enquiry_id": enquiry_id, "storage": "csv_fallback", "message": f"Google Sheets unavailable ({exc}); {msg}"}

    msg = _save_to_csv(row, csv_path=csv_path)
    return {"enquiry_id": enquiry_id, "storage": "csv", "message": msg}


# --- LangChain Tools ---

@tool
def search_catalogue(keyword: str) -> str:
    """Search the sample furniture & interior design catalogue by keyword (e.g., sofa, wardrobe, kitchen, bed)."""
    q = keyword.strip().lower()
    matches = []
    for name, info in SAMPLE_CATALOGUE.items():
        if q in name.lower() or q in info["category"].lower() or q in info["materials"].lower():
            matches.append(f"- {name} ({info['category']}): {info['materials']} | {info['price']}")
    if not matches:
        return "No matching item found in the sample catalogue. Please describe what you need and our team will confirm."
    return "[Sample Catalogue Results]\n" + "\n".join(matches)


@tool
def get_product_details(product_name: str) -> str:
    """Get detailed sample specifications for a specific product name."""
    q = product_name.strip().lower()
    for name, info in SAMPLE_CATALOGUE.items():
        if q in name.lower():
            return (
                f"[Sample Product Details]\n"
                f"Name: {name}\n"
                f"Category: {info['category']}\n"
                f"Materials: {info['materials']}\n"
                f"Typical Dimensions: {info['dimensions_sample']}\n"
                f"Price: {info['price']}"
            )
    return "Product not found in sample catalogue. Price and specifications need owner confirmation."


@tool
def estimate_material_cost(material_name: str, quantity_sqft: float) -> str:
    """Validate material quantity and check material cost estimate. Never invents rates."""
    try:
        validated = MaterialEstimateInput(material_name=material_name, quantity_sqft=quantity_sqft)
    except Exception as exc:
        return f"Invalid material estimate input: {exc}"

    # No verified rate table is configured yet, so never invent rates
    return (
        f"Validated request: {validated.quantity_sqft} sq.ft of {validated.material_name}. "
        f"Price needs owner confirmation."
    )


@tool
def check_business_hours() -> str:
    """Return the business working hours (sample placeholder until owner confirms)."""
    return SAMPLE_BUSINESS_HOURS


@tool
def save_enquiry(
    customer_name: str,
    enquiry_type: str,
    room_type: str,
    requirements: str,
    contact: str = "Not provided",
    budget: str = "Not specified",
    preferred_style: str = "Not specified",
) -> str:
    """Validate and save a customer enquiry to Google Sheets or local CSV without duplicate rows."""
    try:
        enquiry = CustomerEnquiry(
            customer_name=customer_name,
            contact=contact,
            enquiry_type=enquiry_type,
            room_type=room_type,
            requirements=requirements,
            budget=budget,
            preferred_style=preferred_style,
        )
    except Exception as exc:
        return f"Could not save enquiry due to invalid details: {exc}"

    result = save_enquiry_record(enquiry)
    return result["message"]
