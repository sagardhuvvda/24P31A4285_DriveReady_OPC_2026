"""
Tests for Day 4: Pydantic Validation, Deduplicated Enquiry Storage, and Tool-Using Agent.
"""

import csv
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from Day4.day4_tools import (
    CustomerEnquiry,
    MaterialEstimateInput,
    RoomMeasurement,
    estimate_material_cost,
    save_enquiry_record,
    search_catalogue,
)
from Day4.day4_agent import create_day4_agent, run_turn


class TestDay4ToolsAndValidation(unittest.TestCase):
    def test_pydantic_rejects_negative_measurements_and_quantities(self):
        with self.assertRaises(ValidationError):
            RoomMeasurement(length_ft=-5, width_ft=10)
        with self.assertRaises(ValidationError):
            MaterialEstimateInput(material_name="Plywood", quantity_sqft=0)

    def test_estimate_material_cost_never_invents_price(self):
        out = estimate_material_cost.invoke({"material_name": "Plywood", "quantity_sqft": 120})
        self.assertIn("Price needs owner confirmation.", out)

    def test_search_catalogue_returns_sample_results(self):
        out = search_catalogue.invoke({"keyword": "wardrobe"})
        self.assertIn("Sliding 3-Door Wardrobe", out)
        self.assertIn("Price needs owner confirmation.", out)

    def test_save_enquiry_deduplicates_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "enquiries.csv"
            enquiry = CustomerEnquiry(
                customer_name="Divya",
                contact="9999900000",
                enquiry_type="Furniture",
                room_type="Bedroom",
                requirements="7x7 ft sliding 3-door wardrobe in matte white",
                budget="75000",
                preferred_style="Modern",
            )
            r1 = save_enquiry_record(enquiry, csv_path=csv_path)
            r2 = save_enquiry_record(enquiry, csv_path=csv_path)
            self.assertIn("Saved enquiry", r1["message"])
            self.assertIn("duplicate skipped", r2["message"])

            with open(csv_path, "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            # Header + 1 data row (no duplicate)
            self.assertEqual(len(rows), 2)

    def test_agent_tool_flow(self):
        agent = create_day4_agent()
        reply = run_turn(
            agent,
            "Can you check your catalogue for a modular kitchen and tell me if prices are fixed?",
            thread_id="t4_agent",
        )
        lowered = reply.lower()
        self.assertIn("kitchen", lowered)
        self.assertTrue("confirm" in lowered or "owner" in lowered)


if __name__ == "__main__":
    unittest.main(verbosity=2)
