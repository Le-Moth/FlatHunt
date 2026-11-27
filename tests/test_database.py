from __future__ import annotations

from backend import database
from backend.config import get_settings
from backend.models import (
    CostSnapshot,
    ExtractedField,
    Listing,
    Project,
    RiskFlag,
    UserPoint,
)


def _init_temp_db(tmp_path, monkeypatch):
    db_path = tmp_path / "flathunt-test.db"
    monkeypatch.setenv("FLATHUNT_DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    database.reset_engine()
    database.init_db()


def test_project_graph_is_persisted_and_cascades(tmp_path, monkeypatch):
    _init_temp_db(tmp_path, monkeypatch)
    factory = database.get_session_factory()

    with factory() as session:
        project = Project(
            market_id="tbilisi_ge",
            currency="GEL",
            budget_monthly=1500.0,
            hour_value=12.5,
        )
        project.points.append(
            UserPoint(
                label="Work",
                address="Rustaveli Avenue, Tbilisi",
                lat=41.6934,
                lon=44.8015,
                trips_per_week=5,
                transport_mode="transit",
                ticket_cost=1.0,
            )
        )
        listing = Listing(
            title="2-bedroom in Vake",
            source_type="text",
            raw_text="Apartment for rent, 1200 GEL per month.",
            language="en",
        )
        field = ExtractedField(
            field_name="rent",
            value_json={"amount": 1200, "currency": "GEL", "period": "month"},
            status="confirmed",
            evidence_quote="1200 GEL per month",
            quote_start_idx=20,
            quote_end_idx=38,
            quote_verified=True,
        )
        risk = RiskFlag(
            source="python_rule",
            category="Financial",
            title="High move-in cost",
            severity="high",
            questions_json=["How much is due in total before moving in?"],
        )
        snapshot = CostSnapshot(
            c_monthly_min=1200.0,
            c_monthly_max=1250.0,
            c_move=2400.0,
            unknown_count=1,
            breakdown_json={"utilities": "unknown"},
        )
        listing.extracted_fields.append(field)
        listing.risk_flags.append(risk)
        listing.cost_snapshot = snapshot
        project.listings.append(listing)
        session.add(project)
        session.commit()

        project_id = project.id
        listing_id = listing.id
        field_id = field.id
        risk_id = risk.id
        snapshot_id = snapshot.id

        assert project.weights_json["price"] == 20.0
        assert listing.status == "pending"
        assert listing.error_code is None
        assert field.quote_verified is True
        assert risk.is_resolved is False
        assert snapshot.deal_score is None

    with factory() as session:
        loaded = session.get(Project, project_id)
        assert loaded is not None
        assert len(loaded.points) == 1
        assert len(loaded.listings) == 1
        assert loaded.listings[0].cost_snapshot is not None
        assert loaded.listings[0].cost_snapshot.breakdown_json["utilities"] == "unknown"
        assert loaded.listings[0].raw_text == "Apartment for rent, 1200 GEL per month."

        session.delete(loaded)
        session.commit()

    with factory() as session:
        assert session.get(Project, project_id) is None
        assert session.get(Listing, listing_id) is None
        assert session.get(ExtractedField, field_id) is None
        assert session.get(RiskFlag, risk_id) is None
        assert session.get(CostSnapshot, snapshot_id) is None
