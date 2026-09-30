from app.database import SessionLocal
from app.models import DataSource, SourceStatus  # check your enum's actual name


def seed_data_sources():
    db = SessionLocal()
    try:
        existing = db.query(DataSource).filter_by(platform_name="WELFake_Replay").first()
        if existing:
            print(f"Already seeded with id={existing.id}, skipping.")
            return

        source = DataSource(
            platform_name="WELFake_Replay",
            api_endpoint="data/raw/WELFake_Dataset.csv",
            status=SourceStatus.active,
        )
        db.add(source)
        db.commit()
        print(f"Seeded DataSource with id={source.id}")
    finally:
        db.close()


if __name__ == "__main__":
    seed_data_sources()