from backend import db
from backend.services.dataset_store import migrate_legacy_datasets


def main() -> None:
    db.init_db()
    migrated = migrate_legacy_datasets()
    if not migrated:
        print("No new legacy datasets were found. Existing data was left unchanged.")
        return
    for item in migrated:
        print(
            f"Migrated {item['dataset_name']}: "
            f"{item['matches_count']:,} matches, "
            f"{item['deliveries_count']:,} deliveries"
        )


if __name__ == "__main__":
    main()
